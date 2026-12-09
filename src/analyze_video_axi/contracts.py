"""Shared contracts: constants, errors, helpers, artifact shapes, `Job` and the stage types.

Imports the standard library only, so every other module (and every unit) may depend on it.
All times are integer milliseconds of source time unless a name says otherwise.
"""

import contextlib
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

SCHEMA = "analyze-video-axi/job/v1"
STAGE_NAMES = ("probe", "deadair", "audio", "transcribe", "sounds", "frames", "describe", "scenes")
KINDS = ("slide", "code", "terminal", "browser", "diagram", "webcam", "other")
DEFAULT_MAX_TOKENS, MIN_MAX_TOKENS, MAX_MAX_TOKENS = 4000, 500, 20000
LIST_TEXT_LIMIT, DETAIL_TEXT_LIMIT = 300, 1500

ArtifactName = Literal["deadair", "audio", "transcript", "sounds", "frames", "scenes"]

# The stage that produces each artifact; used to explain a missing artifact.
_ARTIFACT_STAGE: dict[str, str] = {
    "deadair": "deadair",
    "audio": "audio",
    "transcript": "transcribe",
    "sounds": "sounds",
    "frames": "frames",
    "scenes": "scenes",
}


class CliError(Exception):
    """A user-facing failure. `code` 1 = error, 2 = usage error."""

    def __init__(self, message: str, *, help: Sequence[str] = (), code: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.help: list[str] = list(help)
        self.code = code


@dataclass
class Payload:
    """What every command returns; `cli.py` renders it."""

    data: dict[str, Any]  # key order = output order
    rows_key: str | None = None  # key in data holding the list the budget may shorten
    total: int | None = None  # rows matching before --limit/--offset
    offset: int = 0
    help: list[str] = field(default_factory=list[str])
    exit_code: int = 0


# --- helpers -------------------------------------------------------------------------------------

_TIME_HELP = "Use a time like 1:02:03, 62:03, 3723 or 3723s"
_NUMBER = re.compile(r"\d+(\.\d+)?")


def fmt_time(ms: int) -> str:
    """3723000 -> '1:02:03' (always H:MM:SS, whole seconds rounded down, negative clamps to 0)."""
    seconds = max(ms, 0) // 1000
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def parse_time(text: str) -> int:
    """'1:02:03' | '62:03' | '3723' | '3723s' (decimals allowed in the seconds part) -> ms."""
    raw = text.strip().lower()
    if raw.endswith("s"):
        raw = raw[:-1]
    parts = raw.split(":")
    if not 1 <= len(parts) <= 3 or not all(_NUMBER.fullmatch(p) for p in parts):
        raise CliError(f"invalid time {text!r}", help=[_TIME_HELP], code=2)
    if len(parts) > 1 and not all(p.isdigit() for p in parts[:-1]):
        raise CliError(f"invalid time {text!r}", help=[_TIME_HELP], code=2)
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return round(seconds * 1000)


def truncate(text: str, limit: int | None) -> str:
    """Cut `text` to `limit` chars and say how long it was; `None` keeps the text whole."""
    if limit is None or len(text) <= limit:
        return text
    return f"{text[:limit]}... (truncated, {len(text)} chars total)"


def est_tokens(text: str) -> int:
    """Token estimate used for the output budget: ceil(chars / 4)."""
    return math.ceil(len(text) / 4)


def overlaps(start_ms: int, end_ms: int, lo_ms: int | None, hi_ms: int | None) -> bool:
    """True when [start, end) intersects [lo, hi); `None` leaves that side open."""
    return (hi_ms is None or start_ms < hi_ms) and (lo_ms is None or end_ms > lo_ms)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: Any) -> None:
    """Write `data` atomically: serialise first, write a temp file beside `path`, then replace."""
    payload = json.dumps(data, indent=1, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _replace(src: Path, dst: Path) -> None:
    # Windows refuses to replace a file another process has open for a moment; retry briefly.
    for attempt in range(5):
        try:
            src.replace(dst)
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)
        else:
            return


# --- artifact shapes -----------------------------------------------------------------------------


class Media(TypedDict):
    duration_ms: int
    width: int
    height: int
    fps: float
    video_codec: str
    has_audio: bool


class IndexOptions(TypedDict):
    skip_dead_air: bool
    max_frames: int
    scene_threshold: float
    device: str
    model: NotRequired[str]  # description model ("4b", "8b-4bit"); absent in old jobs = "4b"


class Source(TypedDict):
    path: str
    filename: str
    size_bytes: int
    sha256: str


class ModelPin(TypedDict):
    repo: str
    sha: str
    quant: NotRequired[str | None]  # description model only: None (BF16) or "nf4"


class ModelPins(TypedDict):
    asr: ModelPin
    sound: ModelPin
    vlm: ModelPin


class StageState(TypedDict):
    status: str  # pending / running / done / failed / skipped
    items: int
    total: int
    failed: int
    seconds: float
    vram_mb: int | None
    error: str | None


class Manifest(TypedDict):
    schema: str
    id: str
    tool_version: str
    created_at: str  # ISO 8601 UTC
    updated_at: str
    status: str  # running / indexed / failed / partial
    source: Source
    media: Media | None
    options: IndexOptions
    models: ModelPins
    stages: dict[str, StageState]


class DeadAirSettings(TypedDict):
    silence_db: float
    silence_s: float
    freeze_noise: float
    freeze_s: float
    merge_gap_s: float
    min_dead_s: float


class Range(TypedDict):
    start_ms: int
    end_ms: int


class DeadRange(TypedDict):
    start_ms: int
    end_ms: int
    reason: str


class DeadAir(TypedDict):
    settings: DeadAirSettings
    silence: list[list[int]]  # [start_ms, end_ms] pairs from silencedetect
    freeze: list[list[int]]  # [start_ms, end_ms] pairs from freezedetect
    dead: list[DeadRange]
    candidates: list[DeadRange]
    kept: list[Range]


class Wav(TypedDict):
    file: str  # relative to the job folder: work/audio/a{start_ms:08d}.wav
    start_ms: int
    end_ms: int


class AudioIndex(TypedDict):
    sample_rate: int  # 16000
    wavs: list[Wav]


class Segment(TypedDict):
    start_ms: int
    end_ms: int
    text: str


class Transcript(TypedDict):
    segments: list[Segment]


class SoundEvent(TypedDict):
    start_ms: int
    end_ms: int
    label: str
    score: float


class Sounds(TypedDict):
    window_s: float
    threshold: float
    events: list[SoundEvent]


class Frame(TypedDict):
    ms: int
    file: str  # relative to the job folder: frames/t{ms:08d}.jpg
    duplicate_of: int | None  # ms of the unique frame this one repeats
    end_ms: int
    activity: float
    status: str  # pending / ok / failed (duplicates stay pending)
    kind: str  # one of KINDS, "" until described
    title: str
    description: str
    text: str
    motion: str
    raw: str
    seconds: float  # model time spent on this frame
    same_as: NotRequired[int | None]  # ms of an earlier described frame whose answer is reused


class Frames(TypedDict):
    strip_step_ms: int  # 2000
    cap_hit: bool
    frames: list[Frame]


class Scene(TypedDict):
    n: int  # from 1
    start_ms: int
    end_ms: int
    kind: str
    title: str
    summary: str
    frames: list[int]  # ms of the frames in the scene
    status: str  # ok / failed


class Scenes(TypedDict):
    scenes: list[Scene]


# --- Job and stage types -------------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    dir: Path

    @property
    def id(self) -> str:
        return self.dir.name

    def manifest(self) -> Manifest:
        path = self.dir / "manifest.json"
        if not path.exists():
            raise CliError(
                f"job {self.id} has no manifest.json",
                help=["Run `analyze-video-axi jobs` to list indexed videos"],
            )
        return cast(Manifest, read_json(path))

    def save_manifest(self, manifest: Manifest) -> None:
        """Stamp `updated_at` (also on the dict passed in) and write the manifest atomically."""
        manifest["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        write_json(self.dir / "manifest.json", manifest)

    def path(self, name: ArtifactName) -> Path:
        return self.dir / f"{name}.json"

    def load_deadair(self) -> DeadAir:
        return cast(DeadAir, self._load("deadair"))

    def load_audio(self) -> AudioIndex:
        return cast(AudioIndex, self._load("audio"))

    def load_transcript(self) -> Transcript:
        return cast(Transcript, self._load("transcript"))

    def load_sounds(self) -> Sounds:
        return cast(Sounds, self._load("sounds"))

    def load_frames(self) -> Frames:
        return cast(Frames, self._load("frames"))

    def load_scenes(self) -> Scenes:
        return cast(Scenes, self._load("scenes"))

    def save(self, name: ArtifactName, data: Any) -> None:
        write_json(self.path(name), data)

    def frame_path(self, ms: int) -> Path:
        return self.dir / "frames" / f"t{ms:08d}.jpg"

    def strip_path(self, ms: int) -> Path:
        return self.dir / "work" / "strip" / f"s{ms:08d}.jpg"

    def _load(self, name: ArtifactName) -> Any:
        path = self.path(name)
        if path.exists():
            return read_json(path)
        stage = _ARTIFACT_STAGE[name]
        raise CliError(
            f"{path.name} is not available: stage {stage} is {self._stage_status(stage)}",
            help=[f"Run `analyze-video-axi show {self.id}` to see the state of every stage"],
        )

    def _stage_status(self, stage: str) -> str:
        try:
            state = self.manifest()["stages"].get(stage)
        except (CliError, OSError, ValueError):
            return "unknown"
        return state["status"] if state else "unknown"


@dataclass
class StageContext:
    job: Job
    video: Path
    options: IndexOptions
    progress: Callable[[int, int], None]  # (done, total): stderr line + manifest items/total


@dataclass
class StageResult:
    items: int = 0
    failed: int = 0
    skipped: bool = False
    note: str = ""
    media: Media | None = None  # set by the probe stage only


# Every stage module:   def run(ctx: StageContext) -> StageResult
# Every command module: SUMMARY: str; def configure(parser: argparse.ArgumentParser) -> None;
#                       def run(args: argparse.Namespace) -> Payload
