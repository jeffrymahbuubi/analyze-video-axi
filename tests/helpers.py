"""Test helpers shared by every unit: a fixed synthetic job, a tiny test video and fake backends."""

import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

from PIL import Image

from analyze_video_axi.contracts import (
    SCHEMA,
    STAGE_NAMES,
    AudioIndex,
    DeadAir,
    Frame,
    Frames,
    IndexOptions,
    Job,
    Manifest,
    Media,
    Scene,
    Scenes,
    Segment,
    Sounds,
    StageState,
    Transcript,
    write_json,
)
from analyze_video_axi.media.ffmpeg import ffmpeg_bin, run_tool
from analyze_video_axi.models import MODELS

JOB_ID = "3fa9c1d2e4b5a6f7"
CREATED_AT = "2026-12-01T10:00:00+00:00"
DURATION_MS = 600_000
DEAD_END_MS = 60_000  # the single dead-air range is 0..60000 (silence); kept = 60000..600000

# (ms, kind, title, text, motion, activity, colour) of the 8 unique frames, in time order.
_UNIQUE: list[tuple[int, str, str, str, str, float, tuple[int, int, int]]] = [
    (60_000, "slide", "Workshop goals and agenda", "Agenda\nGoals", "", 0.0, (200, 30, 30)),
    (90_000, "slide", "Agenda detail", "Day 1: parsing\nDay 2: testing", "", 0.0, (30, 200, 30)),
    (
        120_000,
        "code",
        "Parser module",
        "def parse(line):",
        "typing a function body",
        0.6,
        (30, 30, 200),
    ),
    (150_000, "terminal", "Test run", "3 passed in 0.12s", "", 0.0, (200, 200, 30)),
    (240_000, "browser", "Documentation page", "Parser reference", "", 0.0, (200, 30, 200)),
    (330_000, "diagram", "Pipeline diagram", "read -> parse -> emit", "", 0.0, (30, 200, 200)),
    (420_000, "code", "Refactored parser", "def parse(line: str):", "", 0.2, (120, 120, 120)),
    (510_000, "webcam", "Presenter on webcam", "", "", 0.0, (250, 150, 50)),
]
DUPLICATE = (105_000, 90_000)  # (ms, duplicate_of): same picture as the 90 s slide

TRANSCRIPT_TEXTS = [
    "Welcome to the workshop.",
    "Today we build a small parser.",
    "First the agenda for the day.",
    "Let us open the editor.",
    "Here is the parse function.",
    "We run the tests now.",
    "All three tests pass.",
    "Next the documentation page.",
    "This diagram shows the pipeline.",
    "Now we refactor the parser.",
    "Types make the intent clear.",
    "Thanks for joining the session.",
]
SOUND_EVENTS = [
    {"start_ms": 200_000, "end_ms": 210_000, "label": "Applause", "score": 0.62},
    {"start_ms": 400_000, "end_ms": 410_000, "label": "Music", "score": 0.41},
]
_SCENE_TITLES = ["Introduction", "Hands-on coding", "Review and wrap-up"]


def _frame_rows(status: str, described: int) -> list[Frame]:
    """9 frames (8 unique + 1 duplicate); the first `described` unique frames are `ok`."""
    rows: list[Frame] = []
    unique_seen = 0
    entries: list[tuple[int, int | None]] = [(u[0], None) for u in _UNIQUE]
    entries.append((DUPLICATE[0], DUPLICATE[1]))
    entries.sort()
    for ms, dup_of in entries:
        later = [m for m, d in entries if m > ms and d is None]
        end_ms = later[0] if later else DURATION_MS
        if dup_of is not None:
            rows.append(
                {
                    "ms": ms,
                    "file": f"frames/t{ms:08d}.jpg",
                    "duplicate_of": dup_of,
                    "end_ms": end_ms,
                    "activity": 0.0,
                    "status": "pending",
                    "kind": "",
                    "title": "",
                    "description": "",
                    "text": "",
                    "motion": "",
                    "raw": "",
                    "seconds": 0.0,
                }
            )
            continue
        _, kind, title, text, motion, activity, _ = next(u for u in _UNIQUE if u[0] == ms)
        ok = unique_seen < described
        failed = status == "partial" and ms == 510_000
        unique_seen += 1
        done = ok and not failed
        rows.append(
            {
                "ms": ms,
                "file": f"frames/t{ms:08d}.jpg",
                "duplicate_of": None,
                "end_ms": end_ms,
                "activity": activity,
                "status": "failed" if failed else ("ok" if done else "pending"),
                "kind": kind if done else "",
                "title": title if done else "",
                "description": f"A {kind} showing {title.lower()}." if done else "",
                "text": text if done else "",
                "motion": motion if done else "",
                "raw": f'{{"kind": "{kind}"}}' if done else "",
                "seconds": 3.5 if done else 0.0,
            }
        )
    return rows


def _scenes(frames: list[Frame], n_scenes: int) -> list[Scene]:
    unique = [f for f in frames if f["duplicate_of"] is None]
    size, extra = divmod(len(unique), n_scenes)
    scenes: list[Scene] = []
    pos = 0
    for n in range(1, n_scenes + 1):
        group = unique[pos : pos + size + (1 if n <= extra else 0)]
        pos += len(group)
        start, end = group[0]["ms"], group[-1]["end_ms"]
        scenes.append(
            {
                "n": n,
                "start_ms": start,
                "end_ms": end,
                "kind": group[0]["kind"],
                "title": group[0]["title"],
                "summary": f"Scene {n}: " + "; ".join(g["title"] for g in group),
                "frames": [f["ms"] for f in frames if start <= f["ms"] < end],
                "status": "ok",
            }
        )
    return scenes


def _stage(
    status: str, items: int, total: int, seconds: float, vram_mb: int | None = None
) -> StageState:
    return {
        "status": status,
        "items": items,
        "total": total,
        "failed": 0,
        "seconds": seconds,
        "vram_mb": vram_mb,
        "error": None,
    }


def make_job(
    home: Path,
    *,
    n_scenes: int = 3,
    status: str = "indexed",
    job_id: str = JOB_ID,
    created_at: str = CREATED_AT,
) -> Job:
    """Write a complete, fixed synthetic job under `home/jobs/<job_id>/` and return it.

    `home` is the store home (the `home` fixture). `job_id` and `created_at` are optional so a test
    can make several jobs; everything else is fixed:

    - source: `<home>/workshop.mp4` (not on disk), 123,456,789 bytes, filename `workshop.mp4`,
      sha256 = `job_id` + 48 zeros; media 600,000 ms (10 min), 1920x1080, 30 fps, h264, has audio;
      options skip_dead_air=True, max_frames=900, scene_threshold=0.10, device=`auto`.
    - dead air (`deadair.json`): one dead range 0..60000 ms (reason `silence`), silence
      [[0, 60000]], no freeze, no candidates, kept [{60000..600000}].
    - audio (`audio.json`): one 0.1 s WAV `work/audio/a00060000.wav` for the kept range.
    - transcript (`transcript.json`): 12 segments, segment i (0..11) starts at 60000 + 45000*i and
      ends 40000 ms later; texts are `TRANSCRIPT_TEXTS`.
    - sounds (`sounds.json`): window_s 10.0, threshold 0.30; events `SOUND_EVENTS` (Applause
      200000..210000 score 0.62, Music 400000..410000 score 0.41).
    - frames (`frames.json`): 9 frames with JPEGs in `frames/` (64x36, one flat colour each): 8
      unique at 60000 slide "Workshop goals and agenda", 90000 slide, 120000 code "Parser module"
      (activity 0.6, motion "typing a function body"), 150000 terminal, 240000 browser, 330000
      diagram, 420000 code (activity 0.2), 510000 webcam; plus 105000, a duplicate of 90000
      (status pending, no text). `end_ms` of a frame is the next unique frame (the last: 600000).
      Strip files `work/strip/s00120000.jpg` .. `s00130000.jpg` (step 2000) exist.
    - scenes (`scenes.json`): the 8 unique frames split into `n_scenes` (1 to 8) contiguous groups
      (sizes as even as possible, earlier groups larger); each scene takes the kind and title of its
      first frame; its `frames` holds every frame ms inside [start, end), duplicate included.

    `status` selects the job state:
    - `indexed` (default): every stage `done`, all artifacts present, all unique frames `ok`.
    - `partial`: like `indexed` but the 510000 frame is `failed` and describe has failed=1.
    - `running`: probe..frames `done`; describe `running` at 3 of 8; the first 3 unique frames `ok`;
      scenes `pending`; no `scenes.json`. No lock file is written.
    - `failed`: like `running` but describe is `failed` (error "out of memory"), job `failed`.
    """
    if not 1 <= n_scenes <= len(_UNIQUE):
        raise ValueError(f"n_scenes must be 1..{len(_UNIQUE)}")
    if status not in ("indexed", "partial", "running", "failed"):
        raise ValueError(f"unknown status {status!r}")
    job = Job(home / "jobs" / job_id)
    complete = status in ("indexed", "partial")
    described = len(_UNIQUE) if complete else 3

    media: Media = {
        "duration_ms": DURATION_MS,
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "video_codec": "h264",
        "has_audio": True,
    }
    options: IndexOptions = {
        "skip_dead_air": True,
        "max_frames": 900,
        "scene_threshold": 0.10,
        "device": "auto",
    }
    stages: dict[str, StageState] = {
        "probe": _stage("done", 1, 1, 0.4),
        "deadair": _stage("done", 1, 1, 40.0),
        "audio": _stage("done", 1, 1, 2.0),
        "transcribe": _stage("done", 12, 1, 30.0, 2100),
        "sounds": _stage("done", 2, 54, 12.0, 900),
        "frames": _stage("done", 9, 9, 15.0),
        "describe": _stage("done", 8, 8, 40.0, 9800),
        "scenes": _stage("done", n_scenes, n_scenes, 5.0, 9800),
    }
    if status == "partial":
        stages["describe"]["failed"] = 1
    if status in ("running", "failed"):
        stages["describe"] = _stage("running", 3, 8, 10.0, 9800)
        stages["scenes"] = _stage("pending", 0, 0, 0.0)
    if status == "failed":
        stages["describe"]["status"] = "failed"
        stages["describe"]["error"] = "out of memory"
    assert set(stages) == set(STAGE_NAMES)

    manifest: Manifest = {
        "schema": SCHEMA,
        "id": job_id,
        "tool_version": "0.1.0",
        "created_at": created_at,
        "updated_at": "2026-12-01T10:30:00+00:00",
        "status": status,
        "source": {
            "path": str((home / "workshop.mp4").absolute()),
            "filename": "workshop.mp4",
            "size_bytes": 123_456_789,
            "sha256": job_id + "0" * 48,
        },
        "media": media,
        "options": options,
        "models": {
            "asr": {"repo": MODELS["asr"].repo, "sha": MODELS["asr"].sha},
            "sound": {"repo": MODELS["sound"].repo, "sha": MODELS["sound"].sha},
            "vlm": {"repo": MODELS["vlm"].repo, "sha": MODELS["vlm"].sha},
        },
        "stages": stages,
    }
    job.dir.mkdir(parents=True, exist_ok=True)
    write_json(job.dir / "manifest.json", manifest)

    deadair: DeadAir = {
        "settings": {
            "silence_db": -40.0,
            "silence_s": 15.0,
            "freeze_noise": 0.003,
            "freeze_s": 20.0,
            "merge_gap_s": 30.0,
            "min_dead_s": 60.0,
        },
        "silence": [[0, DEAD_END_MS]],
        "freeze": [],
        "dead": [{"start_ms": 0, "end_ms": DEAD_END_MS, "reason": "silence"}],
        "candidates": [],
        "kept": [{"start_ms": DEAD_END_MS, "end_ms": DURATION_MS}],
    }
    job.save("deadair", deadair)

    audio_file = f"work/audio/a{DEAD_END_MS:08d}.wav"
    (job.dir / "work" / "audio").mkdir(parents=True, exist_ok=True)
    with wave.open(str(job.dir / audio_file), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    audio: AudioIndex = {
        "sample_rate": 16000,
        "wavs": [{"file": audio_file, "start_ms": DEAD_END_MS, "end_ms": DURATION_MS}],
    }
    job.save("audio", audio)

    segments: list[Segment] = [
        {"start_ms": 60_000 + 45_000 * i, "end_ms": 100_000 + 45_000 * i, "text": text}
        for i, text in enumerate(TRANSCRIPT_TEXTS)
    ]
    transcript: Transcript = {"segments": segments}
    job.save("transcript", transcript)

    sounds = cast(Sounds, {"window_s": 10.0, "threshold": 0.30, "events": SOUND_EVENTS})
    job.save("sounds", sounds)

    frames = _frame_rows(status, described)
    frames_doc: Frames = {"strip_step_ms": 2000, "cap_hit": False, "frames": frames}
    job.save("frames", frames_doc)
    colours = {u[0]: u[6] for u in _UNIQUE} | {DUPLICATE[0]: _UNIQUE[1][6]}
    (job.dir / "frames").mkdir(parents=True, exist_ok=True)
    for ms, colour in colours.items():
        Image.new("RGB", (64, 36), colour).save(job.frame_path(ms), "JPEG")
    (job.dir / "work" / "strip").mkdir(parents=True, exist_ok=True)
    for ms in range(120_000, 130_001, 2000):
        Image.new("RGB", (32, 18), (ms // 2000 % 256, 80, 80)).save(job.strip_path(ms), "JPEG")

    if complete:
        scenes_doc: Scenes = {"scenes": _scenes(frames, n_scenes)}
        job.save("scenes", scenes_doc)
    return job


def make_video(path: Path, *, seconds: int = 12, audio: bool = True) -> Path:
    """Build a 320x240, 10 fps H.264 clip with ffmpeg `lavfi` and return `path`.

    Video: three flat colours (red, green, blue), each `seconds / 3` long, so two colour changes.
    Audio (when `audio`): a 440 Hz tone for the first `seconds - 4` s, then 4 s of silence
    (mono, 44.1 kHz, AAC). `seconds` must be greater than 4.
    """
    if seconds <= 4:
        raise ValueError("seconds must be greater than 4")
    path.parent.mkdir(parents=True, exist_ok=True)
    each = seconds / 3
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error"]
    for colour in ("red", "green", "blue"):
        cmd += ["-f", "lavfi", "-i", f"color=c={colour}:s=320x240:r=10:d={each:.3f}"]
    graph = "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]"
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds - 4}"]
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=4"]
        graph += ";[3:a][4:a]concat=n=2:v=0:a=1[a]"
    cmd += ["-filter_complex", graph, "-map", "[v]"]
    cmd += ["-map", "[a]", "-c:a", "aac"] if audio else ["-an"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", str(path)]
    run_tool(cmd, timeout=120)
    return path


class FakeAsr:
    """`AsrBackend` fake: returns copies of `segments` for every wav; counts `close()` calls."""

    def __init__(self, segments: Sequence[Segment] = (), *, error: Exception | None = None) -> None:
        self.segments = list(segments)
        self.error = error
        self.calls: list[Path] = []
        self.close_calls = 0

    def transcribe(self, wav: Path) -> list[Segment]:
        self.calls.append(wav)
        if self.error is not None:
            raise self.error
        return [cast(Segment, dict(s)) for s in self.segments]

    def close(self) -> None:
        self.close_calls += 1


class FakeSound:
    """`SoundBackend` fake: returns `windows` (one (label, score) list per window) for every wav."""

    def __init__(
        self,
        windows: Sequence[Sequence[tuple[str, float]]] = (),
        *,
        error: Exception | None = None,
    ) -> None:
        self.windows = [list(w) for w in windows]
        self.error = error
        self.calls: list[tuple[Path, float, int]] = []
        self.close_calls = 0

    def classify(self, wav: Path, *, window_s: float, top_k: int) -> list[list[tuple[str, float]]]:
        self.calls.append((wav, window_s, top_k))
        if self.error is not None:
            raise self.error
        return [list(w) for w in self.windows]

    def close(self) -> None:
        self.close_calls += 1


class FakeVlm:
    """`VlmBackend` fake. `responses` is a sequence (answered in call order, the last one repeats)
    or a function `(prompt, images) -> str`. Records `prompts` and `images`; counts `close()`.
    `batches` holds the size of every `generate_batch` call."""

    def __init__(
        self,
        responses: Sequence[str] | Callable[[str, Sequence[Path]], str] = ("",),
        *,
        error: Exception | None = None,
    ) -> None:
        self.responses = responses
        self.error = error
        self.prompts: list[str] = []
        self.images: list[list[Path]] = []
        self.max_new_tokens: list[int] = []
        self.batches: list[int] = []
        self.close_calls = 0

    def generate_batch(
        self, requests: Sequence[tuple[str, Sequence[Path]]], *, max_new_tokens: int = 384
    ) -> list[str]:
        self.batches.append(len(requests))
        return [
            self.generate(prompt, images, max_new_tokens=max_new_tokens)
            for prompt, images in requests
        ]

    def generate(
        self, prompt: str, images: Sequence[Path] = (), *, max_new_tokens: int = 384
    ) -> str:
        index = len(self.prompts)
        self.prompts.append(prompt)
        self.images.append(list(images))
        self.max_new_tokens.append(max_new_tokens)
        if self.error is not None:
            raise self.error
        if callable(self.responses):
            return self.responses(prompt, images)
        if not self.responses:
            return ""
        return self.responses[min(index, len(self.responses) - 1)]

    def close(self) -> None:
        self.close_calls += 1
