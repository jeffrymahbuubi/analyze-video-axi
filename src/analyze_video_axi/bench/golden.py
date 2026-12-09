"""Golden sets: load and validate the hand-written reference items a benchmark run is scored on.

A golden file is JSON: `{"video": "<file name>", "items": [...]}`. Times are strings `H:MM:SS`.
Golden sets are third-party workshop content and stay git-ignored under `resources/evals/`;
`TEMPLATE` below only shows the shape with invented values.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from analyze_video_axi.contracts import KINDS, CliError, parse_time, read_json

ITEM_TYPES = ("text", "kind", "speech", "motion", "boundary", "sound", "question")
MODALITIES = ("speech", "screen", "visual", "sound")
DEFAULT_TOLERANCE_S = 10.0

_TIME = re.compile(r"\d+:[0-5]\d:[0-5]\d")
_FORMAT_HELP = "Run `python -m analyze_video_axi.bench template` to see the golden file format"

TEMPLATE: dict[str, Any] = {
    "video": "slice.mp4",
    "items": [
        {"type": "text", "id": "t1", "time": "0:00:12", "strings": ["def parse(line):", "Agenda"]},
        {"type": "kind", "id": "k1", "time": "0:00:12", "kind": "code"},
        {
            "type": "speech",
            "id": "s1",
            "start": "0:00:10",
            "end": "0:00:40",
            "terms": ["parser", "tests"],
        },
        {"type": "motion", "id": "m1", "start": "0:01:00", "end": "0:01:30", "active": True},
        {"type": "boundary", "id": "b1", "time": "0:02:10", "tolerance_s": 10},
        {"type": "sound", "id": "n1", "start": "0:03:20", "end": "0:03:30", "label": "applause"},
        {
            "type": "question",
            "id": "q1",
            "question": "Which function was refactored?",
            "keywords": ["parse", "refactor"],
            "modality": "screen",
            "start": "0:04:00",
            "end": "0:04:40",
        },
    ],
}


@dataclass(frozen=True)
class TextItem:
    id: str
    time_ms: int
    strings: tuple[str, ...]


@dataclass(frozen=True)
class KindItem:
    id: str
    time_ms: int
    kind: str


@dataclass(frozen=True)
class SpeechItem:
    id: str
    start_ms: int
    end_ms: int
    terms: tuple[str, ...]


@dataclass(frozen=True)
class MotionItem:
    id: str
    start_ms: int
    end_ms: int
    active: bool


@dataclass(frozen=True)
class BoundaryItem:
    id: str
    time_ms: int
    tolerance_ms: int


@dataclass(frozen=True)
class SoundItem:
    id: str
    start_ms: int
    end_ms: int
    label: str


@dataclass(frozen=True)
class QuestionItem:
    id: str
    question: str
    keywords: tuple[str, ...]
    modality: str
    start_ms: int
    end_ms: int


Item = TextItem | KindItem | SpeechItem | MotionItem | BoundaryItem | SoundItem | QuestionItem


@dataclass(frozen=True)
class Golden:
    video: str
    items: tuple[Item, ...]
    boundaries_complete: bool = False  # the boundary items list every topic change
    boundary_window: tuple[int, int] | None = None  # (start_ms, end_ms) the boundary items cover

    @property
    def text(self) -> list[TextItem]:
        return [i for i in self.items if isinstance(i, TextItem)]

    @property
    def kind(self) -> list[KindItem]:
        return [i for i in self.items if isinstance(i, KindItem)]

    @property
    def speech(self) -> list[SpeechItem]:
        return [i for i in self.items if isinstance(i, SpeechItem)]

    @property
    def motion(self) -> list[MotionItem]:
        return [i for i in self.items if isinstance(i, MotionItem)]

    @property
    def boundary(self) -> list[BoundaryItem]:
        return [i for i in self.items if isinstance(i, BoundaryItem)]

    @property
    def sound(self) -> list[SoundItem]:
        return [i for i in self.items if isinstance(i, SoundItem)]

    @property
    def question(self) -> list[QuestionItem]:
        return [i for i in self.items if isinstance(i, QuestionItem)]


class _Reader:
    """Reads the fields of one raw item and raises an error that names the file and the item."""

    def __init__(self, path: Path, index: int, raw: dict[str, Any]) -> None:
        self.path, self.index, self.raw = path, index, raw
        self.type = str(raw.get("type", "?"))

    def fail(self, message: str) -> CliError:
        return CliError(
            f"golden file {self.path}: item {self.index} ({self.type}): {message}",
            help=[_FORMAT_HELP],
        )

    def text(self, key: str) -> str:
        value = self.raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise self.fail(f"`{key}` must be a non-empty string")
        return value

    def texts(self, key: str) -> tuple[str, ...]:
        value = self.raw.get(key)
        if not isinstance(value, list):
            raise self.fail(f"`{key}` must be a non-empty list of non-empty strings")
        entries = cast("list[Any]", value)
        if not entries or not all(isinstance(v, str) and v.strip() for v in entries):
            raise self.fail(f"`{key}` must be a non-empty list of non-empty strings")
        return tuple(str(v) for v in entries)

    def time(self, key: str) -> int:
        value = self.raw.get(key)
        if not isinstance(value, str) or not _TIME.fullmatch(value):
            raise self.fail(f"`{key}` must be a time like 0:41:10 (H:MM:SS), got {value!r}")
        return parse_time(value)

    def window(self) -> tuple[int, int]:
        start, end = self.time("start"), self.time("end")
        if end <= start:
            raise self.fail("`end` must be later than `start`")
        return start, end

    def boolean(self, key: str) -> bool:
        value = self.raw.get(key)
        if not isinstance(value, bool):
            raise self.fail(f"`{key}` must be true or false")
        return value


def _parse_item(path: Path, index: int, raw: dict[str, Any]) -> Item:
    reader = _Reader(path, index, raw)
    raw_id = raw.get("id")
    item_id = raw_id if isinstance(raw_id, str) and raw_id else f"#{index}"
    kind = reader.type
    if kind == "text":
        return TextItem(item_id, reader.time("time"), reader.texts("strings"))
    if kind == "kind":
        value = reader.text("kind")
        if value not in KINDS:
            raise reader.fail(f"`kind` must be one of {', '.join(KINDS)}, got {value!r}")
        return KindItem(item_id, reader.time("time"), value)
    if kind == "speech":
        start, end = reader.window()
        return SpeechItem(item_id, start, end, reader.texts("terms"))
    if kind == "motion":
        start, end = reader.window()
        return MotionItem(item_id, start, end, reader.boolean("active"))
    if kind == "boundary":
        tolerance = raw.get("tolerance_s", DEFAULT_TOLERANCE_S)
        if isinstance(tolerance, bool) or not isinstance(tolerance, int | float) or tolerance < 0:
            raise reader.fail("`tolerance_s` must be a number of seconds, 0 or more")
        return BoundaryItem(item_id, reader.time("time"), round(float(tolerance) * 1000))
    if kind == "sound":
        start, end = reader.window()
        return SoundItem(item_id, start, end, reader.text("label"))
    if kind == "question":
        modality = reader.text("modality")
        if modality not in MODALITIES:
            raise reader.fail(f"`modality` must be one of {', '.join(MODALITIES)}")
        start, end = reader.window()
        return QuestionItem(
            item_id, reader.text("question"), reader.texts("keywords"), modality, start, end
        )
    raise reader.fail(f"unknown type; use one of {', '.join(ITEM_TYPES)}")


def read_object(path: Path, what: str) -> dict[str, Any]:
    """Read a JSON file that must hold an object; problems are a `CliError`."""
    try:
        data: Any = read_json(path)
    except OSError as exc:
        raise CliError(f"cannot read {what} {path}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise CliError(f"{what} {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise CliError(f"{what} {path} must hold a JSON object")
    return cast("dict[str, Any]", data)


def _read_complete(path: Path, data: dict[str, Any]) -> bool:
    value = data.get("boundaries_complete", False)
    if not isinstance(value, bool):
        raise CliError(
            f"golden file {path}: `boundaries_complete` must be true or false", help=[_FORMAT_HELP]
        )
    return value


def _read_window(path: Path, data: dict[str, Any]) -> tuple[int, int] | None:
    raw = data.get("boundary_window")
    if raw is None:
        return None
    shape = '`boundary_window` must be {"start": "H:MM:SS", "end": "H:MM:SS"}'
    if not isinstance(raw, dict):
        raise CliError(f"golden file {path}: {shape}", help=[_FORMAT_HELP])
    window = cast("dict[str, Any]", raw)
    times: list[int] = []
    for key in ("start", "end"):
        value = window.get(key)
        if not isinstance(value, str) or not _TIME.fullmatch(value):
            raise CliError(
                f"golden file {path}: {shape}, `{key}` is {value!r}", help=[_FORMAT_HELP]
            )
        times.append(parse_time(value))
    if times[1] <= times[0]:
        raise CliError(
            f"golden file {path}: `boundary_window` `end` must be later than `start`",
            help=[_FORMAT_HELP],
        )
    return times[0], times[1]


def load_golden(path: Path) -> Golden:
    """Load and validate a golden file; any problem is a `CliError` naming the file and item."""
    data = read_object(path, "golden file")
    video = data.get("video")
    raw_items = data.get("items")
    if not isinstance(video, str) or not video:
        raise CliError(f"golden file {path}: `video` must name the video file", help=[_FORMAT_HELP])
    if not isinstance(raw_items, list) or not raw_items:
        raise CliError(f"golden file {path}: `items` must be a non-empty list", help=[_FORMAT_HELP])
    items: list[Item] = []
    seen: set[str] = set()
    for index, raw in enumerate(cast("list[Any]", raw_items), start=1):
        if not isinstance(raw, dict):
            raise CliError(
                f"golden file {path}: item {index} must be an object", help=[_FORMAT_HELP]
            )
        item = _parse_item(path, index, cast("dict[str, Any]", raw))
        if item.id in seen:
            raise CliError(
                f"golden file {path}: duplicate item id {item.id!r}", help=[_FORMAT_HELP]
            )
        seen.add(item.id)
        items.append(item)
    return Golden(
        video=video,
        items=tuple(items),
        boundaries_complete=_read_complete(path, data),
        boundary_window=_read_window(path, data),
    )


def load_cuts(path: Path) -> list[tuple[int, int]]:
    """The `removed` ranges of a `cuts.json` as (start_ms, end_ms) pairs."""
    data = read_object(path, "cuts file")
    removed = data.get("removed")
    if not isinstance(removed, list):
        raise CliError(f"cuts file {path}: `removed` must be a list")
    ranges: list[tuple[int, int]] = []
    for entry in cast("list[Any]", removed):
        try:
            start = round(float(entry["start_s"]) * 1000)
            end = round(float(entry["end_s"]) * 1000)
        except (KeyError, TypeError, ValueError) as exc:
            raise CliError(f"cuts file {path}: each removed range needs start_s and end_s") from exc
        if end <= start:
            raise CliError(f"cuts file {path}: removed range {start / 1000}..{end / 1000} is empty")
        ranges.append((start, end))
    return ranges
