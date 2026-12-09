"""Code evaluators: pure functions that score job artifacts against golden items.

No model, no I/O. Each evaluator returns a `Score` (or a small dataclass) so the report can show the
value, the counts behind it and the items that missed. All times are integer milliseconds.
"""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from analyze_video_axi.bench.golden import (
    BoundaryItem,
    KindItem,
    MotionItem,
    QuestionItem,
    SoundItem,
    SpeechItem,
    TextItem,
)
from analyze_video_axi.contracts import (
    Frame,
    Frames,
    Manifest,
    Scenes,
    Sounds,
    Transcript,
    fmt_time,
    overlaps,
)

_PUNCT = re.compile(r"[^\w\s]")


@dataclass(frozen=True)
class Score:
    """One measured value: `value` is None when nothing was measured (no items of that type)."""

    name: str
    value: float | None
    hits: int
    total: int
    misses: tuple[str, ...] = ()
    extra: dict[str, float] = field(default_factory=lambda: dict[str, float]())

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "hits": self.hits,
            "total": self.total,
            "misses": list(self.misses),
            "extra": dict(self.extra),
        }


def _ratio(name: str, hits: int, total: int, misses: list[str], **extra: float) -> Score:
    value = hits / total if total else None
    return Score(name, value, hits, total, tuple(misses), dict(extra))


def norm_text(text: str) -> str:
    """Whitespace- and case-normalised, punctuation kept (for on-screen text and code)."""
    return " ".join(text.lower().split())


def norm_words(text: str) -> str:
    """Case-normalised words only: punctuation becomes a space (for speech and keywords)."""
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def _unique(frames: Frames) -> list[Frame]:
    return [f for f in frames["frames"] if f["duplicate_of"] is None]


def frame_at(frames: Frames, ms: int) -> Frame | None:
    """The unique frame whose interval [ms, end_ms) covers the time, if any."""
    for frame in _unique(frames):
        if frame["ms"] <= ms < frame["end_ms"]:
            return frame
    return None


# --- golden item evaluators ----------------------------------------------------------------------


def text_recall(frames: Frames, items: Sequence[TextItem]) -> Score:
    """Share of expected strings found in the `text` of the frame covering each item's time."""
    hits, total = 0, 0
    misses: list[str] = []
    for item in items:
        frame = frame_at(frames, item.time_ms)
        haystack = norm_text(frame["text"]) if frame else ""
        for string in item.strings:
            total += 1
            if norm_text(string) in haystack:
                hits += 1
            else:
                misses.append(f"{item.id}: {string!r}")
    return _ratio("text_recall", hits, total, misses)


def kind_accuracy(frames: Frames, items: Sequence[KindItem]) -> Score:
    hits = 0
    misses: list[str] = []
    for item in items:
        frame = frame_at(frames, item.time_ms)
        got = frame["kind"] if frame else "(no frame)"
        if got == item.kind:
            hits += 1
        else:
            misses.append(f"{item.id}: expected {item.kind}, got {got}")
    return _ratio("kind_accuracy", hits, len(items), misses)


def _speech_in(transcript: Transcript, start_ms: int, end_ms: int) -> str:
    texts = [
        s["text"]
        for s in transcript["segments"]
        if overlaps(s["start_ms"], s["end_ms"], start_ms, end_ms)
    ]
    return norm_words(" ".join(texts))


def speech_recall(transcript: Transcript, items: Sequence[SpeechItem]) -> Score:
    """Share of expected spoken terms found in the segments overlapping each item's window."""
    hits, total = 0, 0
    misses: list[str] = []
    for item in items:
        spoken = f" {_speech_in(transcript, item.start_ms, item.end_ms)} "
        for term in item.terms:
            total += 1
            if f" {norm_words(term)} " in spoken:
                hits += 1
            else:
                misses.append(f"{item.id}: {term!r}")
    return _ratio("speech_recall", hits, total, misses)


def motion_f1(frames: Frames, items: Sequence[MotionItem]) -> Score:
    """F1 of "window is active". Predicted active = a frame in the window carries motion text."""
    tp = fp = fn = tn = 0
    misses: list[str] = []
    for item in items:
        predicted = any(
            f["motion"].strip()
            for f in _unique(frames)
            if overlaps(f["ms"], f["end_ms"], item.start_ms, item.end_ms)
        )
        if predicted and item.active:
            tp += 1
        elif predicted:
            fp += 1
            misses.append(f"{item.id}: predicted active, expected static")
        elif item.active:
            fn += 1
            misses.append(f"{item.id}: predicted static, expected active")
        else:
            tn += 1
    if not items:
        return Score("motion_f1", None, 0, 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if tp + fp + fn == 0:  # only static windows, all predicted static
        f1 = 1.0
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Score(
        "motion_f1",
        f1,
        tp + tn,
        len(items),
        tuple(misses),
        {"precision": precision, "recall": recall},
    )


def boundary_recall(scenes: Scenes, items: Sequence[BoundaryItem]) -> Score:
    """Share of topic changes that have a scene start within the item's tolerance."""
    hits = 0
    misses: list[str] = []
    starts = [s["start_ms"] for s in scenes["scenes"]]
    for item in items:
        near = min((abs(s - item.time_ms) for s in starts), default=None)
        if near is not None and near <= item.tolerance_ms:
            hits += 1
        else:
            gap = "no scenes" if near is None else f"nearest scene start {near / 1000:.1f} s away"
            misses.append(f"{item.id}: {gap}")
    return _ratio("boundary_recall", hits, len(items), misses)


def boundary_precision(scenes: Scenes, items: Sequence[BoundaryItem]) -> Score:
    """Share of scene starts (after the first) that sit at a listed boundary.

    Only meaningful when the list is complete. Starts go in time order; each takes the nearest
    item not used yet whose tolerance covers it, so two starts near one item count once.
    """
    starts = sorted(s["start_ms"] for s in scenes["scenes"])[1:]
    unused = list(items)
    hits = 0
    misses: list[str] = []
    for start in starts:
        fits = [i for i in unused if abs(i.time_ms - start) <= i.tolerance_ms]
        if fits:
            unused.remove(min(fits, key=lambda i: abs(i.time_ms - start)))
            hits += 1
        else:
            misses.append(f"scene start at {fmt_time(start)}: no boundary within tolerance")
    return _ratio("boundary_precision", hits, len(starts), misses)


def scenes_in_window(scenes: Scenes, window: tuple[int, int] | None) -> Scenes:
    """The scenes that start strictly inside the window, after the scene covering its start.

    The covering scene (the last one starting at or before the window start) comes first, so it
    counts as "the first scene" and not as a boundary. `None` keeps every scene.
    """
    if window is None:
        return scenes
    lo, hi = window
    ordered = sorted(scenes["scenes"], key=lambda s: s["start_ms"])
    before = [s for s in ordered if s["start_ms"] <= lo]
    inside = [s for s in ordered if lo < s["start_ms"] < hi]
    return {"scenes": before[-1:] + inside}


def sound_recall(sounds: Sounds, items: Sequence[SoundItem]) -> Score:
    """Share of expected sounds that have an event with that label (substring) in the window."""
    hits = 0
    misses: list[str] = []
    for item in items:
        label = norm_words(item.label)
        found = any(
            label in norm_words(e["label"])
            for e in sounds["events"]
            if overlaps(e["start_ms"], e["end_ms"], item.start_ms, item.end_ms)
        )
        if found:
            hits += 1
        else:
            misses.append(f"{item.id}: no {item.label!r} event")
    return _ratio("sound_recall", hits, len(items), misses)


@dataclass(frozen=True)
class Answerable:
    """Questions whose keywords all appear in the window: speech alone against every source."""

    total: int
    speech_only: int
    full: int
    by_modality: dict[str, dict[str, int]]
    missed_full: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "speech_only": self.speech_only,
            "full": self.full,
            "by_modality": self.by_modality,
            "missed_full": list(self.missed_full),
        }


def _all_sources_in(
    transcript: Transcript, frames: Frames, sounds: Sounds, scenes: Scenes, lo: int, hi: int
) -> str:
    parts = [_speech_in(transcript, lo, hi)]
    for f in _unique(frames):
        if overlaps(f["ms"], f["end_ms"], lo, hi):
            parts.append(
                norm_words(" ".join((f["title"], f["description"], f["text"], f["motion"])))
            )
    parts += [
        norm_words(e["label"])
        for e in sounds["events"]
        if overlaps(e["start_ms"], e["end_ms"], lo, hi)
    ]
    parts += [
        norm_words(f"{s['title']} {s['summary']}")
        for s in scenes["scenes"]
        if overlaps(s["start_ms"], s["end_ms"], lo, hi)
    ]
    return " ".join(p for p in parts if p)


def _has_all(corpus: str, keywords: Sequence[str]) -> bool:
    padded = f" {corpus} "
    return all(f" {norm_words(k)} " in padded for k in keywords)


def answerable(
    transcript: Transcript,
    frames: Frames,
    sounds: Sounds,
    scenes: Scenes,
    items: Sequence[QuestionItem],
) -> Answerable:
    """Per question: are all keywords in the window of the transcript alone, and in every source.

    `by_modality[m]` = `{"total", "speech_only", "full"}`; the gap between `speech_only` and `full`
    is what the visual and sound index adds over the transcript.
    """
    by_modality: dict[str, dict[str, int]] = {}
    speech_total = full_total = 0
    missed: list[str] = []
    for item in items:
        speech = _has_all(_speech_in(transcript, item.start_ms, item.end_ms), item.keywords)
        corpus = _all_sources_in(transcript, frames, sounds, scenes, item.start_ms, item.end_ms)
        full = _has_all(corpus, item.keywords)
        row = by_modality.setdefault(item.modality, {"total": 0, "speech_only": 0, "full": 0})
        row["total"] += 1
        row["speech_only"] += int(speech)
        row["full"] += int(full)
        speech_total += int(speech)
        full_total += int(full)
        if not full:
            missed.append(f"{item.id}: {item.question}")
    return Answerable(len(items), speech_total, full_total, by_modality, tuple(missed))


# --- dead air ------------------------------------------------------------------------------------


def _merge(ranges: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(r for r in ranges if r[1] > r[0]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _length(ranges: Sequence[tuple[int, int]]) -> int:
    return sum(end - start for start, end in ranges)


def _intersection(a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]]) -> int:
    total = 0
    for a_start, a_end in a:
        for b_start, b_end in b:
            total += max(0, min(a_end, b_end) - max(a_start, b_start))
    return total


def deadair_iou(reference: Sequence[tuple[int, int]], detected: Sequence[tuple[int, int]]) -> Score:
    """Intersection over union of two sets of ranges (time covered by both / by either)."""
    ref, det = _merge(reference), _merge(detected)
    inter = _intersection(ref, det)
    union = _length(ref) + _length(det) - inter
    value = inter / union if union else 1.0
    return Score("deadair_iou", value, inter, union)


def nothing_in_dead_air(
    frames: Frames,
    transcript: Transcript,
    sounds: Sounds,
    ranges: Sequence[tuple[int, int]],
    inset_ms: int = 0,
) -> Score:
    """Share of indexed items (frames, segments, sound events) that lie outside the dead ranges.

    Each range shrinks by `inset_ms` on both sides (stream-copy cuts snap to a keyframe).
    """
    inner = [(s + inset_ms, e - inset_ms) for s, e in _merge(ranges) if e - s > 2 * inset_ms]
    misses: list[str] = []
    total = 0

    def check(label: str, start: int, end: int) -> None:
        nonlocal total
        total += 1
        if any(overlaps(start, end, lo, hi) for lo, hi in inner):
            misses.append(label)

    for frame in _unique(frames):
        check(f"frame at {frame['ms']} ms", frame["ms"], frame["ms"] + 1)
    for seg in transcript["segments"]:
        check(f"segment at {seg['start_ms']} ms", seg["start_ms"], seg["end_ms"])
    for event in sounds["events"]:
        check(
            f"sound {event['label']} at {event['start_ms']} ms", event["start_ms"], event["end_ms"]
        )
    return _ratio("nothing_in_dead_air", total - len(misses), total, misses)


# --- run quality ---------------------------------------------------------------------------------


def failed_frame_rate(frames: Frames) -> Score:
    """Share of unique frames whose description failed (lower is better)."""
    unique = _unique(frames)
    failed = [f for f in unique if f["status"] == "failed"]
    misses = [f"frame at {f['ms']} ms" for f in failed]
    return _ratio("failed_frames", len(failed), len(unique), misses)


def peak_vram_mb(manifest: Manifest) -> int | None:
    peaks = [s["vram_mb"] for s in manifest["stages"].values() if s["vram_mb"] is not None]
    return max(peaks) if peaks else None


def scene_count_delta(count: int, baseline: int) -> Score:
    """Relative difference of the scene count to a baseline run (lower is better)."""
    value = abs(count - baseline) / baseline if baseline else None
    return Score("scene_count_delta", value, count, baseline)


@dataclass(frozen=True)
class Latency:
    frame_p50_s: float | None
    frame_p95_s: float | None
    frames_timed: int
    stage_seconds: dict[str, float]
    total_s: float
    kept_s: float
    rtf: float | None  # total stage seconds / kept seconds; <= 1 means faster than real time

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame_p50_s": self.frame_p50_s,
            "frame_p95_s": self.frame_p95_s,
            "frames_timed": self.frames_timed,
            "stage_seconds": self.stage_seconds,
            "total_s": self.total_s,
            "kept_s": self.kept_s,
            "rtf": self.rtf,
        }


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of an ascending, non-empty sequence."""
    rank = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[rank - 1]


def latency_stats(frames: Frames, manifest: Manifest, kept_ms: int) -> Latency:
    """p50/p95 of the model seconds per described frame and the real-time factor of the index."""
    seconds = sorted(
        f["seconds"] for f in _unique(frames) if f["status"] == "ok" and f["seconds"] > 0
    )
    stage_seconds = {name: state["seconds"] for name, state in manifest["stages"].items()}
    total = sum(stage_seconds.values())
    kept_s = kept_ms / 1000
    return Latency(
        _percentile(seconds, 0.50) if seconds else None,
        _percentile(seconds, 0.95) if seconds else None,
        len(seconds),
        stage_seconds,
        total,
        kept_s,
        total / kept_s if kept_s > 0 else None,
    )
