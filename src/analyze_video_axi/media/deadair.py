"""Dead-air detection: one ffmpeg pass for silent and frozen ranges, then a pure rule (design 2).

All times returned are integer milliseconds of source time.
"""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from analyze_video_axi.contracts import DeadAirSettings, DeadRange, Media, Range
from analyze_video_axi.media.ffmpeg import ffmpeg_bin, run_tool

SETTINGS: DeadAirSettings = {
    "silence_db": -40.0,
    "silence_s": 15.0,
    "freeze_noise": 0.003,
    "freeze_s": 20.0,
    "merge_gap_s": 30.0,
    "min_dead_s": 60.0,
}

EDGE_SNAP_MS = 1000  # a dead range ending this close to the end of the file runs to the end
_NUMBER = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
_PATTERNS = {
    kind: (
        re.compile(rf"{kind}_start:\s*{_NUMBER}"),
        re.compile(rf"{kind}_end:\s*{_NUMBER}"),
    )
    for kind in ("silence", "freeze")
}


def build_command(
    video: Path, *, has_audio: bool, settings: DeadAirSettings = SETTINGS
) -> list[str]:
    """The single decoding pass: frozen picture at 1 frame per second, silence on the audio."""
    freeze = f"fps=1,freezedetect=n={settings['freeze_noise']}:d={settings['freeze_s']:g}"
    cmd = [ffmpeg_bin(), "-hide_banner", "-nostats", "-i", str(video), "-vf", freeze]
    if has_audio:
        silence = f"silencedetect=noise={settings['silence_db']:g}dB:d={settings['silence_s']:g}"
        cmd += ["-af", silence]
    return [*cmd, "-f", "null", "-"]


def parse_ranges(log: str, kind: Literal["silence", "freeze"], duration_ms: int) -> list[list[int]]:
    """`[start_ms, end_ms]` pairs from the `<kind>_start:` and `<kind>_end:` log lines.

    A negative start is clamped to 0, an open range (no end line) closes at `duration_ms`.
    """
    start_re, end_re = _PATTERNS[kind]
    ranges: list[list[int]] = []
    open_start: int | None = None
    for line in log.splitlines():
        if match := start_re.search(line):
            open_start = max(0, round(float(match.group(1)) * 1000))
        elif (match := end_re.search(line)) and open_start is not None:
            end = min(round(float(match.group(1)) * 1000), duration_ms)
            if end > open_start:
                ranges.append([open_start, end])
            open_start = None
    if open_start is not None and duration_ms > open_start:
        ranges.append([open_start, duration_ms])
    return ranges


def merge_ranges(ranges: Sequence[Sequence[int]], gap_ms: int) -> list[list[int]]:
    """Merge ranges whose gap is at most `gap_ms`."""
    merged: list[list[int]] = []
    for start, end in sorted((r[0], r[1]) for r in ranges):
        if merged and start - merged[-1][1] <= gap_ms:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _subtract(ranges: Sequence[Sequence[int]], cut: Sequence[DeadRange]) -> list[list[int]]:
    """The parts of `ranges` that lie outside every range of `cut`."""
    pieces = [[r[0], r[1]] for r in ranges]
    for hole in cut:
        next_pieces: list[list[int]] = []
        for start, end in pieces:
            if hole["end_ms"] <= start or hole["start_ms"] >= end:
                next_pieces.append([start, end])
                continue
            if start < hole["start_ms"]:
                next_pieces.append([start, hole["start_ms"]])
            if hole["end_ms"] < end:
                next_pieces.append([hole["end_ms"], end])
        pieces = next_pieces
    return pieces


def plan_dead_air(
    silence: Sequence[Sequence[int]],
    freeze: Sequence[Sequence[int]],
    duration_ms: int,
    *,
    has_audio: bool,
    settings: DeadAirSettings = SETTINGS,
) -> tuple[list[DeadRange], list[DeadRange]]:
    """The rule of design decision 2: returns `(dead, candidates)`.

    With audio, silent ranges merged within `merge_gap_s` and at least `min_dead_s` long are dead
    air; frozen ranges outside them are only candidates (a narrated static slide is not dead).
    Without audio, the same rule runs on the frozen ranges.
    """
    gap_ms = round(settings["merge_gap_s"] * 1000)
    min_ms = round(settings["min_dead_s"] * 1000)
    source, reason = (silence, "silence") if has_audio else (freeze, "freeze")
    dead: list[DeadRange] = []
    for start, end in merge_ranges(source, gap_ms):
        end = min(end, duration_ms)
        if end - start < min_ms:
            continue
        if duration_ms - end <= EDGE_SNAP_MS:  # the audio stream often ends a moment early
            end = duration_ms
        dead.append({"start_ms": start, "end_ms": end, "reason": reason})
    candidates: list[DeadRange] = []
    if has_audio:
        keep_ms = round(settings["freeze_s"] * 1000)
        candidates = [
            {"start_ms": start, "end_ms": end, "reason": "freeze"}
            for start, end in _subtract(freeze, dead)
            if end - start >= keep_ms
        ]
    return dead, candidates


def kept_ranges(dead: Sequence[DeadRange], duration_ms: int) -> list[Range]:
    """The complement of `dead` inside `[0, duration_ms]`."""
    kept: list[Range] = []
    pos = 0
    for item in sorted(dead, key=lambda d: d["start_ms"]):
        if item["start_ms"] > pos:
            kept.append({"start_ms": pos, "end_ms": item["start_ms"]})
        pos = max(pos, item["end_ms"])
    if pos < duration_ms:
        kept.append({"start_ms": pos, "end_ms": duration_ms})
    return kept


def detect_ranges(video: Path, media: Media) -> tuple[list[list[int]], list[list[int]]]:
    """Run the detection pass; returns `(silence, freeze)` as `[start_ms, end_ms]` pairs."""
    duration_ms = media["duration_ms"]
    cmd = build_command(video, has_audio=media["has_audio"])
    timeout = max(600, duration_ms // 1000)  # measured: about 1/300 of the duration
    log = run_tool(cmd, timeout=timeout).stderr
    silence = parse_ranges(log, "silence", duration_ms) if media["has_audio"] else []
    return silence, parse_ranges(log, "freeze", duration_ms)
