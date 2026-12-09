"""Frame extraction with ffmpeg: keyframes, the low-resolution motion strip and exact frames.

All times are integer milliseconds of source time; frame files are named by that time.
"""

import bisect
import re
from collections.abc import Sequence
from pathlib import Path

from analyze_video_axi.contracts import CliError, Range
from analyze_video_axi.media.ffmpeg import ffmpeg_bin, run_tool

MAX_FRAME_WIDTH = 1568
STRIP_WIDTH = 640
STRIP_STEP_MS = 2000
SAFETY_FACTOR = 4  # ffmpeg stops after this many times max_frames (a runaway scene detector)

_SHOWINFO_PTS = re.compile(r"Parsed_showinfo.*?\bpts_time:\s*(?P<pts>[0-9]+(?:\.[0-9]+)?)")


def frame_name(ms: int) -> str:
    return f"t{ms:08d}.jpg"


def strip_name(ms: int) -> str:
    return f"s{ms:08d}.jpg"


def kept_seconds(kept: Sequence[Range]) -> float:
    return sum(r["end_ms"] - r["start_ms"] for r in kept) / 1000


def frame_floor_s(kept_s: float, max_frames: int) -> float:
    """Seconds that must pass between keyframes absent a scene change.

    The time floor gets half of the budget, `max(1, kept / (max_frames // 2))`, so scene changes
    have room on top of it.
    """
    if kept_s <= 0 or max_frames <= 0:
        return 1.0
    return max(1.0, kept_s / max(1, max_frames // 2))


def _kept_position(ms: int, kept: Sequence[Range]) -> int:
    """Milliseconds of kept time before `ms` (a time in a gap counts as the range before it)."""
    before = 0
    for rng in kept:
        if ms < rng["end_ms"]:
            return before + max(0, ms - rng["start_ms"])
        before += rng["end_ms"] - rng["start_ms"]
    return before


def thin_keyframes(stamps: Sequence[int], kept: Sequence[Range], max_frames: int) -> list[int]:
    """Exactly `max_frames` of `stamps`, spread evenly over the kept time; all of them when fewer.

    The first frame of each kept range survives (when the budget allows). The rest are the
    candidates nearest to evenly spaced targets over the kept duration.
    """
    ordered = sorted(stamps)
    if len(ordered) <= max_frames:
        return ordered
    firsts: list[int] = []
    for rng in kept:
        index = bisect.bisect_left(ordered, rng["start_ms"])
        if index < len(ordered) and ordered[index] < rng["end_ms"]:
            firsts.append(ordered[index])
    if len(firsts) > max_frames:
        return _spread(firsts, [], max_frames, kept)
    return _spread([ms for ms in ordered if ms not in firsts], firsts, max_frames, kept)


def _spread(pool: list[int], chosen: list[int], count: int, kept: Sequence[Range]) -> list[int]:
    """`chosen` plus pool members nearest to evenly spaced targets, `count` in all, sorted."""
    positions = [_kept_position(ms, kept) for ms in pool]
    need = count - len(chosen)
    total = sum(r["end_ms"] - r["start_ms"] for r in kept)
    result = list(chosen)
    for i in range(need):
        target = (i + 0.5) * total / need
        at = bisect.bisect_left(positions, target)
        if at > 0 and (at == len(pool) or target - positions[at - 1] <= positions[at] - target):
            at -= 1
        result.append(pool.pop(at))
        positions.pop(at)
    return sorted(result)


def select_expr(kept: Sequence[Range], scene_threshold: float, floor_s: float) -> str:
    """The `select` expression: only inside kept ranges, then first frame OR scene change OR floor.

    A range is `[start, end)`, so a frame exactly at the start of dead air is not picked.
    """
    inside = "+".join(
        f"gte(t,{r['start_ms'] / 1000:.3f})*lt(t,{r['end_ms'] / 1000:.3f})" for r in kept
    )
    pick = (
        f"isnan(prev_selected_t)+gt(scene,{scene_threshold})+gte(t-prev_selected_t,{floor_s:.3f})"
    )
    return f"({inside})*({pick})"


def parse_showinfo_ms(stderr: str) -> list[int]:
    """Timestamps (ms) of the frames that passed `showinfo`, in output order."""
    return [round(float(m.group("pts")) * 1000) for m in _SHOWINFO_PTS.finditer(stderr)]


def extract_keyframes(
    video: Path,
    frames_dir: Path,
    kept: Sequence[Range],
    *,
    scene_threshold: float,
    max_frames: int,
) -> tuple[list[int], bool]:
    """One decode pass over the kept ranges. Writes `t{ms:08d}.jpg`; returns (ms list, cap_hit).

    When more than `max_frames` candidates come out (a scene-dense video) they are thinned to
    exactly `max_frames`, evenly over the kept time, the thinned files are deleted and `cap_hit`
    is True. The video is never cut off by position.
    """
    frames_dir.mkdir(parents=True, exist_ok=True)
    if not kept or max_frames <= 0:
        return [], False
    kept_s = kept_seconds(kept)
    floor_s = frame_floor_s(kept_s, max_frames)
    vf = (
        f"select='{select_expr(kept, scene_threshold, floor_s)}',"
        f"scale='min({MAX_FRAME_WIDTH},iw)':-2,showinfo"
    )
    cmd = [
        ffmpeg_bin(),
        "-y",
        "-hide_banner",
        "-i",
        str(video),
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(max_frames * SAFETY_FACTOR),
        "-q:v",
        "4",
        str(frames_dir / "raw-%06d.jpg"),
    ]
    result = run_tool(cmd, timeout=max(600, int(kept_s * 2)))
    stamps = parse_showinfo_ms(result.stderr)
    raw_files = sorted(frames_dir.glob("raw-*.jpg"))
    taken: list[int] = []
    seen: set[int] = set()
    for index, raw in enumerate(raw_files):
        ms = stamps[index] if index < len(stamps) else (taken[-1] + 1 if taken else 0)
        while ms in seen:
            ms += 1
        seen.add(ms)
        raw.replace(frames_dir / frame_name(ms))
        taken.append(ms)
    taken.sort()
    keep = thin_keyframes(taken, kept, max_frames)
    for ms in set(taken) - set(keep):
        (frames_dir / frame_name(ms)).unlink(missing_ok=True)
    return keep, len(keep) < len(taken)


def extract_strip(
    video: Path,
    strip_dir: Path,
    kept: Sequence[Range],
    *,
    step_ms: int = STRIP_STEP_MS,
) -> list[int]:
    """One 640 px frame every `step_ms` of kept time, named `s{ms:08d}.jpg`; returns the ms list.

    Each kept range starts its own grid at its start, so every strip time is a source time.
    """
    strip_dir.mkdir(parents=True, exist_ok=True)
    taken: list[int] = []
    for index, rng in enumerate(kept):
        start, end = rng["start_ms"], rng["end_ms"]
        if end <= start:
            continue
        pattern = strip_dir / f"raw{index:03d}-%06d.jpg"
        cmd = [
            ffmpeg_bin(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start / 1000:.3f}",
            "-t",
            f"{(end - start) / 1000:.3f}",
            "-i",
            str(video),
            "-vf",
            f"fps=1000/{step_ms},scale={STRIP_WIDTH}:-2",
            "-q:v",
            "5",
            str(pattern),
        ]
        run_tool(cmd, timeout=max(600, int((end - start) / 1000 * 2)))
        for raw in sorted(strip_dir.glob(f"raw{index:03d}-*.jpg")):
            ms = start + (int(raw.stem.rsplit("-", 1)[1]) - 1) * step_ms
            if ms >= end:
                raw.unlink()  # the fps filter may pad one frame past the range
                continue
            raw.replace(strip_dir / strip_name(ms))
            taken.append(ms)
    taken.sort()
    return taken


def extract_exact_frame(
    video: Path,
    ms: int,
    out: Path,
    crop: tuple[int, int, int, int] | None = None,
) -> None:
    """One full-resolution JPEG at `ms` from the original; `crop` is x,y,w,h in source pixels."""
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f"{out.stem}.part{out.suffix}")
    cmd = [
        ffmpeg_bin(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{ms / 1000:.3f}",
        "-i",
        str(video),
        "-frames:v",
        "1",
    ]
    if crop is not None:
        x, y, w, h = crop
        # 4:4:4 first: with subsampled chroma ffmpeg rounds odd crop sizes and offsets down
        cmd += ["-vf", f"format=yuv444p,crop={w}:{h}:{x}:{y}"]
    cmd += ["-q:v", "2", str(part)]
    try:
        run_tool(cmd, timeout=120)
        if not part.is_file():
            raise CliError(f"no frame was produced at {ms} ms; the time may be past the end")
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)
