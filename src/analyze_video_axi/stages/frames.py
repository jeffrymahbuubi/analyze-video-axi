"""Frames stage: keyframes inside the kept ranges, duplicate marking, motion strip and activity."""

import bisect

from analyze_video_axi.contracts import Frame, Frames, Range, StageContext, StageResult
from analyze_video_axi.media.dedup import (
    ACTIVITY_DIFF,
    grey_thumb,
    interval_activity,
    mark_duplicates,
)
from analyze_video_axi.media.frames import (
    STRIP_STEP_MS,
    extract_keyframes,
    extract_strip,
    frame_name,
)


def _kept_end(ms: int, kept: list[Range]) -> int:
    """End of the kept range holding `ms` (the frame's own range)."""
    for rng in kept:
        if rng["start_ms"] <= ms < rng["end_ms"]:
            return rng["end_ms"]
    return ms


def run(ctx: StageContext) -> StageResult:
    job = ctx.job
    kept = job.load_deadair()["kept"]
    frames_dir = job.dir / "frames"
    strip_dir = job.dir / "work" / "strip"
    for folder in (frames_dir, strip_dir):  # a rerun starts clean
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.jpg"):
            old.unlink()

    stamps, cap_hit = extract_keyframes(
        ctx.video,
        frames_dir,
        kept,
        scene_threshold=ctx.options["scene_threshold"],
        max_frames=ctx.options["max_frames"],
    )
    strip_ms = extract_strip(ctx.video, strip_dir, kept, step_ms=STRIP_STEP_MS)
    total = len(stamps)
    ctx.progress(0, total)

    duplicates = mark_duplicates([(ms, job.frame_path(ms)) for ms in stamps])
    unique = [ms for ms in stamps if duplicates[ms] is None]
    thumbs = {ms: grey_thumb(job.strip_path(ms)) for ms in strip_ms}

    rows: list[Frame] = []
    for done, ms in enumerate(stamps, start=1):
        end_ms = _kept_end(ms, kept)
        later = bisect.bisect_right(unique, ms)
        if later < len(unique):
            end_ms = min(end_ms, unique[later])
        inside = [thumbs[s] for s in strip_ms if ms <= s < end_ms] if duplicates[ms] is None else []
        rows.append(
            {
                "ms": ms,
                "file": f"frames/{frame_name(ms)}",
                "duplicate_of": duplicates[ms],
                "end_ms": end_ms,
                "activity": round(interval_activity(inside, diff=ACTIVITY_DIFF), 3),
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
        ctx.progress(done, total)

    doc: Frames = {"strip_step_ms": STRIP_STEP_MS, "cap_hit": cap_hit, "frames": rows}
    job.save("frames", doc)
    note = f"{len(unique)} unique of {total} frames, {len(strip_ms)} strip frames"
    if cap_hit:
        note += f"; frame cap hit at {ctx.options['max_frames']}"
    return StageResult(items=total, note=note)
