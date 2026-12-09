"""Frames stage: keyframes inside the kept ranges, duplicate marking, motion strip and activity.

Duplicates are marked with the fingerprint and a pixel test that leaves out the moving region
found in the motion strip (`media.dedup`); passing no mask restores the fingerprint-only rule.

Of the unique keyframes, one that shows a screen described earlier and has a quiet interval gets
`same_as`, the ms of that earlier frame; the describe stage copies its answer. A frame followed by
movement is described itself, because its motion comes from its own strip frames. Passing an empty
`may_reuse` to `mark_seen` gives no `same_as` at all.
"""

import bisect
from collections.abc import Mapping, Sequence

from analyze_video_axi.contracts import Frame, Frames, Range, StageContext, StageResult
from analyze_video_axi.media.dedup import (
    ACTIVITY_DIFF,
    ACTIVITY_MIN,
    Thumb,
    grey_thumb,
    interval_activity,
    mark_duplicates,
    mark_seen,
    moving_mask,
)
from analyze_video_axi.media.frames import (
    STRIP_STEP_MS,
    extract_keyframes,
    extract_strip,
    frame_name,
)


def _kept_end(ms: int, kept: Sequence[Range]) -> int:
    """End of the kept range holding `ms` (the frame's own range)."""
    for rng in kept:
        if rng["start_ms"] <= ms < rng["end_ms"]:
            return rng["end_ms"]
    return ms


def intervals(
    stamps: Sequence[int],
    duplicates: Mapping[int, int | None],
    kept: Sequence[Range],
    thumbs: Mapping[int, Thumb],
) -> dict[int, tuple[int, float]]:
    """`ms -> (end_ms, activity)` for every keyframe.

    `end_ms` is the end of the kept range, cut at the next unique keyframe. `activity` is measured
    over the strip thumbnails (keyed by strip ms) in `[ms, end_ms)`; a duplicate has 0.0.
    """
    unique = [ms for ms in stamps if duplicates[ms] is None]
    strip_ms = sorted(thumbs)
    spans: dict[int, tuple[int, float]] = {}
    for ms in stamps:
        end_ms = _kept_end(ms, kept)
        later = bisect.bisect_right(unique, ms)
        if later < len(unique):
            end_ms = min(end_ms, unique[later])
        inside = [thumbs[s] for s in strip_ms if ms <= s < end_ms] if duplicates[ms] is None else []
        spans[ms] = (end_ms, round(interval_activity(inside, diff=ACTIVITY_DIFF), 3))
    return spans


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

    thumbs = {ms: grey_thumb(job.strip_path(ms)) for ms in strip_ms}
    mask = moving_mask([(ms, thumbs[ms]) for ms in strip_ms], step_ms=STRIP_STEP_MS)
    duplicates = mark_duplicates([(ms, job.frame_path(ms)) for ms in stamps], mask)
    unique = [ms for ms in stamps if duplicates[ms] is None]

    spans = intervals(stamps, duplicates, kept, thumbs)
    quiet = {ms for ms in unique if spans[ms][1] < ACTIVITY_MIN}
    seen = mark_seen([(ms, job.frame_path(ms)) for ms in unique], mask, may_reuse=quiet)

    rows: list[Frame] = []
    for done, ms in enumerate(stamps, start=1):
        end_ms, activity = spans[ms]
        rows.append(
            {
                "ms": ms,
                "file": f"frames/{frame_name(ms)}",
                "duplicate_of": duplicates[ms],
                "same_as": seen.get(ms),
                "end_ms": end_ms,
                "activity": activity,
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
    reused = sum(1 for ms in unique if seen[ms] is not None)
    if reused:
        note += f"; {reused} repeat an earlier screen"
    if cap_hit:
        note += f"; frame cap hit at {ctx.options['max_frames']}"
    return StageResult(items=total, note=note)
