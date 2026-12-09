"""Stage deadair: find the ranges to skip and write `deadair.json` (kept ranges, source time)."""

from analyze_video_axi.contracts import DeadAir, Media, StageContext, StageResult, fmt_time
from analyze_video_axi.media.deadair import (
    SETTINGS,
    detect_ranges,
    kept_ranges,
    plan_dead_air,
)
from analyze_video_axi.media.probe import probe_media


def _media(ctx: StageContext) -> Media:
    media = ctx.job.manifest()["media"]
    return media if media is not None else probe_media(ctx.video)


def run(ctx: StageContext) -> StageResult:
    media = _media(ctx)
    duration_ms = media["duration_ms"]
    silence, freeze = detect_ranges(ctx.video, media)
    dead, candidates = plan_dead_air(silence, freeze, duration_ms, has_audio=media["has_audio"])
    skip = ctx.options["skip_dead_air"]
    document: DeadAir = {
        "settings": SETTINGS,
        "silence": silence,
        "freeze": freeze,
        "dead": dead,
        "candidates": candidates,
        "kept": kept_ranges(dead, duration_ms)
        if skip
        else [{"start_ms": 0, "end_ms": duration_ms}],
    }
    ctx.job.save("deadair", document)
    ctx.progress(1, 1)
    skipped_ms = sum(d["end_ms"] - d["start_ms"] for d in dead)
    if not skip:
        note = f"{len(dead)} dead-air ranges recorded, not skipped"
    elif dead:
        note = f"skipping {len(dead)} ranges, {fmt_time(skipped_ms)} of {fmt_time(duration_ms)}"
    else:
        note = "no dead air"
    if skip and not document["kept"]:
        note += "; the whole file is dead air"
    return StageResult(items=len(dead), note=note)
