"""Transcribe stage: speech to timed text for the kept ranges, in source time."""

from analyze_video_axi import backends
from analyze_video_axi.contracts import CliError, Segment, StageContext, StageResult, Transcript


def run(ctx: StageContext) -> StageResult:
    job = ctx.job
    wavs = job.load_audio()["wavs"]
    if not wavs:  # no audio stream, or nothing kept: nothing to transcribe
        empty: Transcript = {"segments": []}
        job.save("transcript", empty)
        return StageResult(skipped=True, note="no audio to transcribe")

    missing = [w["file"] for w in wavs if not (job.dir / w["file"]).exists()]
    if missing:
        raise CliError(
            f"audio work files are missing ({len(missing)} of {len(wavs)}, first: {missing[0]})",
            help=["Run `analyze-video-axi index <video> --from-stage audio` to recreate them"],
        )

    segments: list[Segment] = []
    asr = backends.get_asr(ctx.options["device"])
    try:
        ctx.progress(0, len(wavs))
        for done, wav in enumerate(wavs, start=1):
            lo, hi = wav["start_ms"], wav["end_ms"]
            for seg in asr.transcribe(job.dir / wav["file"]):
                text = seg["text"].strip()
                start = min(max(seg["start_ms"] + lo, lo), hi)
                end = min(max(seg["end_ms"] + lo, start), hi)
                if text and start < hi:
                    segments.append({"start_ms": start, "end_ms": end, "text": text})
            ctx.progress(done, len(wavs))
    finally:
        asr.close()

    segments.sort(key=lambda s: (s["start_ms"], s["end_ms"]))
    transcript: Transcript = {"segments": segments}
    job.save("transcript", transcript)
    return StageResult(items=len(segments))
