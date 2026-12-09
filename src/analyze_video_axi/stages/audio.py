"""Stage audio: extract the kept ranges as 16 kHz mono WAV files and write `audio.json`."""

from analyze_video_axi.contracts import AudioIndex, Media, StageContext, StageResult
from analyze_video_axi.media.audio import SAMPLE_RATE, extract_wavs
from analyze_video_axi.media.probe import probe_media


def _media(ctx: StageContext) -> Media:
    media = ctx.job.manifest()["media"]
    return media if media is not None else probe_media(ctx.video)


def run(ctx: StageContext) -> StageResult:
    if not _media(ctx)["has_audio"]:
        empty: AudioIndex = {"sample_rate": SAMPLE_RATE, "wavs": []}
        ctx.job.save("audio", empty)  # later stages read this file and find nothing to do
        return StageResult(skipped=True, note="no audio stream")
    kept = ctx.job.load_deadair()["kept"]
    wavs = extract_wavs(ctx.video, ctx.job.dir, kept, ctx.progress)
    index: AudioIndex = {"sample_rate": SAMPLE_RATE, "wavs": wavs}
    ctx.job.save("audio", index)
    return StageResult(items=len(wavs))
