"""Stage probe: read duration, size, frame rate, codec and whether there is an audio stream."""

from analyze_video_axi.contracts import StageContext, StageResult
from analyze_video_axi.media.probe import probe_media


def run(ctx: StageContext) -> StageResult:
    media = probe_media(ctx.video)
    return StageResult(items=1, media=media)
