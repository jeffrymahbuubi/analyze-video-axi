"""`index <video>`: process a video into a stored job, or return the cached job."""

import argparse
from pathlib import Path

from analyze_video_axi import pipeline
from analyze_video_axi.contracts import CliError, IndexOptions, Payload
from analyze_video_axi.models import vlm_choice

SUMMARY = "Index a video file (speech, frames, scenes, sounds); cached when already indexed"
DEFAULT_MAX_FRAMES = 900
DEFAULT_SCENE_THRESHOLD = 0.10

_EXAMPLES = """\
examples:
  analyze-video-axi index talk.mp4
  analyze-video-axi index talk.mp4 --from-stage describe
  analyze-video-axi index talk.mp4 --model 8b-4bit --max-frames 400
"""


def configure(parser: argparse.ArgumentParser) -> None:
    parser.epilog = _EXAMPLES
    parser.add_argument("video", help="path to a local video file")
    parser.add_argument("--force", action="store_true", help="rerun every stage")
    parser.add_argument(
        "--from-stage",
        metavar="STAGE",
        help="rerun this stage and every later one "
        "(probe, deadair, audio, transcribe, sounds, frames, describe, scenes)",
    )
    parser.add_argument(
        "--no-skip-dead-air",
        dest="skip_dead_air",
        action="store_false",
        help="process the whole file instead of skipping dead air; "
        "dead-air ranges are still recorded",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=DEFAULT_MAX_FRAMES,
        help="keyframe budget",
    )
    parser.add_argument(
        "--scene-threshold",
        type=float,
        default=DEFAULT_SCENE_THRESHOLD,
        help="ffmpeg scene-change threshold, 0 to 1",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cuda or cpu; auto uses the GPU when usable",
    )
    parser.add_argument(
        "--model",
        metavar="NAME",
        default=None,
        help="description model: 4b (default) or 8b-4bit (slower, CUDA only, needs the 8b extra); "
        "a job keeps its model until --model names another",
    )


def run(args: argparse.Namespace) -> Payload:
    max_frames: int = args.max_frames
    threshold: float = args.scene_threshold
    if max_frames < 1:
        raise CliError(
            f"--max-frames must be at least 1, got {max_frames}",
            help=["Run `analyze-video-axi index --help` for the valid flags"],
            code=2,
        )
    if not 0 < threshold <= 1:
        raise CliError(
            f"--scene-threshold must be above 0 and at most 1, got {threshold}",
            help=["Run `analyze-video-axi index --help` for the valid flags"],
            code=2,
        )
    model: str | None = args.model
    if model is not None:
        vlm_choice(model)
    options: IndexOptions = {
        "skip_dead_air": bool(args.skip_dead_air),
        "max_frames": max_frames,
        "scene_threshold": threshold,
        "device": str(args.device),
    }
    if model is not None:
        options["model"] = model
    return pipeline.run_index(
        Path(str(args.video)).expanduser(),
        options,
        force=bool(args.force),
        from_stage=args.from_stage,
    )
