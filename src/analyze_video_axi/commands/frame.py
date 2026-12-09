"""`frame <job> --at <time> [--crop x,y,w,h]`: one exact full-resolution frame from the original."""

import argparse
from pathlib import Path

from PIL import Image

from analyze_video_axi.contracts import CliError, Payload, fmt_time, parse_time
from analyze_video_axi.media.frames import extract_exact_frame
from analyze_video_axi.store import open_job

SUMMARY = "Extract one full-resolution frame (optionally cropped) from the original video"

_CROP_HELP = "Use --crop x,y,w,h in source pixels, for example --crop 0,100,900,500"


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("job", help="job id or unique prefix (at least 4 characters)")
    parser.add_argument("--at", required=True, help="time such as 0:41:10, 2470 or 2470s")
    parser.add_argument("--crop", help="region in source pixels as x,y,w,h")


def _parse_crop(text: str) -> tuple[int, int, int, int]:
    parts = text.split(",")
    if len(parts) != 4 or not all(p.strip().isdigit() for p in parts):
        raise CliError(f"invalid --crop {text!r}", help=[_CROP_HELP], code=2)
    x, y, w, h = (int(p) for p in parts)
    if w <= 0 or h <= 0:
        raise CliError("--crop width and height must be greater than 0", help=[_CROP_HELP], code=2)
    return x, y, w, h


def run(args: argparse.Namespace) -> Payload:
    job = open_job(str(args.job))
    at_ms = parse_time(str(args.at))
    crop = _parse_crop(str(args.crop)) if args.crop else None
    manifest = job.manifest()
    media = manifest["media"]
    if media is not None:
        if at_ms >= media["duration_ms"]:
            raise CliError(
                f"--at {fmt_time(at_ms)} is past the end of the video "
                f"(duration {fmt_time(media['duration_ms'])})",
                help=[f"Use a time before {fmt_time(media['duration_ms'])}"],
                code=2,
            )
        if crop is not None and (
            crop[0] + crop[2] > media["width"] or crop[1] + crop[3] > media["height"]
        ):
            raise CliError(
                f"--crop {args.crop} does not fit the {media['width']}x{media['height']} frame",
                help=[f"Keep x+w <= {media['width']} and y+h <= {media['height']}"],
                code=2,
            )

    suffix = "" if crop is None else "-" + "-".join(str(v) for v in crop)
    out = job.dir / "extracted" / f"t{at_ms:08d}{suffix}.jpg"
    if not out.is_file():
        source = Path(manifest["source"]["path"])
        if not source.is_file():
            raise CliError(
                f"the original video is gone: {source}",
                help=[
                    f"Stored keyframes are still available: run `analyze-video-axi frames {job.id}`"
                ],
            )
        extract_exact_frame(source, at_ms, out, crop)
    with Image.open(out) as image:
        width, height = image.size
    hint = (
        f"Zoom into a region with `analyze-video-axi frame {job.id} --at {args.at} --crop x,y,w,h`"
    )
    return Payload(
        data={
            "job": job.id,
            "at": fmt_time(at_ms),
            "path": str(out.absolute()),
            "width": width,
            "height": height,
        },
        help=[] if crop else [hint],
    )
