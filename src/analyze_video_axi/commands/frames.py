"""`frames <job>`: unique keyframes with description and image path (never image data)."""

import argparse
from collections.abc import Sequence
from typing import Any

from analyze_video_axi.commands.scenes import (
    CLI,
    add_list_args,
    add_window_args,
    check_paging,
    flag_text,
    frames_of_scene,
    image_path,
    parse_fields,
    parse_window,
    scene_by_number,
    unique_frames,
)
from analyze_video_axi.contracts import (
    LIST_TEXT_LIMIT,
    CliError,
    Frame,
    Job,
    Payload,
    fmt_time,
    overlaps,
    truncate,
)
from analyze_video_axi.store import open_job

SUMMARY = "List unique keyframes with description and image file path"
DEFAULT_LIMIT = 20
DEFAULT_FIELDS = ("t", "kind", "description", "path")
OPTIONAL_FIELDS = ("text", "motion", "title", "status")
_EPILOG = f"""\
examples:
  {CLI} frames <job> --scene 12
  {CLI} frames <job> --from 0:41:03 --to 0:41:04 --fields text --full
  {CLI} frames <job> --fields motion,status --limit 40
"""


def configure(parser: argparse.ArgumentParser) -> None:
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = _EPILOG
    parser.add_argument("job", help="job id or a unique prefix of it (see `jobs`)")
    parser.add_argument("--scene", type=int, metavar="N", help="only the frames of scene N")
    add_window_args(parser)
    add_list_args(parser, default_limit=DEFAULT_LIMIT, optional_fields=OPTIONAL_FIELDS)
    parser.add_argument(
        "--full", action="store_true", help="do not truncate text fields (the budget still applies)"
    )


def _select(job: Job, scene_n: int | None, lo: int | None, hi: int | None) -> list[Frame]:
    frames = job.load_frames()
    if scene_n is not None:
        return frames_of_scene(scene_by_number(job, scene_n), frames)
    return [f for f in unique_frames(frames) if overlaps(f["ms"], f["end_ms"], lo, hi)]


def _row(job: Job, frame: Frame, fields: Sequence[str], full: bool) -> dict[str, Any]:
    cap = None if full else LIST_TEXT_LIMIT
    values: dict[str, Any] = {
        "t": fmt_time(frame["ms"]),
        "kind": frame["kind"],
        "description": truncate(frame["description"], cap),
        "path": image_path(job, frame),
        "text": truncate(frame["text"], cap),
        "motion": truncate(frame["motion"], cap),
        "title": truncate(frame["title"], cap),
        "status": frame["status"],
    }
    return {name: values[name] for name in fields}


def _is_truncated(frame: Frame, fields: Sequence[str]) -> bool:
    texts = {
        "description": frame["description"],
        "text": frame["text"],
        "motion": frame["motion"],
        "title": frame["title"],
    }
    return any(len(texts[name]) > LIST_TEXT_LIMIT for name in fields if name in texts)


def run(args: argparse.Namespace) -> Payload:
    limit: int = args.limit
    offset: int = args.offset
    full: bool = args.full
    scene_n: int | None = args.scene
    check_paging(limit, offset)
    extra = parse_fields(args.fields, OPTIONAL_FIELDS, "frames")
    if scene_n is not None and (args.time_from is not None or args.time_to is not None):
        raise CliError(
            "--scene cannot be combined with --from or --to",
            help=[f"Use either `{CLI} frames <job> --scene N` or `--from`/`--to`"],
            code=2,
        )
    lo, hi = parse_window(args)
    job = open_job(args.job)
    matching = _select(job, scene_n, lo, hi)
    page = matching[offset : offset + limit]
    fields = [*DEFAULT_FIELDS, *(f for f in extra if f not in DEFAULT_FIELDS)]
    rows = [_row(job, f, fields, full) for f in page]

    data: dict[str, Any] = {"job": job.id, "source": str(job.path("frames"))}
    if not rows:
        data["result"] = (
            f"0 frames at offset {offset}; {len(matching)} frames match"
            if matching
            else "0 frames match the selection"
        )
    data["frames"] = rows

    base = [
        ("scene", scene_n),
        ("from", args.time_from),
        ("to", args.time_to),
        ("fields", args.fields),
        ("limit", limit if limit != DEFAULT_LIMIT else None),
    ]
    help_lines: list[str] = []
    shown_to = offset + len(page)
    if shown_to < len(matching):
        flags = flag_text([*base, ("full", full), ("offset", shown_to)])
        remaining = len(matching) - shown_to
        help_lines.append(
            f"Run `{CLI} frames {job.id}{flags}` for the next {min(remaining, limit)} frames"
        )
    if not full and any(_is_truncated(f, fields) for f in page):
        flags = flag_text([*base, ("offset", offset or None), ("full", True)])
        help_lines.append(f"Run `{CLI} frames {job.id}{flags}` for the untruncated text")
    return Payload(
        data=data, rows_key="frames", total=len(matching), offset=offset, help=help_lines
    )
