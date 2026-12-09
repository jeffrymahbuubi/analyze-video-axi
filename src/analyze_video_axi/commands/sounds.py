"""`sounds <job>`: non-speech sound events, filterable by label and time window."""

import argparse
from typing import Any

from analyze_video_axi.commands.transcript import (
    BIN,
    add_list_flags,
    lenient_scenes,
    paging_help,
    parse_fields,
    quote,
    read_paging,
    read_range,
    scene_at,
    window_text,
)
from analyze_video_axi.contracts import Payload, fmt_time, overlaps
from analyze_video_axi.store import open_job

SUMMARY = "Non-speech sound events (applause, music, ...)"
FIELDS = ("scene",)
DEFAULT_LIMIT = 50

_EXAMPLES = """\
examples:
  analyze-video-axi sounds <job>
  analyze-video-axi sounds <job> --label applause
  analyze-video-axi sounds <job> --from 0:41:00 --to 0:46:00
"""


def configure(parser: argparse.ArgumentParser) -> None:
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = _EXAMPLES
    parser.add_argument("job", help="job id or a unique prefix of at least 4 characters")
    parser.add_argument("--label", help="only events whose label contains this text (any case)")
    parser.add_argument(
        "--from", dest="from_", metavar="TIME", help="window start (1:02:03, 62:03, 3723)"
    )
    parser.add_argument("--to", metavar="TIME", help="window end")
    add_list_flags(parser, DEFAULT_LIMIT, FIELDS)


def run(args: argparse.Namespace) -> Payload:
    lo, hi = read_range(args)
    limit, offset = read_paging(args)
    fields = parse_fields(args.fields, FIELDS)

    job = open_job(args.job)
    sounds = job.load_sounds()
    events = sorted(sounds["events"], key=lambda e: e["start_ms"])
    label = str(args.label).casefold() if args.label else None
    chosen = [
        e
        for e in events
        if overlaps(e["start_ms"], e["end_ms"], lo, hi)
        and (label is None or label in e["label"].casefold())
    ]

    data: dict[str, Any] = {"job": job.id, "source": str(job.path("sounds").absolute())}
    if args.label:
        data["label"] = args.label
    if lo is not None or hi is not None:
        data["window"] = window_text(lo, hi)

    if not chosen:
        if not events:
            data["note"] = "0 non-speech sound events were detected in this video"
        else:
            data["note"] = f"0 sound events match the filters ({len(events)} events in the job)"
        return Payload(
            data=data, total=0, help=[f"Run `{BIN} sounds {job.id}` to list every event"]
        )

    scenes = lenient_scenes(job) if "scene" in fields else []
    rows: list[dict[str, Any]] = []
    for event in chosen[offset : offset + limit]:
        row: dict[str, Any] = {
            "start": fmt_time(event["start_ms"]),
            "end": fmt_time(event["end_ms"]),
            "label": event["label"],
            "score": round(event["score"], 2),
        }
        if "scene" in fields:
            row["scene"] = scene_at(scenes, event["start_ms"]) or ""
        rows.append(row)
    data["events"] = rows

    base = f"{BIN} sounds {job.id}"
    if args.label:
        base += f" --label {quote(args.label)}"
    if args.from_ is not None:
        base += f" --from {quote(args.from_)}"
    if args.to is not None:
        base += f" --to {quote(args.to)}"
    if args.fields:
        base += f" --fields {args.fields}"
    help_lines = paging_help(base, offset, len(rows), len(chosen), "events")
    return Payload(data=data, rows_key="events", total=len(chosen), offset=offset, help=help_lines)
