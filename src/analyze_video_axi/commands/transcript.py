"""`transcript <job>`: transcript segments of a scene or time window.

Also holds the small helpers `sounds` and `search` share (paging flags, `--fields`, scene numbers).
"""

import argparse
import re
from collections.abc import Sequence
from typing import Any

from analyze_video_axi.contracts import (
    LIST_TEXT_LIMIT,
    CliError,
    Job,
    Payload,
    Scene,
    fmt_time,
    overlaps,
    parse_time,
    truncate,
)
from analyze_video_axi.store import open_job

SUMMARY = "Transcript segments of a scene or time window"
FIELDS = ("end", "scene")
DEFAULT_LIMIT = 50
BIN = "analyze-video-axi"

_EXAMPLES = """\
examples:
  analyze-video-axi transcript <job> --from 0:41:00 --to 0:46:00
  analyze-video-axi transcript <job> --scene 12 --full
  analyze-video-axi transcript <job> --fields end,scene --limit 20 --offset 20
"""


# --- helpers shared with sounds.py and search.py -------------------------------------------------


def add_list_flags(
    parser: argparse.ArgumentParser, default_limit: int, fields: Sequence[str]
) -> None:
    """Add `--limit`, `--offset` and `--fields` to a list command."""
    parser.add_argument("--limit", type=int, default=default_limit, help="rows per page")
    parser.add_argument("--offset", type=int, default=0, help="rows to skip")
    if fields:
        parser.add_argument(
            "--fields", metavar="A,B", help=f"extra fields to show: {', '.join(fields)}"
        )


def read_paging(args: argparse.Namespace) -> tuple[int, int]:
    limit, offset = int(args.limit), int(args.offset)
    if limit < 1 or offset < 0:
        raise CliError("--limit must be at least 1 and --offset at least 0", code=2)
    return limit, offset


def parse_fields(raw: str | None, allowed: Sequence[str]) -> list[str]:
    """Split `--fields a,b`; an unknown name is a usage error that lists the valid ones."""
    if not raw:
        return []
    names = [name.strip().lower() for name in raw.split(",") if name.strip()]
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise CliError(
            f"unknown field {', '.join(unknown)}",
            help=[f"Valid --fields: {', '.join(allowed)}"],
            code=2,
        )
    return names


def read_range(args: argparse.Namespace) -> tuple[int | None, int | None]:
    """The `--from`/`--to` window in ms; `None` leaves a side open."""
    lo = parse_time(args.from_) if args.from_ is not None else None
    hi = parse_time(args.to) if args.to is not None else None
    if lo is not None and hi is not None and lo >= hi:
        raise CliError("--from must be earlier than --to", code=2)
    return lo, hi


def window_text(lo: int | None, hi: int | None) -> str:
    return (
        f"{fmt_time(lo) if lo is not None else 'start'}-{fmt_time(hi) if hi is not None else 'end'}"
    )


def quote(value: str) -> str:
    return value if re.fullmatch(r"[\w.:,-]+", value) else f'"{value}"'


def lenient_scenes(job: Job) -> list[Scene]:
    """The scenes when `scenes.json` exists, else an empty list (lookups work on a partial job)."""
    try:
        return job.load_scenes()["scenes"]
    except CliError:
        return []


def scene_at(scenes: Sequence[Scene], ms: int) -> int | None:
    for scene in scenes:
        if scene["start_ms"] <= ms < scene["end_ms"]:
            return scene["n"]
    return None


def paging_help(base: str, offset: int, shown: int, total: int, noun: str) -> list[str]:
    """A help line for the next page when rows remain after this one."""
    nxt = offset + shown
    if shown == 0 or nxt >= total:
        return []
    return [f"Run `{base} --offset {nxt}` for the next {total - nxt} {noun}"]


# --- command -------------------------------------------------------------------------------------


def configure(parser: argparse.ArgumentParser) -> None:
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = _EXAMPLES
    parser.add_argument("job", help="job id or a unique prefix of at least 4 characters")
    parser.add_argument("--scene", type=int, metavar="N", help="segments of scene N")
    parser.add_argument(
        "--from", dest="from_", metavar="TIME", help="window start (1:02:03, 62:03, 3723)"
    )
    parser.add_argument("--to", metavar="TIME", help="window end")
    add_list_flags(parser, DEFAULT_LIMIT, FIELDS)
    parser.add_argument("--full", action="store_true", help="do not truncate segment text")


def run(args: argparse.Namespace) -> Payload:
    lo, hi = read_range(args)
    if args.scene is not None and (lo is not None or hi is not None):
        raise CliError("use either --scene or --from/--to, not both", code=2)
    limit, offset = read_paging(args)
    fields = parse_fields(args.fields, FIELDS)

    job = open_job(args.job)
    scenes = lenient_scenes(job)
    scene_n: int | None = None
    if args.scene is not None:
        scene = _find_scene(job, args.scene)
        scene_n = scene["n"]
        lo, hi = scene["start_ms"], scene["end_ms"]

    segments = sorted(job.load_transcript()["segments"], key=lambda s: s["start_ms"])
    chosen = [s for s in segments if overlaps(s["start_ms"], s["end_ms"], lo, hi)]
    filtered = lo is not None or hi is not None

    base = f"{BIN} transcript {job.id}"
    if scene_n is not None:
        base += f" --scene {scene_n}"
    else:
        base += (f" --from {quote(args.from_)}" if args.from_ is not None else "") + (
            f" --to {quote(args.to)}" if args.to is not None else ""
        )

    data: dict[str, Any] = {"job": job.id, "source": str(job.path("transcript").absolute())}
    if scene_n is not None:
        data["scene"] = scene_n
    if filtered:
        data["window"] = window_text(lo, hi)

    if not chosen:
        data["note"] = _empty_note(job, len(segments), lo, hi, scene_n)
        return Payload(
            data=data, total=0, help=[f"Run `{BIN} show {job.id}` for the dead-air ranges"]
        )

    page = chosen[offset : offset + limit]
    limit_text = None if args.full else LIST_TEXT_LIMIT
    truncated = False
    rows: list[dict[str, Any]] = []
    for seg in page:
        row: dict[str, Any] = {"start": fmt_time(seg["start_ms"])}
        if "end" in fields:
            row["end"] = fmt_time(seg["end_ms"])
        if "scene" in fields:
            row["scene"] = scene_at(scenes, seg["start_ms"]) or ""
        shown = truncate(seg["text"], limit_text)
        truncated = truncated or shown != seg["text"]
        row["text"] = shown
        rows.append(row)
    data["segments"] = rows

    suffix = f" --fields {args.fields}" if args.fields else ""
    help_lines = paging_help(base + suffix, offset, len(page), len(chosen), "segments")
    if truncated:
        help_lines.append(f"Run `{base} --full` for the whole text of each segment")
    return Payload(
        data=data, rows_key="segments", total=len(chosen), offset=offset, help=help_lines
    )


def _find_scene(job: Job, n: int) -> Scene:
    scenes = job.load_scenes()["scenes"]
    for scene in scenes:
        if scene["n"] == n:
            return scene
    valid = f"1 to {len(scenes)}" if scenes else "none (the job has no scenes)"
    raise CliError(
        f"scene {n} does not exist: valid scenes are {valid}",
        help=[f"Run `{BIN} scenes {job.id}` to list the scenes"],
    )


def _empty_note(job: Job, total: int, lo: int | None, hi: int | None, scene_n: int | None) -> str:
    if total == 0:
        return "0 segments: the transcript holds no speech"
    where = (
        f"scene {scene_n} ({window_text(lo, hi)})"
        if scene_n
        else f"the window {window_text(lo, hi)}"
    )
    note = f"0 segments in {where}"
    dead = _dead_air(job, lo, hi)
    return f"{note}; {dead}" if dead else note


def _dead_air(job: Job, lo: int | None, hi: int | None) -> str:
    """Say so when the window touches dead air that indexing skipped."""
    try:
        ranges = job.load_deadair()["dead"]
    except CliError:
        return ""
    hits = [r for r in ranges if overlaps(r["start_ms"], r["end_ms"], lo, hi)]
    if not hits:
        return ""
    spans = ", ".join(f"{fmt_time(r['start_ms'])}-{fmt_time(r['end_ms'])}" for r in hits)
    inside = hi is not None and any(r["start_ms"] <= (lo or 0) and hi <= r["end_ms"] for r in hits)
    return f"the window {'lies inside' if inside else 'overlaps'} skipped dead air ({spans})"
