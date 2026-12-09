"""`scenes <job>`: the table of contents of an indexed video.

Also holds the small helpers `scene` and `frames` share (field lists, time windows, paging, the
unique frames of a scene); they live here so the three lookups stay in the files this unit owns.
"""

import argparse
from collections.abc import Sequence
from typing import Any

from analyze_video_axi.contracts import (
    KINDS,
    LIST_TEXT_LIMIT,
    CliError,
    Frame,
    Frames,
    Job,
    Payload,
    Scene,
    Scenes,
    fmt_time,
    overlaps,
    parse_time,
    truncate,
)
from analyze_video_axi.store import open_job

SUMMARY = "List the scenes of an indexed video (the table of contents)"
CLI = "analyze-video-axi"
DEFAULT_LIMIT = 50
DEFAULT_FIELDS = ("n", "start", "dur", "kind", "title")
OPTIONAL_FIELDS = ("summary", "end", "frames")
_EPILOG = f"""\
examples:
  {CLI} scenes <job>
  {CLI} scenes <job> --kind code --fields summary
  {CLI} scenes <job> --from 0:30:00 --to 1:00:00 --limit 10
"""


# --- helpers shared with `scene` and `frames` ----------------------------------------------------


def fmt_dur(ms: int) -> str:
    """Duration as `M:SS`, or `H:MM:SS` from one hour up (4:10, 1:02:03)."""
    seconds = max(ms, 0) // 1000
    if seconds >= 3600:
        return fmt_time(ms)
    return f"{seconds // 60}:{seconds % 60:02d}"


def add_window_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--from",
        dest="time_from",
        metavar="TIME",
        help="only what overlaps this position or later (H:MM:SS, MM:SS, seconds, 90s)",
    )
    parser.add_argument(
        "--to",
        dest="time_to",
        metavar="TIME",
        help="only what overlaps before this position (same formats as --from)",
    )


def add_list_args(
    parser: argparse.ArgumentParser, *, default_limit: int, optional_fields: Sequence[str]
) -> None:
    parser.add_argument(
        "--limit", type=int, default=default_limit, help=f"rows per page (default {default_limit})"
    )
    parser.add_argument("--offset", type=int, default=0, help="rows to skip (default 0)")
    parser.add_argument(
        "--fields",
        metavar="A,B",
        help=f"extra columns, comma separated: {', '.join(optional_fields)}",
    )


def check_paging(limit: int, offset: int) -> None:
    if limit < 1:
        raise CliError(
            "--limit must be at least 1", help=[f"Try `--limit {DEFAULT_LIMIT}`"], code=2
        )
    if offset < 0:
        raise CliError("--offset must not be negative", help=["Try `--offset 0`"], code=2)


def parse_fields(raw: str | None, optional: Sequence[str], command: str) -> list[str]:
    """Names from `--fields a,b`, in the order given, each one an optional field of `command`."""
    names: list[str] = []
    for part in (raw or "").split(","):
        name = part.strip()
        if name and name not in names:
            names.append(name)
    unknown = [name for name in names if name not in optional]
    if unknown:
        raise CliError(
            f"unknown field {', '.join(unknown)} for {command}",
            help=[f"Valid --fields for {command}: {', '.join(optional)}"],
            code=2,
        )
    return names


def parse_window(args: argparse.Namespace) -> tuple[int | None, int | None]:
    """The `--from`/`--to` window in ms (`None` = open side); usage error when it is empty."""
    raw_from: str | None = args.time_from
    raw_to: str | None = args.time_to
    lo = None if raw_from is None else parse_time(raw_from)
    hi = None if raw_to is None else parse_time(raw_to)
    if lo is not None and hi is not None and lo >= hi:
        raise CliError(
            f"--from {raw_from} is not before --to {raw_to}",
            help=["Give --from an earlier position than --to"],
            code=2,
        )
    return lo, hi


def flag_text(pairs: Sequence[tuple[str, Any]]) -> str:
    """` --name value` for each pair whose value is set (`True` makes a bare switch)."""
    parts: list[str] = []
    for name, value in pairs:
        if value is None or value is False or value == "":
            continue
        parts.append(f"--{name}" if value is True else f"--{name} {value}")
    return "".join(f" {part}" for part in parts)


def scene_by_number(job: Job, n: int) -> Scene:
    scenes = job.load_scenes()["scenes"]
    for scene in scenes:
        if scene["n"] == n:
            return scene
    if scenes:
        message = f"scene {n} does not exist; valid scenes are 1 to {len(scenes)}"
    else:
        message = f"scene {n} does not exist; this job has 0 scenes"
    raise CliError(message, help=[f"Run `{CLI} scenes {job.id}` to list the scenes"])


def unique_frames(frames: Frames) -> list[Frame]:
    return [f for f in frames["frames"] if f["duplicate_of"] is None]


def frames_of_scene(scene: Scene, frames: Frames) -> list[Frame]:
    members = set(scene["frames"])
    return [f for f in unique_frames(frames) if f["ms"] in members]


def image_path(job: Job, frame: Frame) -> str:
    return str((job.dir / frame["file"]).absolute())


# --- the command ---------------------------------------------------------------------------------


def configure(parser: argparse.ArgumentParser) -> None:
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = _EPILOG
    parser.add_argument("job", help="job id or a unique prefix of it (see `jobs`)")
    add_window_args(parser)
    parser.add_argument("--kind", help=f"only scenes of this kind: {', '.join(KINDS)}")
    add_list_args(parser, default_limit=DEFAULT_LIMIT, optional_fields=OPTIONAL_FIELDS)
    parser.add_argument(
        "--full", action="store_true", help="do not truncate summaries (the budget still applies)"
    )


def _row(
    scene: Scene, fields: Sequence[str], frame_counts: dict[int, int], full: bool
) -> dict[str, Any]:
    values: dict[str, Any] = {
        "n": scene["n"],
        "start": fmt_time(scene["start_ms"]),
        "dur": fmt_dur(scene["end_ms"] - scene["start_ms"]),
        "kind": scene["kind"],
        "title": truncate(scene["title"], None if full else LIST_TEXT_LIMIT),
        "end": fmt_time(scene["end_ms"]),
        "summary": truncate(scene["summary"], None if full else LIST_TEXT_LIMIT),
        "frames": frame_counts.get(scene["n"], 0),
    }
    return {name: values[name] for name in fields}


def _filter(
    scenes: Sequence[Scene], lo: int | None, hi: int | None, kind: str | None
) -> list[Scene]:
    return [
        s
        for s in scenes
        if overlaps(s["start_ms"], s["end_ms"], lo, hi) and (kind is None or s["kind"] == kind)
    ]


def _empty_message(total: int, offset: int, filtered: bool) -> str:
    if total > 0:
        return f"0 scenes at offset {offset}; {total} scenes match"
    return "0 scenes match the filters" if filtered else "this job has 0 scenes"


def run(args: argparse.Namespace) -> Payload:
    limit: int = args.limit
    offset: int = args.offset
    full: bool = args.full
    kind: str | None = args.kind
    check_paging(limit, offset)
    extra = parse_fields(args.fields, OPTIONAL_FIELDS, "scenes")
    lo, hi = parse_window(args)
    if kind is not None and kind not in KINDS:
        raise CliError(
            f"unknown kind {kind} for scenes",
            help=[f"Valid kinds: {', '.join(KINDS)}"],
            code=2,
        )
    job = open_job(args.job)
    scenes: Scenes = job.load_scenes()
    matching = _filter(scenes["scenes"], lo, hi, kind)
    page = matching[offset : offset + limit]
    fields = [*DEFAULT_FIELDS, *(f for f in extra if f not in DEFAULT_FIELDS)]

    frame_counts: dict[int, int] = {}
    if "frames" in fields:
        loaded = job.load_frames()
        frame_counts = {s["n"]: len(frames_of_scene(s, loaded)) for s in page}
    rows = [_row(s, fields, frame_counts, full) for s in page]

    data: dict[str, Any] = {"job": job.id, "source": str(job.path("scenes"))}
    if not rows:
        data["result"] = _empty_message(
            len(matching), offset, lo is not None or hi is not None or kind is not None
        )
    data["scenes"] = rows

    help_lines: list[str] = []
    shown_to = offset + len(page)
    if shown_to < len(matching):
        flags = flag_text(
            [
                ("from", args.time_from),
                ("to", args.time_to),
                ("kind", kind),
                ("fields", args.fields),
                ("limit", limit if limit != DEFAULT_LIMIT else None),
                ("full", full),
                ("offset", shown_to),
            ]
        )
        remaining = len(matching) - shown_to
        help_lines.append(
            f"Run `{CLI} scenes {job.id}{flags}` for the next {min(remaining, limit)} scenes"
        )
    if rows:
        help_lines.append(f"Run `{CLI} scene {job.id} <n>` for one scene's frames and transcript")
    return Payload(
        data=data, rows_key="scenes", total=len(matching), offset=offset, help=help_lines
    )
