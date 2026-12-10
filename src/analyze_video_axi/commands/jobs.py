"""`jobs`: list every indexed video in the store, newest first."""

import argparse
from typing import Any

from analyze_video_axi.contracts import CliError, Job, Manifest, Payload, fmt_time
from analyze_video_axi.store import is_locked, list_jobs

SUMMARY = "List the indexed videos, newest first"
DEFAULT_LIMIT = 50
DEFAULT_FIELDS = ("id", "file", "duration", "status")
EXTRA_FIELDS = ("created", "source")
ALL_FIELDS = DEFAULT_FIELDS + EXTRA_FIELDS


_EXAMPLES = """\
examples:
  analyze-video-axi jobs
  analyze-video-axi jobs --limit 10 --fields id,file,status,created
"""


def configure(parser: argparse.ArgumentParser) -> None:
    parser.epilog = _EXAMPLES
    parser.description = "List the indexed videos in the store, newest first."
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="rows to show")
    parser.add_argument("--offset", type=int, default=0, help="rows to skip")
    parser.add_argument(
        "--fields",
        default=",".join(DEFAULT_FIELDS),
        help=f"columns from {','.join(ALL_FIELDS)}",
    )


def job_status(job: Job, manifest: Manifest) -> str:
    """The manifest status, except that a job with a fresh lock is `running`."""
    return "running" if is_locked(job) else manifest["status"]


def duration_text(manifest: Manifest) -> str:
    media = manifest["media"]
    return fmt_time(media["duration_ms"]) if media else "unknown"


def job_row(job: Job) -> dict[str, Any] | None:
    """One table row for `job`, or `None` when its manifest cannot be read."""
    try:
        manifest = job.manifest()
    except (CliError, OSError, ValueError):
        return None
    return {
        "id": job.id,
        "file": manifest["source"]["filename"],
        "duration": duration_text(manifest),
        "status": job_status(job, manifest),
        "created": manifest["created_at"],
        "source": manifest["source"]["path"],
    }


def all_rows() -> list[dict[str, Any]]:
    """Every readable job as a row, newest first."""
    return [row for job in list_jobs() if (row := job_row(job)) is not None]


def parse_fields(text: str) -> list[str]:
    fields = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in fields if name not in ALL_FIELDS]
    if unknown or not fields:
        raise CliError(
            f"unknown field {', '.join(unknown) or repr(text)} for jobs",
            help=[f"Valid fields: {', '.join(ALL_FIELDS)}"],
            code=2,
        )
    return fields


def run(args: argparse.Namespace) -> Payload:
    limit: int = args.limit
    offset: int = args.offset
    if limit < 1 or offset < 0:
        raise CliError("--limit must be at least 1 and --offset at least 0", code=2)
    fields = parse_fields(str(args.fields))
    rows = all_rows()
    page = [{name: row[name] for name in fields} for row in rows[offset : offset + limit]]
    data: dict[str, Any] = {}
    if not rows:
        data["message"] = "0 videos indexed"
    data["jobs"] = page
    help_lines = ["Run `analyze-video-axi index <video>` to index a video"]
    if page and "id" in fields:
        first = page[0]["id"]
        help_lines = [
            f"Run `analyze-video-axi show {first}` for one job's stages and totals",
            f"Run `analyze-video-axi scenes {first}` to browse its scenes",
            *help_lines,
        ]
    return Payload(data=data, rows_key="jobs", total=len(rows), offset=offset, help=help_lines)
