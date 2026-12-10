"""`show <job>`: a job's status, stages, skipped dead air, disk size and totals."""

import argparse
from collections.abc import Callable
from typing import Any

from analyze_video_axi.commands.jobs import duration_text, job_status
from analyze_video_axi.contracts import STAGE_NAMES, CliError, Payload, fmt_time
from analyze_video_axi.models import vlm_name
from analyze_video_axi.store import dir_size, open_job

SUMMARY = "Show a job's stages, skipped dead air, disk size and totals"

_UNITS = ("B", "KB", "MB", "GB", "TB")
_READ_ERRORS = (CliError, OSError, ValueError, KeyError)


def fmt_bytes(size: int) -> str:
    """12345678 -> '11.8 MB' (binary multiples; whole bytes below 1 KB)."""
    value = float(size)
    unit = _UNITS[0]
    for unit in _UNITS:
        if value < 1024 or unit == _UNITS[-1]:
            break
        value /= 1024
    return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"


_EXAMPLES = """\
examples:
  analyze-video-axi show <job>
"""


def configure(parser: argparse.ArgumentParser) -> None:
    parser.epilog = _EXAMPLES
    parser.description = "Show one job: stages with status and progress, skipped dead air, disk."
    parser.add_argument("job", help="job id or a unique prefix of at least 4 characters")


def _count(exists: bool, count: Callable[[], int]) -> int:
    """Run `count` when the artifact exists; an unreadable artifact counts as 0."""
    if not exists:
        return 0
    try:
        return count()
    except _READ_ERRORS:
        return 0


def run(args: argparse.Namespace) -> Payload:
    job = open_job(str(args.job))
    manifest = job.manifest()

    stages: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for name in STAGE_NAMES:
        state = manifest["stages"].get(name)
        if state is None:
            continue
        stages.append(
            {
                "name": name,
                "status": state["status"],
                "items": state["items"],
                "total": state["total"],
                "seconds": round(state["seconds"], 1),
            }
        )
        if state["error"]:
            errors.append({"stage": name, "error": state["error"]})

    def dead_ranges() -> list[dict[str, Any]]:
        return [
            {"start": fmt_time(r["start_ms"]), "end": fmt_time(r["end_ms"]), "reason": r["reason"]}
            for r in job.load_deadair()["dead"]
        ]

    dead_air: list[dict[str, Any]] = []
    if job.path("deadair").exists():
        try:
            dead_air = dead_ranges()
        except _READ_ERRORS:
            dead_air = []

    described = failed = 0
    if job.path("frames").exists():
        try:
            frames = job.load_frames()["frames"]
            described = sum(1 for f in frames if f["status"] == "ok")
            failed = sum(1 for f in frames if f["status"] == "failed")
        except _READ_ERRORS:
            described = failed = 0

    status = job_status(job, manifest)
    data: dict[str, Any] = {
        "job": {
            "id": job.id,
            "file": manifest["source"]["filename"],
            "source": manifest["source"]["path"],
            "duration": duration_text(manifest),
            "status": status,
            "model": vlm_name(manifest["options"]),
            "created": manifest["created_at"],
            "scenes": _count(job.path("scenes").exists(), lambda: len(job.load_scenes()["scenes"])),
            "frames": described,
            "failed_frames": failed,
            "transcript": _count(
                job.path("transcript").exists(), lambda: len(job.load_transcript()["segments"])
            ),
            "sounds": _count(job.path("sounds").exists(), lambda: len(job.load_sounds()["events"])),
        },
        "stages": stages,
    }
    if errors:
        data["errors"] = errors
    data["dead_air"] = dead_air
    data["disk"] = fmt_bytes(dir_size(job.dir))
    return Payload(data=data, help=_help(job.id, status))


def _help(job_id: str, status: str) -> list[str]:
    if status == "running":
        return [f"Run `analyze-video-axi show {job_id}` again to follow the progress"]
    return [
        f"Run `analyze-video-axi scenes {job_id}` to browse the scenes",
        f"Run `analyze-video-axi transcript {job_id}` to read the transcript",
    ]
