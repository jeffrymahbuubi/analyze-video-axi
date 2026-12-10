"""`rm <job>`: delete a job folder, or only its `work/` intermediates with `--work`."""

import argparse
import re
import shutil
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

from analyze_video_axi.commands.show import fmt_bytes
from analyze_video_axi.contracts import CliError, Job, Payload
from analyze_video_axi.store import dir_size, job_lock, jobs_root, open_job

SUMMARY = "Delete a job, or only its intermediate work files with --work"

_FULL_ID = re.compile(r"[0-9a-f]{16}")


_EXAMPLES = """\
examples:
  analyze-video-axi rm <job>
  analyze-video-axi rm <job> --work
"""


def configure(parser: argparse.ArgumentParser) -> None:
    parser.epilog = _EXAMPLES
    parser.description = "Delete a job folder. Removing something that is already gone is a no-op."
    parser.add_argument("job", help="job id (the full id when the job may already be gone)")
    parser.add_argument(
        "--work",
        action="store_true",
        help="delete only the intermediate work/ folder and keep the index",
    )


def _resolve(ref: str) -> Job | None:
    """The job to remove, or `None` when a full id names nothing (already removed)."""
    ref = ref.strip().lower()
    if _FULL_ID.fullmatch(ref):
        folder = jobs_root() / ref
        # A folder without a manifest (an interrupted removal) can still be removed by full id.
        return Job(folder) if folder.is_dir() else None
    return open_job(ref)


def _force_remove(function: Callable[[str], object], path: str, _exc: BaseException) -> None:
    # Windows refuses to delete read-only files: clear the flag and retry once.
    Path(path).chmod(stat.S_IWRITE)
    function(path)


def _result(job_id: str, removed: str, freed: int, note: str = "") -> dict[str, Any]:
    data: dict[str, Any] = {
        "job": job_id,
        "removed": removed,
        "freed": fmt_bytes(freed),
        "freed_bytes": freed,
    }
    if note:
        data["note"] = note
    return data


def run(args: argparse.Namespace) -> Payload:
    ref = str(args.job).strip().lower()
    only_work: bool = args.work
    job = _resolve(ref)
    if job is None:
        data = _result(ref, "nothing", 0, "nothing to remove: this job is not in the store")
        return Payload(data=data, help=["Run `analyze-video-axi jobs` to list indexed videos"])

    # job_lock refuses a job that a running index holds (CliError with a help line to `show`).
    with job_lock(job):
        target: Path = job.dir / "work" if only_work else job.dir
        if not target.exists():
            data = _result(job.id, "nothing", 0, "nothing to remove: the job has no work files")
            return Payload(data=data, help=[f"Run `analyze-video-axi show {job.id}` for the job"])
        freed = dir_size(target)
        try:
            shutil.rmtree(target, onexc=_force_remove)
        except OSError as exc:
            raise CliError(f"cannot remove {target}: {exc.strerror or exc}") from exc

    if only_work:
        return Payload(
            data=_result(job.id, "work files", freed),
            help=[
                f"Run `analyze-video-axi show {job.id}` to check the job",
                "Lookups still work; re-running the audio or frames stage needs the video again",
            ],
        )
    return Payload(
        data=_result(job.id, "job", freed),
        help=["Run `analyze-video-axi jobs` to list the remaining videos"],
    )
