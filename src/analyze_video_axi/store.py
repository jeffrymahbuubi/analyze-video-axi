"""The job store: locations, job ids, create/open/list, the one-indexer lock and folder sizes."""

import hashlib
import os
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

from analyze_video_axi._version import __version__
from analyze_video_axi.contracts import (
    SCHEMA,
    STAGE_NAMES,
    CliError,
    IndexOptions,
    Job,
    Manifest,
    ModelPins,
    StageState,
    read_json,
)

LOCK_NAME = "job.lock"
LOCK_STALE_S = 600  # a lock not refreshed for this long is stale
MIN_PREFIX = 4
_JOBS_HELP = "Run `analyze-video-axi jobs` to list indexed videos"

_digests: dict[tuple[str, int, int], str] = {}  # (path, size, mtime_ns) -> full sha256 hex


def home_dir() -> Path:
    """`ANALYZE_VIDEO_AXI_HOME` when set, else `.analyze-video` in the current directory."""
    env = os.environ.get("ANALYZE_VIDEO_AXI_HOME")
    if env:
        return Path(env).expanduser().absolute()
    return Path.cwd() / ".analyze-video"


def jobs_root() -> Path:
    return home_dir() / "jobs"


def models_root() -> Path:
    """`ANALYZE_VIDEO_AXI_MODELS` when set, else the shared `~/.analyze-video-axi/models`."""
    env = os.environ.get("ANALYZE_VIDEO_AXI_MODELS")
    if env:
        return Path(env).expanduser().absolute()
    return Path.home() / ".analyze-video-axi" / "models"


def _sha256(video: Path) -> str:
    try:
        stat = video.stat()
        key = (str(video.absolute()), stat.st_size, stat.st_mtime_ns)
        if key in _digests:
            return _digests[key]
        digest = hashlib.sha256()
        with video.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
    except OSError as exc:
        raise CliError(f"cannot read {video}: {exc.strerror or exc}") from exc
    _digests[key] = digest.hexdigest()
    return _digests[key]


def job_id_for(video: Path) -> str:
    """First 16 hex characters of the sha256 of the file's bytes (streamed)."""
    return _sha256(video)[:16]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _pending_stage() -> StageState:
    return {
        "status": "pending",
        "items": 0,
        "total": 0,
        "failed": 0,
        "seconds": 0.0,
        "vram_mb": None,
        "error": None,
    }


def create_job(video: Path, job_id: str, options: IndexOptions) -> Job:
    """Create the job folder and its manifest; an existing job is returned as is."""
    from analyze_video_axi.models import MODELS, vlm_name, vlm_pin  # models imports this module

    job = Job(jobs_root() / job_id)
    if (job.dir / "manifest.json").exists():
        return job
    video = video.absolute()
    pins: ModelPins = {
        "asr": {"repo": MODELS["asr"].repo, "sha": MODELS["asr"].sha},
        "sound": {"repo": MODELS["sound"].repo, "sha": MODELS["sound"].sha},
        "vlm": vlm_pin(vlm_name(options)),
    }
    now = _now()
    manifest: Manifest = {
        "schema": SCHEMA,
        "id": job_id,
        "tool_version": __version__,
        "created_at": now,
        "updated_at": now,
        "status": "running",
        "source": {
            "path": str(video),
            "filename": video.name,
            "size_bytes": video.stat().st_size,
            "sha256": _sha256(video),
        },
        "media": None,
        "options": options,
        "models": pins,
        "stages": {name: _pending_stage() for name in STAGE_NAMES},
    }
    (job.dir / "frames").mkdir(parents=True, exist_ok=True)
    (job.dir / "work").mkdir(exist_ok=True)
    job.save_manifest(manifest)
    return job


def _job_dirs() -> list[Path]:
    root = jobs_root()
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if (p / "manifest.json").is_file())


def open_job(ref: str) -> Job:
    """Open a job by id or by a unique prefix of at least 4 characters."""
    ref = ref.strip().lower()
    if len(ref) < MIN_PREFIX:
        raise CliError(
            f"job reference {ref!r} is too short: use at least {MIN_PREFIX} characters",
            help=[_JOBS_HELP],
            code=2,
        )
    matches = [p for p in _job_dirs() if p.name.startswith(ref)]
    exact = [p for p in matches if p.name == ref]
    if exact:
        return Job(exact[0])
    if not matches:
        raise CliError(f"no job id starts with {ref}", help=[_JOBS_HELP])
    if len(matches) > 1:
        ids = ", ".join(p.name for p in matches)
        raise CliError(
            f"job reference {ref} is ambiguous, it matches: {ids}",
            help=[f"Use a longer prefix of one of: {ids}"],
        )
    return Job(matches[0])


def list_jobs() -> list[Job]:
    """All jobs, newest `created_at` first."""
    dated: list[tuple[str, str, Job]] = []
    for path in _job_dirs():
        try:
            created = str(read_json(path / "manifest.json").get("created_at", ""))
        except (OSError, ValueError, AttributeError):
            continue  # unreadable manifest: not listed
        dated.append((created, path.name, Job(path)))
    dated.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [job for _, _, job in dated]


def _lock_age(lock: Path) -> float | None:
    try:
        return time.time() - lock.stat().st_mtime
    except OSError:
        return None


def is_locked(job: Job) -> bool:
    """True while a fresh lock exists (a stale lock does not count)."""
    age = _lock_age(job.dir / LOCK_NAME)
    return age is not None and age <= LOCK_STALE_S


@contextmanager
def job_lock(job: Job) -> Generator[Callable[[], None]]:
    """Hold the job's lock. Yields `beat()`, which refreshes it; call it at least every 10 minutes.

    Fails with `CliError` when a fresh lock is held; a lock not refreshed for 600 s is taken over.
    """
    lock = job.dir / LOCK_NAME
    lock.parent.mkdir(parents=True, exist_ok=True)
    _acquire(job, lock)

    def beat() -> None:
        with suppress(OSError):
            os.utime(lock)

    try:
        yield beat
    finally:
        with suppress(OSError):
            lock.unlink()


def _acquire(job: Job, lock: Path) -> None:
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            age = _lock_age(lock)
            if age is not None and age <= LOCK_STALE_S:
                break
            with suppress(OSError):  # stale (or just released): clear it and try once more
                lock.unlink()
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"pid {os.getpid()} {_now()}\n")
        return
    raise CliError(
        f"job {job.id} is being indexed by another run",
        help=[f"Run `analyze-video-axi show {job.id}` to see its progress"],
    )


def dir_size(path: Path) -> int:
    """Total bytes of the files under `path` (0 when it does not exist)."""
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            with suppress(OSError):
                total += (Path(root) / name).stat().st_size
    return total
