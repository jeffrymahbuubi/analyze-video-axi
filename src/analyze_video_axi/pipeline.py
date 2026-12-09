"""The index pipeline: validates the input, takes the job lock and runs the stages in order.

The runner owns `manifest.json`; a stage reads earlier artifacts, writes its own and returns a
`StageResult`. Stage modules are resolved lazily from `stages.STAGES`, so this module imports
neither torch nor any stage.
"""

import importlib
import shutil
import sys
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from analyze_video_axi import stages
from analyze_video_axi.backends.torch.runtime import pick_device, release, vram_peak_mb
from analyze_video_axi.contracts import (
    CliError,
    IndexOptions,
    Job,
    Manifest,
    Payload,
    StageContext,
    StageResult,
    StageState,
    fmt_time,
)
from analyze_video_axi.models import (
    VLM_DEFAULT,
    require_model,
    require_vlm,
    vlm_choice,
    vlm_name,
    vlm_pin,
)
from analyze_video_axi.store import create_job, job_id_for, job_lock, open_job

HEARTBEAT_S = 60.0  # how often the lock is refreshed while a stage runs
PROGRESS_EVERY_S = 5.0  # progress lines and manifest item updates are at most this frequent
_REASON_LIMIT = 200
_FIRST_STAGE = "probe"
_SETTLED = ("done", "skipped")
# Options that a rerun does not override (the stored value wins); `device` is machine-bound.
_STORED_OPTIONS = ("skip_dead_air", "max_frames", "scene_threshold")

_clock: Callable[[], float] = time.monotonic  # patched by tests


def run_index(
    video: Path, options: IndexOptions, *, force: bool = False, from_stage: str | None = None
) -> Payload:
    """Index `video` (or return the cached job) and describe the result as a `Payload`."""
    started = _clock()
    if from_stage is not None and from_stage not in stages.STAGES:
        raise CliError(
            f"unknown stage {from_stage!r}: use one of {', '.join(stages.STAGES)}",
            help=["Run `analyze-video-axi index --help` for the valid flags"],
            code=2,
        )
    if not video.is_file():
        raise CliError(
            f"video file not found: {video}",
            help=["Run `analyze-video-axi index <path to a video file>` with an existing file"],
        )
    requested = options.get("model")
    if requested is not None:
        vlm_choice(requested)  # a usage error (code 2) for an unknown name, before anything else
    job_id = job_id_for(video)
    existing = _existing_job(job_id)
    stored = vlm_name(existing.manifest()["options"]) if existing is not None else None
    switching = requested is not None and stored is not None and requested != stored
    if existing is not None and not force and from_stage is None and not switching:
        manifest = existing.manifest()
        if manifest["status"] == "indexed":
            note = _options_note(manifest["options"], options)
            return _payload(existing, manifest, cached=True, took=_clock() - started, notes=[note])

    model = requested or stored or VLM_DEFAULT
    require_model("asr")
    require_model("sound")
    device = pick_device(options["device"])
    require_vlm(model, device)

    created = existing is None
    effective: IndexOptions = {**options, "device": device, "model": model}
    job = create_job(video, job_id, effective)
    failure: _Failure | None
    with job_lock(job) as beat, _heartbeat(beat):
        manifest = job.manifest()
        notes: list[str] = []
        if not created:
            if force:
                manifest["options"] = effective
                manifest["models"]["vlm"] = vlm_pin(model)
            else:
                note = _options_note(manifest["options"], options)
                notes.append(note)
                manifest["options"] = {**manifest["options"], "device": device}
        if switching:
            notes.append(
                f"description model changed {stored} -> {model}: describe and scenes run again"
            )
            manifest["options"] = {**manifest["options"], "model": model}
            manifest["models"]["vlm"] = vlm_pin(model)
        if device == "cpu":
            notes.append("running on the CPU: indexing is slow")
        names = list(stages.STAGES)
        start = _first_stage_to_run(manifest, names, force=force, from_stage=from_stage)
        if switching:
            start = min(start, names.index("describe"))
        for name in names[start:]:
            manifest["stages"][name] = _pending_state()
        if (from_stage is not None or switching) and not force:
            _clear_descriptions(job, names, start)
        manifest["status"] = "running"
        job.save_manifest(manifest)
        failure = _run_stages(job, video, manifest, names[start:], notes)

    if failure is not None:
        if created and failure.stage == _FIRST_STAGE:
            shutil.rmtree(job.dir, ignore_errors=True)
            failure.error.help.append(
                "Check that the file is a video, then run `analyze-video-axi index <video>` again"
            )
        else:
            failure.error.help.append(
                f"Run `analyze-video-axi index {_quote(video)}` to resume from {failure.stage}"
            )
            failure.error.help.append(f"Run `analyze-video-axi show {job.id}` to see every stage")
        raise failure.error
    return _payload(job, manifest, cached=False, took=_clock() - started, notes=notes)


class _Failure:
    """A failed stage: the stage name and the `CliError` to raise."""

    def __init__(self, stage: str, message: str, help: list[str]) -> None:
        self.stage = stage
        self.error = CliError(f"stage {stage} failed: {message}", help=help)


def _existing_job(job_id: str) -> Job | None:
    try:
        job = open_job(job_id)
    except CliError:
        return None
    return job if job.id == job_id else None


def _first_stage_to_run(
    manifest: Manifest, names: list[str], *, force: bool, from_stage: str | None
) -> int:
    if force:
        return 0
    start = len(names)
    for index, name in enumerate(names):
        state = manifest["stages"].get(name)
        if state is None or state["status"] not in _SETTLED:
            start = index
            break
    if from_stage is not None:
        start = min(start, names.index(from_stage))
    return start


def _clear_descriptions(job: Job, names: list[str], start: int) -> None:
    """A rerun at or before describe (but after frames) re-describes every frame.

    That is an explicit `--from-stage` or a switch of the description model.

    The describe stage skips frames already `ok` so that a killed run resumes from its checkpoint;
    a deliberate rerun has to reset them first. A rerun that includes the frames stage rewrites
    frames.json anyway, so nothing is cleared then.
    """
    describe, frames = names.index("describe"), names.index("frames")
    if not frames < start <= describe or not job.path("frames").exists():
        return
    data = job.load_frames()
    for frame in data["frames"]:
        if frame["duplicate_of"] is None:
            frame.update(
                status="pending", kind="", title="", description="", text="", motion="", raw=""
            )
            frame["seconds"] = 0.0
    job.save("frames", data)


def _pending_state() -> StageState:
    return {
        "status": "pending",
        "items": 0,
        "total": 0,
        "failed": 0,
        "seconds": 0.0,
        "vram_mb": None,
        "error": None,
    }


def _run_stages(
    job: Job, video: Path, manifest: Manifest, names: list[str], notes: list[str]
) -> _Failure | None:
    """Run `names` in order; a failing stage ends the run and is returned, never raised."""
    for name in names:
        state = manifest["stages"][name]
        state["status"] = "running"
        job.save_manifest(manifest)
        context = StageContext(
            job=job,
            video=video,
            options=manifest["options"],
            progress=_progress_reporter(job, manifest, name),
        )
        _reset_vram_peak()
        began = _clock()
        try:
            result = _call_stage(name, context)
        except KeyboardInterrupt:
            _record_failure(job, manifest, name, "interrupted", began)
            raise
        except Exception as exc:
            reason = _one_line(exc)
            _record_failure(job, manifest, name, reason, began)
            return _Failure(name, reason, list(exc.help) if isinstance(exc, CliError) else [])
        finally:
            release()
        state["status"] = "skipped" if result.skipped else "done"
        state["items"] = result.items
        state["failed"] = result.failed
        state["seconds"] = round(_clock() - began, 2)
        state["vram_mb"] = vram_peak_mb() or None
        if result.media is not None:
            manifest["media"] = result.media
        if result.note:
            notes.append(f"{name}: {result.note}")
        job.save_manifest(manifest)
    manifest["status"] = "indexed"
    job.save_manifest(manifest)
    return None


def _call_stage(name: str, context: StageContext) -> StageResult:
    module = importlib.import_module(stages.STAGES[name])
    result = module.run(context)
    if not isinstance(result, StageResult):
        raise TypeError(f"stage {name} did not return a StageResult")
    return result


def _record_failure(job: Job, manifest: Manifest, name: str, reason: str, began: float) -> None:
    state = manifest["stages"][name]
    state["status"] = "failed"
    state["error"] = reason
    state["seconds"] = round(_clock() - began, 2)
    manifest["status"] = "failed"
    job.save_manifest(manifest)


def _one_line(exc: Exception) -> str:
    text = exc.message if isinstance(exc, CliError) else str(exc)
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if not isinstance(exc, CliError):
        line = f"{type(exc).__name__}: {line}" if line else type(exc).__name__
    return line[:_REASON_LIMIT]


def _progress_reporter(job: Job, manifest: Manifest, name: str) -> Callable[[int, int], None]:
    last = -PROGRESS_EVERY_S

    def progress(done: int, total: int) -> None:
        nonlocal last
        now = _clock()
        if now - last < PROGRESS_EVERY_S and done < total:
            return
        last = now
        state = manifest["stages"][name]
        state["items"] = done
        state["total"] = total
        job.save_manifest(manifest)
        print(f"[{name}] {done}/{total}", file=sys.stderr, flush=True)

    return progress


def _reset_vram_peak() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


@contextmanager
def _heartbeat(beat: Callable[[], None]) -> Generator[None]:
    """Refresh the job lock from a background thread while a stage may sit in one long call."""
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(HEARTBEAT_S):
            beat()

    thread = threading.Thread(target=loop, name="job-lock-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


def _options_note(stored: IndexOptions, requested: IndexOptions) -> str:
    old = cast(dict[str, object], stored)
    new = cast(dict[str, object], requested)
    changed = [f"{key} {old[key]} -> {new[key]}" for key in _STORED_OPTIONS if old[key] != new[key]]
    if not changed:
        return ""
    return f"stored options kept ({'; '.join(changed)} ignored); add --force to apply them"


def _quote(path: Path) -> str:
    text = str(path)
    return f'"{text}"' if any(c.isspace() for c in text) else text


# --- summary -------------------------------------------------------------------------------------


def _payload(
    job: Job, manifest: Manifest, *, cached: bool, took: float, notes: list[str]
) -> Payload:
    media = manifest["media"]
    summary: dict[str, object] = {
        "id": job.id,
        "file": manifest["source"]["filename"],
        "duration": fmt_time(media["duration_ms"]) if media else "unknown",
        "status": manifest["status"],
        "model": vlm_name(manifest["options"]),
        "cached": cached,
        "dead_air": _dead_air(job, manifest),
        "scenes": _count_scenes(job),
        "frames": 0,
        "failed_frames": 0,
        "transcript": _count_segments(job),
        "sounds": _count_events(job),
        "took": fmt_time(round(took * 1000)),
        "note": "; ".join(n for n in notes if n),
    }
    if job.path("frames").exists():
        rows = job.load_frames()["frames"]
        summary["frames"] = sum(1 for f in rows if f["duplicate_of"] is None)
        summary["failed_frames"] = sum(1 for f in rows if f["status"] == "failed")
    return Payload(
        data={"job": summary},
        help=[
            f"Run `analyze-video-axi scenes {job.id}` to list the scenes",
            f"Run `analyze-video-axi show {job.id}` to see every stage",
        ],
    )


def _dead_air(job: Job, manifest: Manifest) -> str:
    if not job.path("deadair").exists():
        return "none"
    dead = job.load_deadair()["dead"]
    if not dead:
        return "none"
    total = sum(r["end_ms"] - r["start_ms"] for r in dead)
    text = f"{len(dead)} range{'' if len(dead) == 1 else 's'}, {fmt_time(total)}"
    return text if manifest["options"]["skip_dead_air"] else f"{text} (not skipped)"


def _count_scenes(job: Job) -> int:
    return len(job.load_scenes()["scenes"]) if job.path("scenes").exists() else 0


def _count_segments(job: Job) -> int:
    return len(job.load_transcript()["segments"]) if job.path("transcript").exists() else 0


def _count_events(job: Job) -> int:
    return len(job.load_sounds()["events"]) if job.path("sounds").exists() else 0
