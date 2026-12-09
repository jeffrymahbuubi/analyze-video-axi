"""Pipeline tests: the runner is driven with fake stage modules and patched model checks."""

import argparse
import shutil
import sys
import threading
import time
import types
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from analyze_video_axi import pipeline, stages
from analyze_video_axi.backends.torch import runtime
from analyze_video_axi.commands import index as index_command
from analyze_video_axi.contracts import (
    STAGE_NAMES,
    CliError,
    IndexOptions,
    Job,
    Media,
    Payload,
    StageContext,
    StageResult,
)
from analyze_video_axi.store import create_job, job_id_for, job_lock, jobs_root, open_job
from helpers import make_job

Behavior = Callable[[StageContext], StageResult]

_ARTIFACT_OF = {
    "deadair": "deadair.json",
    "audio": "audio.json",
    "transcribe": "transcript.json",
    "sounds": "sounds.json",
    "frames": "frames.json",
    "scenes": "scenes.json",
}


class Fakes:
    """Fake stage modules: records each call and writes the artifact of a synthetic job."""

    def __init__(self, reference: Job) -> None:
        self.reference = reference
        self.calls: list[str] = []
        self.contexts: list[tuple[str, StageContext]] = []
        self.overrides: dict[str, Behavior] = {}

    def default(self, name: str, ctx: StageContext) -> StageResult:
        if name == "probe":
            media: Media = self.reference.manifest()["media"]  # type: ignore[assignment]
            return StageResult(items=1, media=media)
        artifact = _ARTIFACT_OF.get(name)
        if artifact:
            shutil.copy(self.reference.dir / artifact, ctx.job.dir / artifact)
        return StageResult(items=2)

    def run(self, name: str, ctx: StageContext) -> StageResult:
        self.calls.append(name)
        self.contexts.append((name, ctx))
        return self.overrides.get(name, lambda c: self.default(name, c))(ctx)

    def options_of(self, name: str) -> IndexOptions:
        return next(c.options for n, c in reversed(self.contexts) if n == name)


@pytest.fixture
def fakes(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fakes:
    reference = make_job(tmp_path / "ref")
    fake = Fakes(reference)
    registry: dict[str, str] = {}
    for name in STAGE_NAMES:
        module = types.ModuleType(f"fake_stage_{name}")

        def run(ctx: StageContext, stage: str = name) -> StageResult:
            return fake.run(stage, ctx)

        module.run = run  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, module.__name__, module)
        registry[name] = module.__name__
    monkeypatch.setattr(stages, "STAGES", registry)

    def fake_require(role: str) -> Path:
        return tmp_path

    def fake_pick(requested: str) -> str:
        return "cpu" if requested == "cpu" else "cuda"

    def fake_require_vlm(name: str, device: str | None = None) -> Path:
        return tmp_path

    monkeypatch.setattr(pipeline, "require_model", fake_require)
    monkeypatch.setattr(pipeline, "require_vlm", fake_require_vlm)
    monkeypatch.setattr(pipeline, "pick_device", fake_pick)
    return fake


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "talk.mp4"
    path.write_bytes(b"not really a video, the stages are fakes" * 50)
    return path


def opts(**changes: object) -> IndexOptions:
    base: IndexOptions = {
        "skip_dead_air": True,
        "max_frames": 900,
        "scene_threshold": 0.10,
        "device": "auto",
    }
    return {**base, **changes}  # type: ignore[typeddict-item]


def summary(payload: Payload) -> dict[str, object]:
    job = payload.data["job"]
    assert isinstance(job, dict)
    return job  # type: ignore[return-value]


def job_dirs() -> list[Path]:
    root = jobs_root()
    return [p for p in root.iterdir()] if root.exists() else []


# --- First run -------------------------------------------------------------------------------


def test_first_run_indexes_all_stages(fakes: Fakes, video: Path) -> None:
    payload = pipeline.run_index(video, opts())
    assert fakes.calls == list(STAGE_NAMES)
    data = summary(payload)
    assert data["id"] == job_id_for(video)
    assert data["file"] == "talk.mp4"
    assert data["duration"] == "0:10:00"
    assert data["status"] == "indexed"
    assert data["cached"] is False
    assert data["dead_air"] == "1 range, 0:01:00"
    assert (data["scenes"], data["frames"], data["failed_frames"]) == (3, 8, 0)
    assert (data["transcript"], data["sounds"]) == (12, 2)
    assert list(data) == [
        "id",
        "file",
        "duration",
        "status",
        "model",
        "cached",
        "dead_air",
        "scenes",
        "frames",
        "failed_frames",
        "transcript",
        "sounds",
        "took",
        "note",
    ]
    assert payload.exit_code == 0 and payload.help

    job = open_job(job_id_for(video))
    manifest = job.manifest()
    assert manifest["status"] == "indexed"
    assert manifest["media"] is not None and manifest["media"]["duration_ms"] == 600_000
    assert {s["status"] for s in manifest["stages"].values()} == {"done"}
    assert manifest["stages"]["audio"]["items"] == 2
    assert not (job.dir / "job.lock").exists()


def test_stage_context_carries_resolved_device(fakes: Fakes, video: Path) -> None:
    pipeline.run_index(video, opts(device="auto"))
    assert fakes.options_of("describe")["device"] == "cuda"
    assert open_job(job_id_for(video)).manifest()["options"]["device"] == "cuda"


def test_cpu_run_carries_a_slow_note(fakes: Fakes, video: Path) -> None:
    data = summary(pipeline.run_index(video, opts(device="cpu")))
    assert "CPU" in str(data["note"]) and "slow" in str(data["note"])


def test_stage_notes_and_skipped_stage(fakes: Fakes, video: Path) -> None:
    fakes.overrides["sounds"] = lambda ctx: StageResult(skipped=True, note="no audio stream")
    data = summary(pipeline.run_index(video, opts()))
    assert data["status"] == "indexed"
    assert "sounds: no audio stream" in str(data["note"])
    job = open_job(job_id_for(video))
    assert job.manifest()["stages"]["sounds"]["status"] == "skipped"
    fakes.calls.clear()
    pipeline.run_index(video, opts(), force=False, from_stage="frames")
    assert "sounds" not in fakes.calls  # skipped stages stay skipped on a resume


# --- Missing file, not a video, missing models, no GPU -----------------------------------------


def test_missing_file_leaves_no_job(fakes: Fakes, tmp_path: Path) -> None:
    with pytest.raises(CliError) as caught:
        pipeline.run_index(tmp_path / "nope.mp4", opts())
    assert caught.value.code == 1 and "not found" in caught.value.message and caught.value.help
    assert fakes.calls == [] and job_dirs() == []


def test_directory_is_not_a_video(fakes: Fakes, tmp_path: Path) -> None:
    with pytest.raises(CliError):
        pipeline.run_index(tmp_path, opts())
    assert job_dirs() == []


def test_file_without_video_stream_is_removed_again(fakes: Fakes, video: Path) -> None:
    def probe(ctx: StageContext) -> StageResult:
        raise CliError("talk.mp4 has no video stream")

    fakes.overrides["probe"] = probe
    with pytest.raises(CliError) as caught:
        pipeline.run_index(video, opts())
    assert "no video stream" in caught.value.message
    assert caught.value.code == 1 and caught.value.help
    assert fakes.calls == ["probe"]
    assert job_dirs() == []


def test_failing_probe_keeps_a_job_from_an_earlier_run(fakes: Fakes, video: Path) -> None:
    pipeline.run_index(video, opts())

    def probe(ctx: StageContext) -> StageResult:
        raise CliError("boom")

    fakes.overrides["probe"] = probe
    with pytest.raises(CliError):
        pipeline.run_index(video, opts(), force=True)
    assert len(job_dirs()) == 1


def test_missing_model_stops_before_any_stage(
    fakes: Fakes, video: Path, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from analyze_video_axi.models import require_model, require_vlm

    monkeypatch.setattr(pipeline, "require_model", require_model)
    monkeypatch.setattr(pipeline, "require_vlm", require_vlm)
    for dirname in ("distil-large-v3.5", "ast-audioset"):
        folder = models_dir / dirname
        folder.mkdir()
        (folder / "config.json").write_text("{}", encoding="utf-8")
        (folder / "model.safetensors").write_bytes(b"x")
    with pytest.raises(CliError) as caught:
        pipeline.run_index(video, opts())
    assert caught.value.code == 1
    assert any(
        "hf-safe-get Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec" in h for h in caught.value.help
    )
    assert fakes.calls == [] and job_dirs() == []


def test_forced_gpu_without_gpu_fails_before_any_stage(
    fakes: Fakes, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_gpu = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", no_gpu)
    monkeypatch.setattr(pipeline, "pick_device", runtime.pick_device)
    with pytest.raises(CliError) as caught:
        pipeline.run_index(video, opts(device="cuda"))
    assert caught.value.code == 1 and "cuda" in caught.value.message
    assert fakes.calls == [] and job_dirs() == []


def test_unknown_stage_is_a_usage_error(fakes: Fakes, video: Path) -> None:
    with pytest.raises(CliError) as caught:
        pipeline.run_index(video, opts(), from_stage="nonsense")
    assert caught.value.code == 2 and "describe" in caught.value.message


# --- Idempotence, force, rerun from a stage ----------------------------------------------------


def test_second_run_is_cached_and_loads_no_model(
    fakes: Fakes, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = summary(pipeline.run_index(video, opts()))
    fakes.calls.clear()

    def forbidden(role: str) -> Path:
        raise AssertionError("a cached run must not look at models")

    monkeypatch.setattr(pipeline, "require_model", forbidden)
    second = summary(pipeline.run_index(video, opts()))
    assert fakes.calls == []
    assert second["cached"] is True
    assert {k: v for k, v in second.items() if k not in ("cached", "took")} == {
        k: v for k, v in first.items() if k not in ("cached", "took")
    }


def test_copy_at_another_path_hits_the_same_job(fakes: Fakes, video: Path, tmp_path: Path) -> None:
    first = summary(pipeline.run_index(video, opts()))
    copy = tmp_path / "elsewhere.mp4"
    shutil.copy(video, copy)
    fakes.calls.clear()
    second = summary(pipeline.run_index(copy, opts()))
    assert second["id"] == first["id"] and second["cached"] is True and fakes.calls == []


def test_force_reruns_every_stage_with_new_options(fakes: Fakes, video: Path) -> None:
    pipeline.run_index(video, opts())
    fakes.calls.clear()
    data = summary(pipeline.run_index(video, opts(max_frames=200), force=True))
    assert fakes.calls == list(STAGE_NAMES)
    assert data["cached"] is False
    assert open_job(job_id_for(video)).manifest()["options"]["max_frames"] == 200


def test_rerun_from_a_stage_runs_only_that_stage_and_later(fakes: Fakes, video: Path) -> None:
    pipeline.run_index(video, opts())
    fakes.calls.clear()
    data = summary(pipeline.run_index(video, opts(), from_stage="describe"))
    assert fakes.calls == ["describe", "scenes"]
    assert data["status"] == "indexed" and data["cached"] is False
    stages_state = open_job(job_id_for(video)).manifest()["stages"]
    assert {s["status"] for s in stages_state.values()} == {"done"}


def _described_frame(ms: int, duplicate_of: int | None) -> dict[str, object]:
    return {
        "ms": ms,
        "file": f"frames/t{ms:08d}.jpg",
        "duplicate_of": duplicate_of,
        "end_ms": ms + 1000,
        "activity": 0.0,
        "status": "ok" if duplicate_of is None else "pending",
        "kind": "code",
        "title": "Old title",
        "description": "Old description",
        "text": "old text",
        "motion": "",
        "raw": "",
        "seconds": 3.5,
    }


def test_rerun_from_describe_clears_old_descriptions(fakes: Fakes, video: Path) -> None:
    pipeline.run_index(video, opts())
    job = open_job(job_id_for(video))
    job.save(
        "frames",
        {"strip_step_ms": 2000, "cap_hit": False, "frames": [_described_frame(0, None)]},
    )
    seen: list[str] = []

    def describe(ctx: StageContext) -> StageResult:
        seen.extend(f["status"] for f in ctx.job.load_frames()["frames"])
        return StageResult(items=1)

    fakes.overrides["describe"] = describe
    pipeline.run_index(video, opts(), from_stage="describe")
    assert seen == ["pending"]
    assert job.load_frames()["frames"][0]["title"] == ""


def test_resume_keeps_described_frames(fakes: Fakes, video: Path) -> None:
    fail_describe(fakes, RuntimeError("killed"))
    with pytest.raises(CliError):
        pipeline.run_index(video, opts())
    job = open_job(job_id_for(video))
    job.save(
        "frames",
        {"strip_step_ms": 2000, "cap_hit": False, "frames": [_described_frame(0, None)]},
    )
    seen: list[str] = []

    def describe(ctx: StageContext) -> StageResult:
        seen.extend(f["status"] for f in ctx.job.load_frames()["frames"])
        return StageResult(items=1)

    fakes.overrides["describe"] = describe
    pipeline.run_index(video, opts())
    assert seen == ["ok"]


# --- Failure and resume ------------------------------------------------------------------------


def fail_describe(fakes: Fakes, error: Exception) -> None:
    def describe(ctx: StageContext) -> StageResult:
        raise error

    fakes.overrides["describe"] = describe


def test_failed_stage_is_recorded_and_earlier_artifacts_stay(fakes: Fakes, video: Path) -> None:
    fail_describe(fakes, RuntimeError("CUDA out of memory.\nTried to allocate 2 GiB\n  more"))
    with pytest.raises(CliError) as caught:
        pipeline.run_index(video, opts())
    error = caught.value
    assert error.code == 1 and error.message.startswith("stage describe failed:")
    assert "out of memory" in error.message and "\n" not in error.message
    assert any("index" in h and "resume from describe" in h for h in error.help)
    assert any("show " in h for h in error.help)
    assert fakes.calls == [*STAGE_NAMES[:7]]  # scenes never ran

    job = open_job(job_id_for(video))
    manifest = job.manifest()
    assert manifest["status"] == "failed"
    state = manifest["stages"]["describe"]
    assert state["status"] == "failed" and "out of memory" in str(state["error"])
    assert "\n" not in str(state["error"])
    assert manifest["stages"]["scenes"]["status"] == "pending"
    assert len(job.load_transcript()["segments"]) == 12  # lookups still work
    assert not (job.dir / "job.lock").exists()


def test_rerun_after_failure_skips_done_stages(fakes: Fakes, video: Path) -> None:
    fail_describe(fakes, RuntimeError("out of memory"))
    with pytest.raises(CliError):
        pipeline.run_index(video, opts())
    fakes.calls.clear()
    fakes.overrides.clear()
    data = summary(pipeline.run_index(video, opts()))
    assert fakes.calls == ["describe", "scenes"]
    assert data["status"] == "indexed" and data["cached"] is False
    assert open_job(job_id_for(video)).manifest()["stages"]["describe"]["error"] is None


def test_stage_cli_error_help_is_forwarded(fakes: Fakes, video: Path) -> None:
    def frames(ctx: StageContext) -> StageResult:
        raise CliError(
            "work files are missing",
            help=["Run `analyze-video-axi index talk.mp4 --from-stage audio` to recreate them"],
        )

    fakes.overrides["frames"] = frames
    with pytest.raises(CliError) as caught:
        pipeline.run_index(video, opts())
    assert caught.value.help[0].endswith("--from-stage audio` to recreate them")
    assert "work files are missing" in caught.value.message


def test_interrupt_marks_the_job_failed_and_releases_the_lock(fakes: Fakes, video: Path) -> None:
    def describe(ctx: StageContext) -> StageResult:
        raise KeyboardInterrupt

    fakes.overrides["describe"] = describe
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_index(video, opts())
    job = open_job(job_id_for(video))
    manifest = job.manifest()
    assert manifest["status"] == "failed"
    assert manifest["stages"]["describe"]["error"] == "interrupted"
    assert not (job.dir / "job.lock").exists()


def test_stored_options_win_with_a_note(fakes: Fakes, video: Path) -> None:
    fail_describe(fakes, RuntimeError("out of memory"))
    with pytest.raises(CliError):
        pipeline.run_index(video, opts())
    fakes.overrides.clear()
    data = summary(pipeline.run_index(video, opts(max_frames=200, skip_dead_air=False)))
    assert "max_frames 900 -> 200" in str(data["note"])
    assert "skip_dead_air True -> False" in str(data["note"])
    assert fakes.options_of("describe")["max_frames"] == 900
    assert open_job(job_id_for(video)).manifest()["options"]["max_frames"] == 900


def test_cached_run_also_reports_differing_options(fakes: Fakes, video: Path) -> None:
    pipeline.run_index(video, opts())
    data = summary(pipeline.run_index(video, opts(scene_threshold=0.3)))
    assert data["cached"] is True and "scene_threshold" in str(data["note"])


# --- Lock, heartbeat, progress -------------------------------------------------------------------


def test_second_indexer_fails_at_once(fakes: Fakes, video: Path) -> None:
    job = create_job(video, job_id_for(video), opts())
    with job_lock(job), pytest.raises(CliError) as caught:
        pipeline.run_index(video, opts())
    assert "being indexed" in caught.value.message and caught.value.code == 1
    assert fakes.calls == []
    assert job.dir.exists()  # a contended lock never deletes the job


def test_lock_is_refreshed_while_a_stage_runs(
    fakes: Fakes, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    beats: list[int] = []

    @contextmanager
    def counting_lock(job: Job) -> Generator[Callable[[], None]]:
        with job_lock(job) as beat:

            def counted() -> None:
                beats.append(1)
                beat()

            yield counted

    monkeypatch.setattr(pipeline, "job_lock", counting_lock)
    monkeypatch.setattr(pipeline, "HEARTBEAT_S", 0.02)
    fakes.overrides["describe"] = lambda ctx: (time.sleep(0.3), StageResult(items=1))[1]
    pipeline.run_index(video, opts())
    assert len(beats) >= 3
    assert not any(t.name == "job-lock-heartbeat" for t in threading.enumerate())


def test_progress_goes_to_stderr_and_manifest_at_most_every_five_seconds(
    fakes: Fakes, video: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    now = [100.0]
    monkeypatch.setattr(pipeline, "_clock", lambda: now[0])
    seen: list[tuple[int, int]] = []

    def describe(ctx: StageContext) -> StageResult:
        job = ctx.job

        def stored() -> tuple[int, int]:
            state = job.manifest()["stages"]["describe"]
            return state["items"], state["total"]

        ctx.progress(1, 10)
        seen.append(stored())
        now[0] += 1
        ctx.progress(2, 10)
        seen.append(stored())
        now[0] += 5
        ctx.progress(3, 10)
        seen.append(stored())
        now[0] += 0.1
        ctx.progress(10, 10)  # the last one always goes through
        seen.append(stored())
        return StageResult(items=10)

    fakes.overrides["describe"] = describe
    pipeline.run_index(video, opts())
    assert seen == [(1, 10), (1, 10), (3, 10), (10, 10)]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[describe] 1/10" in captured.err and "[describe] 2/10" not in captured.err
    assert "[describe] 3/10" in captured.err and "[describe] 10/10" in captured.err


# --- commands/index.py ---------------------------------------------------------------------------


def parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    index_command.configure(parser)
    return parser.parse_args(argv)


def test_command_defaults_and_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(
        video: Path, options: IndexOptions, *, force: bool, from_stage: str | None
    ) -> Payload:
        captured.update(video=video, options=options, force=force, from_stage=from_stage)
        return Payload(data={"job": {}})

    monkeypatch.setattr(pipeline, "run_index", fake_run)
    index_command.run(parse("talk.mp4"))
    assert captured == {
        "video": Path("talk.mp4"),
        "options": {
            "skip_dead_air": True,
            "max_frames": 900,
            "scene_threshold": 0.10,
            "device": "auto",
        },
        "force": False,
        "from_stage": None,
    }
    index_command.run(
        parse(
            "talk.mp4",
            "--force",
            "--from-stage",
            "describe",
            "--no-skip-dead-air",
            "--max-frames",
            "50",
            "--scene-threshold",
            "0.2",
            "--device",
            "cpu",
        )
    )
    assert captured["force"] is True and captured["from_stage"] == "describe"
    assert captured["options"] == {
        "skip_dead_air": False,
        "max_frames": 50,
        "scene_threshold": 0.2,
        "device": "cpu",
    }
    assert index_command.SUMMARY


@pytest.mark.parametrize(
    "flags", [["--max-frames", "0"], ["--scene-threshold", "0"], ["--scene-threshold", "1.5"]]
)
def test_command_rejects_out_of_range_numbers(flags: list[str]) -> None:
    with pytest.raises(CliError) as caught:
        index_command.run(parse("talk.mp4", *flags))
    assert caught.value.code == 2 and caught.value.help
