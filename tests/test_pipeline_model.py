"""Pipeline tests for the description model (spec video-indexing and job-store, change
add-8b-index-option): the choice of model, the checks before an 8B run and the switch of a job.

The stages are fakes and no model is loaded. `models.quant_installed` is patched, so the 4-bit
package is never needed.
"""

import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from analyze_video_axi import models, pipeline, stages
from analyze_video_axi.contracts import (
    STAGE_NAMES,
    CliError,
    IndexOptions,
    Payload,
    StageContext,
    StageResult,
)
from analyze_video_axi.store import job_id_for, jobs_root, open_job

MODEL_8B = models.OPTIONAL_MODELS["vlm-8b"]
Behavior = Callable[[StageContext], StageResult]
SWITCH_NOTE = "description model changed {old} -> {new}: describe and scenes run again"


class Stages:
    """Fake stage modules: they record each call (and the options the stage got)."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.options: list[tuple[str, dict[str, Any]]] = []
        self.overrides: dict[str, Behavior] = {}

    def run(self, name: str, ctx: StageContext) -> StageResult:
        self.calls.append(name)
        self.options.append((name, dict(ctx.options)))
        behavior = self.overrides.get(name)
        return behavior(ctx) if behavior else StageResult(items=1)

    def model_of(self, name: str) -> object:
        return next(o for n, o in reversed(self.options) if n == name).get("model")


@pytest.fixture
def fake_stages(home: Path, monkeypatch: pytest.MonkeyPatch) -> Stages:
    fake = Stages()
    registry: dict[str, str] = {}
    for name in STAGE_NAMES:
        module = types.ModuleType(f"fake_model_stage_{name}")

        def run(ctx: StageContext, stage: str = name) -> StageResult:
            return fake.run(stage, ctx)

        module.run = run  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, module.__name__, module)
        registry[name] = module.__name__
    monkeypatch.setattr(stages, "STAGES", registry)
    return fake


@pytest.fixture
def checks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[str, str | None]]:
    """Fake the checks; the list records them in the order they ran."""
    seen: list[tuple[str, str | None]] = []

    def require_model(role: str) -> Path:
        seen.append((role, None))
        return tmp_path

    def pick_device(requested: str) -> str:
        seen.append(("device", requested))
        return "cpu" if requested == "cpu" else "cuda"

    def require_vlm(name: str, device: str | None = None) -> Path:
        seen.append((f"vlm:{name}", device))
        return tmp_path

    monkeypatch.setattr(pipeline, "require_model", require_model)
    monkeypatch.setattr(pipeline, "pick_device", pick_device)
    monkeypatch.setattr(pipeline, "require_vlm", require_vlm)
    return seen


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


def summary(payload: Payload) -> dict[str, Any]:
    job = payload.data["job"]
    assert isinstance(job, dict)
    return cast(dict[str, Any], job)


def job_dirs() -> list[Path]:
    root = jobs_root()
    return list(root.iterdir()) if root.exists() else []


def frame(ms: int, status: str) -> dict[str, object]:
    ok = status == "ok"
    return {
        "ms": ms,
        "file": f"frames/t{ms:08d}.jpg",
        "duplicate_of": None,
        "end_ms": ms + 1000,
        "activity": 0.0,
        "status": status,
        "kind": "code" if ok else "",
        "title": "Old title" if ok else "",
        "description": "Old description" if ok else "",
        "text": "old text" if ok else "",
        "motion": "",
        "raw": "",
        "seconds": 3.5 if ok else 0.0,
    }


def write_frames(job_id: str, statuses: list[str]) -> None:
    rows = [frame(i * 1000, status) for i, status in enumerate(statuses)]
    open_job(job_id).save("frames", {"strip_step_ms": 2000, "cap_hit": False, "frames": rows})


def record_frames(fake: Stages, store_in: list[list[str]]) -> None:
    def describe(ctx: StageContext) -> StageResult:
        store_in.append([f["status"] for f in ctx.job.load_frames()["frames"]])
        return StageResult(items=1)

    fake.overrides["describe"] = describe


def manifest_of(video: Path) -> Any:
    return open_job(job_id_for(video)).manifest()


# --- the choice of model and the checks before it ------------------------------------------------


def test_default_is_unchanged(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    data = summary(pipeline.run_index(video, opts()))
    assert fake_stages.calls == list(STAGE_NAMES)
    assert data["status"] == "indexed" and data["model"] == "4b"
    assert list(data)[:4] == ["id", "file", "duration", "status"] and list(data)[4] == "model"
    manifest = manifest_of(video)
    assert manifest["options"]["model"] == "4b"
    assert manifest["models"]["vlm"] == {
        "repo": models.MODELS["vlm"].repo,
        "sha": models.MODELS["vlm"].sha,
        "quant": None,
    }
    assert fake_stages.model_of("describe") == "4b"
    assert ("vlm:4b", "cuda") in checks


def test_checks_run_in_the_frozen_order(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    pipeline.run_index(video, opts(device="auto", model="8b-4bit"))
    assert checks == [
        ("asr", None),
        ("sound", None),
        ("device", "auto"),
        ("vlm:8b-4bit", "cuda"),
    ]


def test_8b_new_job_records_the_8b(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    data = summary(pipeline.run_index(video, opts(model="8b-4bit")))
    assert data["model"] == "8b-4bit" and data["status"] == "indexed"
    manifest = manifest_of(video)
    assert manifest["options"]["model"] == "8b-4bit"
    assert manifest["models"]["vlm"] == {
        "repo": MODEL_8B.repo,
        "sha": MODEL_8B.sha,
        "quant": "nf4",
    }
    assert fake_stages.model_of("describe") == "8b-4bit"
    assert fake_stages.model_of("scenes") == "8b-4bit"


def test_unknown_model_is_a_usage_error_and_creates_no_job(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    with pytest.raises(CliError) as caught:
        pipeline.run_index(video, opts(model="16b"))
    assert caught.value.code == 2 and "4b" in caught.value.message
    assert "8b-4bit" in caught.value.message
    assert fake_stages.calls == [] and checks == [] and job_dirs() == []


@pytest.fixture
def real_checks(monkeypatch: pytest.MonkeyPatch, models_dir: Path) -> Callable[..., None]:
    """The real `require_model` and `require_vlm`; folders and package are chosen per test."""

    def setup(*, folders: tuple[str, ...], quant: bool, device: str = "cuda") -> None:
        for dirname in folders:
            folder = models_dir / dirname
            folder.mkdir()
            (folder / "config.json").write_text("{}", encoding="utf-8")
            (folder / "model.safetensors").write_bytes(b"x")
        monkeypatch.setattr(models, "quant_installed", lambda: quant)
        monkeypatch.setattr(pipeline, "require_model", models.require_model)
        monkeypatch.setattr(pipeline, "require_vlm", models.require_vlm)

        def pick_device(requested: str) -> str:
            return device if requested == "auto" else requested

        monkeypatch.setattr(pipeline, "pick_device", pick_device)

    return setup


ASR, SOUND = "distil-large-v3.5", "ast-audioset"
VLM_4B, VLM_8B = "Qwen3-VL-4B-Instruct", "Qwen3-VL-8B-Instruct"


def test_8b_without_gpu_fails_before_any_stage(
    fake_stages: Stages, real_checks: Callable[..., None], video: Path
) -> None:
    real_checks(folders=(ASR, SOUND, VLM_4B, VLM_8B), quant=True)
    with pytest.raises(CliError) as caught:
        pipeline.run_index(video, opts(device="cpu", model="8b-4bit"))
    assert caught.value.code == 1 and "CUDA" in caught.value.message
    assert any("without `--model`" in h for h in caught.value.help)
    assert fake_stages.calls == [] and job_dirs() == []


def test_8b_without_the_4bit_package_fails_before_any_stage(
    fake_stages: Stages, real_checks: Callable[..., None], video: Path
) -> None:
    real_checks(folders=(ASR, SOUND, VLM_4B, VLM_8B), quant=False)
    with pytest.raises(CliError) as caught:
        pipeline.run_index(video, opts(model="8b-4bit"))
    assert caught.value.code == 1 and "bitsandbytes" in caught.value.message
    assert any("analyze-video-axi[8b]" in h for h in caught.value.help)
    assert any("uv sync --extra 8b" in h for h in caught.value.help)
    assert fake_stages.calls == [] and job_dirs() == []


def test_8b_without_the_8b_folder_fails_before_any_stage(
    fake_stages: Stages, real_checks: Callable[..., None], video: Path
) -> None:
    real_checks(folders=(ASR, SOUND, VLM_4B), quant=True)
    with pytest.raises(CliError) as caught:
        pipeline.run_index(video, opts(model="8b-4bit"))
    assert caught.value.code == 1
    assert any(
        f"hf-safe-get {MODEL_8B.repo} --revision {MODEL_8B.sha}" in h for h in caught.value.help
    )
    assert fake_stages.calls == [] and job_dirs() == []


def test_default_run_needs_neither_the_8b_folder_nor_the_package(
    fake_stages: Stages, real_checks: Callable[..., None], video: Path
) -> None:
    real_checks(folders=(ASR, SOUND, VLM_4B), quant=False)
    data = summary(pipeline.run_index(video, opts()))
    assert data["status"] == "indexed" and data["model"] == "4b"


def test_8b_run_does_not_need_the_4b_folder(
    fake_stages: Stages, real_checks: Callable[..., None], video: Path
) -> None:
    real_checks(folders=(ASR, SOUND, VLM_8B), quant=True)
    data = summary(pipeline.run_index(video, opts(model="8b-4bit")))
    assert data["status"] == "indexed" and data["model"] == "8b-4bit"


def test_failed_check_on_an_existing_job_changes_nothing(
    fake_stages: Stages, real_checks: Callable[..., None], video: Path
) -> None:
    real_checks(folders=(ASR, SOUND, VLM_4B), quant=True)
    pipeline.run_index(video, opts())
    write_frames(job_id_for(video), ["ok", "ok"])
    fake_stages.calls.clear()
    with pytest.raises(CliError):
        pipeline.run_index(video, opts(model="8b-4bit"))  # the 8B folder is absent
    assert fake_stages.calls == []
    manifest = manifest_of(video)
    assert manifest["options"]["model"] == "4b" and manifest["status"] == "indexed"
    assert manifest["models"]["vlm"]["sha"] == models.MODELS["vlm"].sha
    rows = open_job(job_id_for(video)).load_frames()["frames"]
    assert [r["status"] for r in rows] == ["ok", "ok"]


# --- one description model per job ---------------------------------------------------------------


def test_cached_job_keeps_its_model_and_loads_no_model(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    pipeline.run_index(video, opts(model="8b-4bit"))
    fake_stages.calls.clear()
    checks.clear()
    data = summary(pipeline.run_index(video, opts()))
    assert data["cached"] is True and data["model"] == "8b-4bit"
    assert fake_stages.calls == [] and checks == []


def test_same_model_asked_again_is_cached(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    pipeline.run_index(video, opts(model="8b-4bit"))
    fake_stages.calls.clear()
    checks.clear()
    data = summary(pipeline.run_index(video, opts(model="8b-4bit")))
    assert data["cached"] is True and data["model"] == "8b-4bit"
    assert fake_stages.calls == [] and checks == []


def test_model_4b_asked_of_an_older_job_is_cached(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    pipeline.run_index(video, opts())
    job = open_job(job_id_for(video))
    manifest = job.manifest()
    del manifest["options"]["model"]  # a manifest from before the field existed
    manifest["models"]["vlm"] = {"repo": models.MODELS["vlm"].repo, "sha": models.MODELS["vlm"].sha}
    job.save_manifest(manifest)
    fake_stages.calls.clear()
    assert summary(pipeline.run_index(video, opts()))["model"] == "4b"
    data = summary(pipeline.run_index(video, opts(model="4b")))
    assert data["cached"] is True and data["model"] == "4b" and fake_stages.calls == []


def test_switch_on_an_indexed_job_runs_describe_and_scenes_only(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    pipeline.run_index(video, opts())
    job_id = job_id_for(video)
    write_frames(job_id, ["ok", "ok", "ok"])
    fake_stages.calls.clear()
    seen: list[list[str]] = []
    record_frames(fake_stages, seen)

    data = summary(pipeline.run_index(video, opts(model="8b-4bit")))

    assert fake_stages.calls == ["describe", "scenes"]
    assert seen == [["pending", "pending", "pending"]]
    assert data["cached"] is False and data["status"] == "indexed" and data["model"] == "8b-4bit"
    assert SWITCH_NOTE.format(old="4b", new="8b-4bit") in data["note"]
    manifest = manifest_of(video)
    assert manifest["options"]["model"] == "8b-4bit"
    assert manifest["models"]["vlm"] == {
        "repo": MODEL_8B.repo,
        "sha": MODEL_8B.sha,
        "quant": "nf4",
    }
    assert fake_stages.model_of("describe") == "8b-4bit"
    assert ("vlm:8b-4bit", "cuda") in checks
    assert len(job_dirs()) == 1 and job_dirs()[0].name == job_id  # one job for the file


def test_switch_back_names_both_models(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    pipeline.run_index(video, opts(model="8b-4bit"))
    data = summary(pipeline.run_index(video, opts(model="4b")))
    assert SWITCH_NOTE.format(old="8b-4bit", new="4b") in data["note"]
    assert manifest_of(video)["models"]["vlm"]["quant"] is None


def test_switch_on_an_interrupted_job_describes_every_frame_again(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    def killed(ctx: StageContext) -> StageResult:
        raise RuntimeError("killed")

    fake_stages.overrides["describe"] = killed
    with pytest.raises(CliError):
        pipeline.run_index(video, opts())
    write_frames(job_id_for(video), ["ok", "ok", "pending", "pending"])
    fake_stages.calls.clear()
    seen: list[list[str]] = []
    record_frames(fake_stages, seen)

    pipeline.run_index(video, opts(model="8b-4bit"))

    assert fake_stages.calls == ["describe", "scenes"]
    assert seen == [["pending"] * 4]
    assert manifest_of(video)["options"]["model"] == "8b-4bit"
    rows = open_job(job_id_for(video)).load_frames()["frames"]
    assert all(r["title"] == "" and r["text"] == "" for r in rows)


def test_resume_keeps_the_model_and_the_described_frames(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    def killed(ctx: StageContext) -> StageResult:
        raise RuntimeError("killed")

    fake_stages.overrides["describe"] = killed
    with pytest.raises(CliError):
        pipeline.run_index(video, opts(model="8b-4bit"))
    write_frames(job_id_for(video), ["ok", "ok", "pending"])
    fake_stages.calls.clear()
    checks.clear()
    seen: list[list[str]] = []
    record_frames(fake_stages, seen)

    data = summary(pipeline.run_index(video, opts()))

    assert fake_stages.calls == ["describe", "scenes"]
    assert seen == [["ok", "ok", "pending"]]  # nothing cleared on a plain resume
    assert fake_stages.model_of("describe") == "8b-4bit"
    assert data["model"] == "8b-4bit" and "description model changed" not in data["note"]
    assert ("vlm:8b-4bit", "cuda") in checks  # an 8B resume is checked like an 8B run


def test_resume_with_the_same_model_given_clears_nothing(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    def killed(ctx: StageContext) -> StageResult:
        raise RuntimeError("killed")

    fake_stages.overrides["describe"] = killed
    with pytest.raises(CliError):
        pipeline.run_index(video, opts(model="8b-4bit"))
    write_frames(job_id_for(video), ["ok", "pending"])
    seen: list[list[str]] = []
    record_frames(fake_stages, seen)
    data = summary(pipeline.run_index(video, opts(model="8b-4bit")))
    assert seen == [["ok", "pending"]] and "description model changed" not in data["note"]


def test_force_without_model_keeps_the_jobs_model(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    pipeline.run_index(video, opts(model="8b-4bit"))
    fake_stages.calls.clear()
    checks.clear()
    data = summary(pipeline.run_index(video, opts(max_frames=200), force=True))
    assert fake_stages.calls == list(STAGE_NAMES)
    assert data["model"] == "8b-4bit" and "description model changed" not in data["note"]
    manifest = manifest_of(video)
    assert manifest["options"]["model"] == "8b-4bit"
    assert manifest["models"]["vlm"]["sha"] == MODEL_8B.sha
    assert ("vlm:8b-4bit", "cuda") in checks


def test_force_with_another_model_switches(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    pipeline.run_index(video, opts())
    fake_stages.calls.clear()
    data = summary(pipeline.run_index(video, opts(model="8b-4bit"), force=True))
    assert fake_stages.calls == list(STAGE_NAMES)
    assert data["model"] == "8b-4bit"
    assert manifest_of(video)["models"]["vlm"]["quant"] == "nf4"


def test_from_stage_after_describe_with_a_switch_still_reruns_describe(
    fake_stages: Stages, checks: list[tuple[str, str | None]], video: Path
) -> None:
    pipeline.run_index(video, opts())
    fake_stages.calls.clear()
    pipeline.run_index(video, opts(model="8b-4bit"), from_stage="scenes")
    assert fake_stages.calls == ["describe", "scenes"]
