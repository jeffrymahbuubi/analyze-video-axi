"""The bench passes the description model to `index`, records it, and describes with its prompt."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import analyze_video_axi.bench.__main__ as bench_main
from analyze_video_axi import backends, models
from analyze_video_axi.backends.torch import runtime
from analyze_video_axi.bench import faith, faithrun, faithset, make_judge_sheet, render_report
from analyze_video_axi.contracts import Job, read_json, write_json
from analyze_video_axi.store import job_id_for
from helpers import FakeVlm, make_job

DEFAULT_SHA = "0a71c8d6dba3"  # `faith.prompt_sha()` of the p2c prompts, unchanged since ADR 0004
ID_60 = "3fa9c1d2-00060000"
ID_120 = "3fa9c1d2-00120000"  # the active frame: described with its strip frames


def indexed_video(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Job, list[list[str]]]:
    """A video file, its synthetic job, and the commands a fake `_cli` records."""
    video = tmp_path / "workshop.mp4"
    video.write_bytes(b"not really a video")
    job = make_job(home, job_id=job_id_for(video))
    commands: list[list[str]] = []

    def fake_cli(args: Sequence[str], *, timeout: int) -> str:
        commands.append(list(args))
        return ""

    monkeypatch.setattr(bench_main, "_cli", fake_cli)
    return video, job, commands


def run_bench_main(video: Path, out_root: Path, *extra: str) -> int:
    argv = ["run", str(video), "--label", "T", "--out-root", str(out_root), "--skip-lookups"]
    return bench_main.main([*argv, *extra])


# --- bench run --model ---------------------------------------------------------------------------


def test_index_video_passes_the_model_only_when_given(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video, _, commands = indexed_video(home, tmp_path, monkeypatch)
    bench_main.index_video(video)
    bench_main.index_video(video, "8b-4bit")
    assert commands == [
        ["index", str(video)],
        ["index", str(video), "--model", "8b-4bit"],
    ]


def test_run_with_model_indexes_with_it_and_records_the_job_model(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video, job, commands = indexed_video(home, tmp_path, monkeypatch)
    manifest = job.manifest()
    manifest["options"]["model"] = "8b-4bit"
    job.save_manifest(manifest)
    out_root = tmp_path / "bench"
    assert run_bench_main(video, out_root, "--model", "8b-4bit") == 0
    assert commands == [["index", str(video), "--model", "8b-4bit"]]
    directory = out_root / f"T-{job.id}"
    results = read_json(directory / "results.json")
    assert results["model"] == "8b-4bit"
    assert "Description model: 8b-4bit." in (directory / "report.md").read_text(encoding="utf-8")


def test_run_without_model_keeps_the_plain_index_command_and_reads_an_old_job_as_4b(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video, job, commands = indexed_video(home, tmp_path, monkeypatch)
    out_root = tmp_path / "bench"
    assert run_bench_main(video, out_root) == 0
    assert commands == [["index", str(video)]]
    results = read_json(out_root / f"T-{job.id}" / "results.json")
    assert results["model"] == "4b"
    assert "Description model: 4b." in render_report(results)


def test_run_rejects_an_unknown_model_before_indexing(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video, _, commands = indexed_video(home, tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as stop:
        run_bench_main(video, tmp_path / "bench", "--model", "16b")
    assert stop.value.code == 2
    assert commands == []


# --- faith describe --model ----------------------------------------------------------------------


@pytest.fixture
def built(home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    """A set with the dev frames at 60 s and 120 s of the synthetic job."""
    job = make_job(home)
    sheet = make_judge_sheet(job, 8, 0)
    sheet["items"] = [i for i in sheet["items"] if i["ms"] in (60_000, 120_000)]
    write_json(tmp_path / "judge.json", sheet)
    set_dir = tmp_path / "faith-set"
    args = ["add", str(set_dir), "--job", job.id, "--split", "dev"]
    assert faith.main([*args, "--sheet", str(tmp_path / "judge.json")]) == 0
    capsys.readouterr()
    return set_dir


def fake_vlm(monkeypatch: pytest.MonkeyPatch) -> FakeVlm:
    """CUDA, the 4-bit package and the 8B folder are assumed; the model is a fake."""
    vlm = FakeVlm([json.dumps({"kind": "code", "title": "T", "description": "D", "motion": "m"})])
    monkeypatch.setattr(runtime, "pick_device", lambda requested="": "cuda")
    monkeypatch.setattr(models, "quant_installed", lambda: True)
    monkeypatch.setattr(models, "require_vlm", lambda name="", device="": Path("unused"))
    monkeypatch.setattr(backends, "get_vlm", lambda device="", model="4b": vlm)
    return vlm


def describe(set_dir: Path, run: str, *extra: str) -> dict[str, Any]:
    args = ["describe", str(set_dir), "--run", run, "--device", "cuda", "--batch", "4", *extra]
    assert faith.main(args) == 0
    return faithset.load_answers(set_dir, run)


def test_describe_8b_sends_the_p3_prompt_to_items_with_later_frames_and_stores_its_sha(
    built: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vlm = fake_vlm(monkeypatch)
    doc = describe(built, "e1", "--model", "8b-4bit")
    interval = [p for p in vlm.prompts if "later" in p and "never empty" in p]
    assert len(interval) == 1  # the 120 s item; the 60 s item is described with one image
    assert all("never empty" not in p for p in vlm.prompts if p not in interval)
    assert doc["prompt_sha"] == faith.prompt_sha("p3")
    assert doc["prompt_sha"] != DEFAULT_SHA
    assert doc["model"]["quant"] == "nf4"


def test_describe_default_model_keeps_the_p2c_prompt_and_its_sha(
    built: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vlm = fake_vlm(monkeypatch)
    doc = describe(built, "d1")
    assert faith.prompt_sha() == DEFAULT_SHA
    assert doc["prompt_sha"] == DEFAULT_SHA
    assert all("never empty" not in p for p in vlm.prompts)
    assert len(vlm.prompts) == 2


def test_describe_8b_on_the_cpu_is_refused_before_any_image_work(
    built: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["describe", str(built), "--run", "c1", "--device", "cpu", "--model", "8b-4bit"]
    code = faith.main(args)
    assert code == 2
    assert "CUDA" in capsys.readouterr().err
    assert not faithset.answers_file(built, "c1").exists()


def test_faithrun_names_and_records_come_from_the_model_registry() -> None:
    assert faithrun.MODEL_CHOICES == (faithrun.MODEL_4B, faithrun.MODEL_8B_4BIT)
    assert faithrun.model_record("8b-4bit") == dict(models.vlm_pin("8b-4bit"))
    assert faithrun.model_record("4b")["quant"] is None
