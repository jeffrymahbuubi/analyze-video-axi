"""Tests of the `doctor` command (U4)."""

import argparse
from pathlib import Path
from typing import Any

import pytest

from analyze_video_axi.commands import doctor
from analyze_video_axi.contracts import CliError
from analyze_video_axi.models import MODELS, OPTIONAL_MODELS, fetch_command


def _fake_model(folder: Path) -> None:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x")


def _run() -> Any:
    return doctor.run(argparse.Namespace())


def _rows(payload: Any) -> dict[str, dict[str, str]]:
    return {row["role"]: row for row in payload.data["models"]}


@pytest.fixture
def tools_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "ffmpeg_bin", lambda: "C:/ff/ffmpeg.exe")
    monkeypatch.setattr(doctor, "ffprobe_bin", lambda: "C:/ff/ffprobe.exe")
    monkeypatch.setattr(doctor, "tool_version", lambda: "9.1-test")


def test_model_missing(tools_found: None, models_dir: Path) -> None:
    for role in ("sound", "vlm"):
        _fake_model(models_dir / MODELS[role].dirname)
    payload = _run()
    assert _rows(payload)["asr"]["status"] == "missing"
    assert _rows(payload)["sound"]["status"] == "present"
    assert _rows(payload)["vlm"]["status"] == "present"
    assert payload.help == [fetch_command("asr")]
    assert f"--revision {MODELS['asr'].sha}" in payload.help[0]
    assert payload.exit_code == 1


def test_all_present_exits_zero(tools_found: None, models_dir: Path) -> None:
    for spec in MODELS.values():
        _fake_model(models_dir / spec.dirname)
    payload = _run()
    assert payload.exit_code == 0
    assert payload.help == []
    assert payload.data["ffmpeg"] == "C:/ff/ffmpeg.exe"
    assert payload.data["ffmpeg_version"] == "9.1-test"
    assert payload.data["models_root"] == str(models_dir)
    assert payload.data["device"] in ("cuda", "cpu")


def test_incomplete_folder_counts_as_missing(tools_found: None, models_dir: Path) -> None:
    (models_dir / MODELS["asr"].dirname).mkdir()
    assert _rows(_run())["asr"]["status"] == "missing"


def test_ffmpeg_not_found_is_reported_not_raised(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing() -> str:
        raise CliError("ffmpeg was not found")

    monkeypatch.setattr(doctor, "ffmpeg_bin", missing)
    monkeypatch.setattr(doctor, "ffprobe_bin", missing)
    for spec in MODELS.values():
        _fake_model(models_dir / spec.dirname)
    payload = _run()
    assert payload.data["ffmpeg"] == "missing"
    assert payload.data["ffprobe"] == "missing"
    assert "ANALYZE_VIDEO_AXI_FFMPEG_DIR" in payload.help[0]
    assert payload.exit_code == 1


def test_torch_import_failure_is_reported_not_raised(
    tools_found: None, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(name: str) -> Any:
        raise ImportError(f"no module {name}")

    monkeypatch.setattr(doctor.importlib, "import_module", broken)
    for spec in MODELS.values():
        _fake_model(models_dir / spec.dirname)
    payload = _run()
    assert payload.data["device"] == "cpu"
    assert "not importable" in payload.data["torch"]
    assert payload.exit_code == 0


def _quant_version(monkeypatch: pytest.MonkeyPatch, version: str | None) -> None:
    """Make `bitsandbytes` look installed in `version`, or not installed (`None`)."""

    def fake(name: str) -> str:
        assert name == "bitsandbytes"
        if version is None:
            raise doctor.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(doctor.metadata, "version", fake)


def test_optional_model_absent_is_listed_and_does_not_fail(
    tools_found: None, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for spec in MODELS.values():
        _fake_model(models_dir / spec.dirname)
    _quant_version(monkeypatch, None)
    payload = _run()
    row = _rows(payload)["vlm-8b"]
    assert row["status"] == "absent"
    assert row["needed_for"] == "index --model 8b-4bit"
    assert row["path"] == str(models_dir / OPTIONAL_MODELS["vlm-8b"].dirname)
    assert payload.data["bitsandbytes"] == "not installed"
    assert payload.exit_code == 0
    assert payload.help == []


def test_optional_model_present_shows_the_package_version(
    tools_found: None, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for spec in [*MODELS.values(), *OPTIONAL_MODELS.values()]:
        _fake_model(models_dir / spec.dirname)
    _quant_version(monkeypatch, "0.49.2")
    payload = _run()
    assert _rows(payload)["vlm-8b"]["status"] == "present"
    assert payload.data["bitsandbytes"] == "0.49.2"
    assert payload.exit_code == 0
    assert payload.help == []


def test_required_model_missing_still_fails_with_only_its_fetch_command(
    tools_found: None, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for role in ("sound", "vlm"):
        _fake_model(models_dir / MODELS[role].dirname)
    _fake_model(models_dir / OPTIONAL_MODELS["vlm-8b"].dirname)
    _quant_version(monkeypatch, "0.49.2")
    payload = _run()
    assert _rows(payload)["vlm-8b"]["status"] == "present"
    assert _rows(payload)["asr"]["status"] == "missing"
    assert payload.help == [fetch_command("asr")]
    assert payload.exit_code == 1


def test_missing_optional_model_adds_no_help_line_next_to_a_required_one(
    tools_found: None, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _quant_version(monkeypatch, None)
    payload = _run()
    assert payload.help == [fetch_command(role) for role in MODELS]
    assert _rows(payload)["vlm-8b"]["status"] == "absent"


def test_rows_have_one_shape_and_the_package_key_follows_torch(
    tools_found: None, models_dir: Path
) -> None:
    payload = _run()
    assert all(
        set(row) == {"role", "status", "needed_for", "path"} for row in payload.data["models"]
    )
    assert [row["needed_for"] for row in payload.data["models"]] == [
        "index",
        "index",
        "index",
        "index --model 8b-4bit",
    ]
    keys = list(payload.data)
    assert keys.index("bitsandbytes") == keys.index("torch") + 1


def test_command_module_contract() -> None:
    parser = argparse.ArgumentParser()
    doctor.configure(parser)
    assert isinstance(doctor.SUMMARY, str)
    assert parser.parse_args([]) == argparse.Namespace()
