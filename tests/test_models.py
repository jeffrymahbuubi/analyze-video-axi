"""Tests for models.py, media/ffmpeg.py, backends/ and backends/torch/runtime.py."""

import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from analyze_video_axi import backends, models
from analyze_video_axi.backends import AsrBackend, SoundBackend, VlmBackend
from analyze_video_axi.backends.torch import runtime
from analyze_video_axi.contracts import CliError, IndexOptions
from analyze_video_axi.media import ffmpeg as ff
from analyze_video_axi.models import (
    MODELS,
    OPTIONAL_MODELS,
    VLM_CHOICES,
    fetch_command,
    model_dir,
    require_model,
    require_vlm,
    vlm_choice,
    vlm_name,
    vlm_pin,
)
from helpers import FakeAsr, FakeSound, FakeVlm, make_video

# --- models ---------------------------------------------------------------------------------------


def test_pinned_models() -> None:
    assert set(MODELS) == {"asr", "sound", "vlm"}
    assert MODELS["asr"].dirname == "distil-large-v3.5"
    assert MODELS["asr"].sha == "728a7691f3ff1d3d971528d3203a6e9559165d41"
    assert MODELS["sound"].dirname == "ast-audioset"
    assert MODELS["sound"].sha == "f826b80d28226b62986cc218e5cec390b1096902"
    assert MODELS["vlm"].dirname == "Qwen3-VL-4B-Instruct"
    assert MODELS["vlm"].sha == "ebb281ec70b05090aa6165b016eac8ec08e71b17"
    assert all(len(m.sha) == 40 for m in MODELS.values())


def test_model_dir_and_fetch_command(models_dir: Path) -> None:
    assert model_dir("vlm") == models_dir / "Qwen3-VL-4B-Instruct"
    assert fetch_command("sound") == (
        "hf-safe-get MIT/ast-finetuned-audioset-10-10-0.4593"
        " --revision f826b80d28226b62986cc218e5cec390b1096902"
        f" --local-dir {models_dir / 'ast-audioset'}"
    )


def test_fetch_command_quotes_paths_with_spaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANALYZE_VIDEO_AXI_MODELS", str(tmp_path / "my models"))
    assert fetch_command("asr").endswith(
        f'--local-dir "{tmp_path / "my models" / "distil-large-v3.5"}"'
    )


def test_missing_model_error_holds_the_fetch_command(models_dir: Path) -> None:
    """Model folder missing: the error and its help line hold the full hf-safe-get command."""
    with pytest.raises(CliError) as info:
        require_model("asr")
    command = fetch_command("asr")
    assert command.startswith("hf-safe-get distil-whisper/distil-large-v3.5 --revision 728a7691")
    assert command in info.value.message
    assert info.value.help == [command]
    assert info.value.code == 1


def test_incomplete_model_folder_is_missing(models_dir: Path) -> None:
    folder = models_dir / "ast-audioset"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(CliError):  # config.json but no safetensors
        require_model("sound")
    (folder / "pytorch_model.bin").write_bytes(b"x")
    with pytest.raises(CliError):  # a pickle file is not accepted
        require_model("sound")
    (folder / "model.safetensors").write_bytes(b"x")
    assert require_model("sound") == folder


def test_unknown_role(models_dir: Path) -> None:
    with pytest.raises(CliError):
        require_model("nope")


# --- optional models and the description model choice --------------------------------------------


def _fake_model(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x")
    return folder


def test_the_required_roles_are_unchanged_and_the_8b_is_optional() -> None:
    assert set(MODELS) == {"asr", "sound", "vlm"}
    assert set(OPTIONAL_MODELS) == {"vlm-8b"}
    spec = OPTIONAL_MODELS["vlm-8b"]
    assert spec.repo == "Qwen/Qwen3-VL-8B-Instruct"
    assert spec.sha == "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    assert spec.dirname == "Qwen3-VL-8B-Instruct"
    assert models.NEEDED_FOR == {"vlm-8b": "index --model 8b-4bit"}


def test_vlm_choices() -> None:
    assert list(VLM_CHOICES) == ["4b", "8b-4bit"]
    assert (VLM_CHOICES["4b"].role, VLM_CHOICES["4b"].quant, VLM_CHOICES["4b"].prompt) == (
        "vlm",
        None,
        "p2c",
    )
    assert (
        VLM_CHOICES["8b-4bit"].role,
        VLM_CHOICES["8b-4bit"].quant,
        VLM_CHOICES["8b-4bit"].prompt,
    ) == ("vlm-8b", "nf4", "p3")
    assert vlm_choice("8b-4bit") is VLM_CHOICES["8b-4bit"]


def test_vlm_name_defaults_to_4b_for_a_manifest_without_the_field() -> None:
    base: dict[str, Any] = {
        "skip_dead_air": True,
        "max_frames": 10,
        "scene_threshold": 0.3,
        "device": "auto",
    }
    assert vlm_name(cast(IndexOptions, base)) == "4b"
    assert vlm_name(cast(IndexOptions, {**base, "model": "8b-4bit"})) == "8b-4bit"
    assert vlm_name(cast(IndexOptions, {**base, "model": "4b"})) == "4b"


def test_vlm_pin() -> None:
    assert vlm_pin("4b") == {
        "repo": "Qwen/Qwen3-VL-4B-Instruct",
        "sha": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "quant": None,
    }
    assert vlm_pin("8b-4bit") == {
        "repo": "Qwen/Qwen3-VL-8B-Instruct",
        "sha": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        "quant": "nf4",
    }


def test_the_8b_has_a_fetch_command_and_a_folder(models_dir: Path) -> None:
    assert model_dir("vlm-8b") == models_dir / "Qwen3-VL-8B-Instruct"
    assert fetch_command("vlm-8b") == (
        "hf-safe-get Qwen/Qwen3-VL-8B-Instruct"
        " --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
        f" --local-dir {models_dir / 'Qwen3-VL-8B-Instruct'}"
    )


def test_an_unknown_model_name_is_a_usage_error() -> None:
    with pytest.raises(CliError) as info:
        vlm_choice("16b")
    assert info.value.code == 2
    assert "16b" in info.value.message
    assert "4b" in info.value.message
    assert "8b-4bit" in info.value.message
    with pytest.raises(CliError) as pin_info:
        vlm_pin("16b")
    assert pin_info.value.code == 2


def test_quant_installed_follows_the_package_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def found(name: str) -> object | None:
        seen.append(name)
        return object()

    def not_found(name: str) -> object | None:
        seen.append(name)
        return None

    monkeypatch.setattr(models.importlib.util, "find_spec", found)
    assert models.quant_installed() is True
    monkeypatch.setattr(models.importlib.util, "find_spec", not_found)
    assert models.quant_installed() is False
    assert seen == ["bitsandbytes", "bitsandbytes"]


def test_require_vlm_for_the_default_model_checks_only_the_folder(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "quant_installed", lambda: False)
    with pytest.raises(CliError) as info:  # folder missing: the 4B fetch command
        require_vlm("4b", "cpu")
    assert info.value.help == [fetch_command("vlm")]
    folder = _fake_model(models_dir / MODELS["vlm"].dirname)
    assert require_vlm("4b", "cpu") == folder  # no device or package check for the BF16 model
    assert require_vlm("4b") == folder


def test_require_vlm_8b_checks_device_first(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "quant_installed", lambda: False)  # package and folder also wrong
    with pytest.raises(CliError) as info:
        require_vlm("8b-4bit", "cpu")
    assert info.value.code == 1
    assert "--model 8b-4bit" in info.value.message
    assert "4-bit" in info.value.message
    assert "CUDA" in info.value.message
    assert "CPU" in info.value.message
    assert "without `--model`" in info.value.help[0]
    assert "analyze-video-axi doctor" in info.value.help[1]


def test_require_vlm_8b_checks_the_package_before_the_folder(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "quant_installed", lambda: False)
    with pytest.raises(CliError) as info:  # folder is missing too: the package error comes first
        require_vlm("8b-4bit", "cuda")
    assert "bitsandbytes" in info.value.message
    assert "not installed" in info.value.message
    assert "--model 8b-4bit" in info.value.message
    assert "uv sync --extra 8b" in info.value.help[0]
    assert 'pip install "analyze-video-axi[8b]"' in info.value.help[0]
    assert "without `--model`" in info.value.help[1]
    assert "hf-safe-get" not in " ".join(info.value.help)


def test_require_vlm_8b_then_names_the_fetch_command(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "quant_installed", lambda: True)
    with pytest.raises(CliError) as info:
        require_vlm("8b-4bit", "cuda")
    command = fetch_command("vlm-8b")
    assert command in info.value.message
    assert info.value.help == [command]


def test_require_vlm_8b_returns_the_folder_when_everything_is_there(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "quant_installed", lambda: True)
    folder = _fake_model(models_dir / OPTIONAL_MODELS["vlm-8b"].dirname)
    assert require_vlm("8b-4bit", "cuda") == folder
    assert require_vlm("8b-4bit") == folder  # no device known: the device check is skipped


def test_require_vlm_unknown_name_is_a_usage_error(models_dir: Path) -> None:
    with pytest.raises(CliError) as info:
        require_vlm("16b", "cuda")
    assert info.value.code == 2


# --- ffmpeg ---------------------------------------------------------------------------------------


def test_missing_ffmpeg_points_to_doctor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ffmpeg is missing: a CliError that names ffmpeg and points to `doctor`."""
    monkeypatch.setenv("ANALYZE_VIDEO_AXI_FFMPEG_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    for find in (ff.ffmpeg_bin, ff.ffprobe_bin):
        with pytest.raises(CliError) as info:
            find()
        assert "ffmpeg" in info.value.message or "ffprobe" in info.value.message
        assert "analyze-video-axi doctor" in info.value.help[0]
        assert info.value.code == 1


def test_ffmpeg_dir_variable_wins_over_path(ffmpeg: str, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = Path(ffmpeg).parent
    monkeypatch.setenv("ANALYZE_VIDEO_AXI_FFMPEG_DIR", str(folder))
    assert Path(ff.ffmpeg_bin()).parent == folder
    assert Path(ff.ffprobe_bin()).parent == folder


def test_run_tool_ok_and_failure(ffmpeg: str) -> None:
    result = ff.run_tool([ffmpeg, "-version"], timeout=30)
    assert result.stdout.startswith("ffmpeg version")
    with pytest.raises(CliError) as info:
        ff.run_tool([ffmpeg, "-i", "does-not-exist.mp4"], timeout=30)
    assert "failed (exit" in info.value.message
    assert "\n" not in info.value.message  # one line, no raw output
    assert "analyze-video-axi doctor" in info.value.help[0]


def test_run_tool_cannot_start_and_timeout(tmp_path: Path) -> None:
    with pytest.raises(CliError, match="could not start"):
        ff.run_tool([str(tmp_path / "no-such-tool")], timeout=5)
    with pytest.raises(CliError, match="timed out"):
        ff.run_tool([sys.executable, "-c", "import time; time.sleep(10)"], timeout=1)


def test_run_tool_decodes_utf8(tmp_path: Path) -> None:
    code = "import sys; sys.stdout.buffer.write('h\\u00e9llo'.encode('utf-8'))"
    result = ff.run_tool([sys.executable, "-c", code], timeout=30)
    assert result.stdout == "héllo"


def test_tool_version(ffmpeg: str) -> None:
    version = ff.tool_version()
    assert version[0].isdigit() or version.startswith("N-")
    assert " " not in version


def test_make_video_is_readable_by_ffprobe(ffmpeg: str, tmp_path: Path) -> None:
    with_audio = make_video(tmp_path / "clip.mp4", seconds=12)
    without = make_video(tmp_path / "mute.mp4", seconds=6, audio=False)
    out = ff.run_tool(
        [
            ff.ffprobe_bin(), "-v", "error", "-show_entries", "stream=codec_type",
            "-of", "csv=p=0", str(with_audio),
        ],
        timeout=30,
    ).stdout.split()  # fmt: skip
    assert sorted(out) == ["audio", "video"]
    out = ff.run_tool(
        [
            ff.ffprobe_bin(), "-v", "error", "-show_entries", "stream=codec_type",
            "-of", "csv=p=0", str(without),
        ],
        timeout=30,
    ).stdout.split()  # fmt: skip
    assert out == ["video"]
    duration = ff.run_tool(
        [
            ff.ffprobe_bin(), "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", str(with_audio),
        ],
        timeout=30,
    ).stdout  # fmt: skip
    assert 11.5 < float(duration) < 12.6


# --- backends -------------------------------------------------------------------------------------


def test_importing_backends_does_not_import_torch() -> None:
    code = (
        "import sys, analyze_video_axi.backends as b\n"
        "import analyze_video_axi.backends.torch.runtime\n"
        "bad = [m for m in ('torch', 'transformers', 'PIL', 'numpy') if m in sys.modules]\n"
        "sys.exit(1 if bad else 0)"
    )
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_fakes_satisfy_the_protocols() -> None:
    asr: AsrBackend = FakeAsr([{"start_ms": 0, "end_ms": 10, "text": "hi"}])
    sound: SoundBackend = FakeSound([[("Applause", 0.5)]])
    vlm: VlmBackend = FakeVlm(["a", "b"])
    assert asr.transcribe(Path("x.wav")) == [{"start_ms": 0, "end_ms": 10, "text": "hi"}]
    assert sound.classify(Path("x.wav"), window_s=10.0, top_k=5) == [[("Applause", 0.5)]]
    assert [vlm.generate("p"), vlm.generate("p", [Path("i.jpg")]), vlm.generate("p")] == [
        "a",
        "b",
        "b",
    ]
    for backend in (asr, sound, vlm):
        backend.close()
        backend.close()
    assert (asr.close_calls, sound.close_calls, vlm.close_calls) == (2, 2, 2)  # type: ignore[attr-defined]


def test_get_backend_without_model_is_cli_error(models_dir: Path) -> None:
    for getter in (backends.get_asr, backends.get_sound, backends.get_vlm):
        with pytest.raises(CliError, match="hf-safe-get"):
            getter("cpu")


# --- runtime --------------------------------------------------------------------------------------


def test_pick_device() -> None:
    assert runtime.pick_device("cpu") == "cpu"
    assert runtime.pick_device("auto") in ("cuda", "cpu")
    with pytest.raises(CliError) as info:
        runtime.pick_device("tpu")
    assert info.value.code == 2


def test_forced_cuda_without_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runtime.pick_device("auto") == "cpu"
    with pytest.raises(CliError) as info:
        runtime.pick_device("cuda")
    assert "analyze-video-axi doctor" in info.value.help[0]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert runtime.pick_device("cuda") == "cuda"


def test_release_and_vram_peak_do_not_raise() -> None:
    runtime.release()
    peak = runtime.vram_peak_mb()
    assert peak is None or peak >= 0
