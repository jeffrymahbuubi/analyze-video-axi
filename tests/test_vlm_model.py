"""`backends.get_vlm(device, model=...)` and `TorchVlm(revision=...)` (no GPU, no model load)."""

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from analyze_video_axi import backends, models
from analyze_video_axi.backends.torch import vlm
from analyze_video_axi.contracts import CliError
from analyze_video_axi.models import MODELS, OPTIONAL_MODELS

_VLM_MODULE = "analyze_video_axi.backends.torch.vlm"


def _fake_model(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x")
    return folder


class _Recorder:
    """Stands in for `TorchVlm`: records how `get_vlm` called it."""

    calls: list[tuple[Path, str, dict[str, Any]]]

    def __init__(self) -> None:
        self.calls = []

    def __call__(self, folder: Path, device: str, **kwargs: Any) -> str:
        self.calls.append((folder, device, kwargs))
        return "backend"


@pytest.fixture
def torch_vlm(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    """A fake `backends.torch.vlm` module, so `get_vlm` never imports torch."""
    recorder = _Recorder()
    module = ModuleType(_VLM_MODULE)
    module.TorchVlm = recorder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, _VLM_MODULE, module)
    return recorder


def test_get_vlm_8b_loads_the_8b_folder_in_4bit_with_its_pin(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch, torch_vlm: _Recorder
) -> None:
    monkeypatch.setattr(models, "quant_installed", lambda: True)
    folder = _fake_model(models_dir / OPTIONAL_MODELS["vlm-8b"].dirname)
    assert backends.get_vlm("cuda", model="8b-4bit") == "backend"
    assert torch_vlm.calls == [
        (folder, "cuda", {"four_bit": True, "revision": OPTIONAL_MODELS["vlm-8b"].sha})
    ]
    assert OPTIONAL_MODELS["vlm-8b"].sha == "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"


def test_get_vlm_default_loads_the_4b_folder_in_bf16_with_its_pin(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch, torch_vlm: _Recorder
) -> None:
    monkeypatch.setattr(models, "quant_installed", lambda: False)  # the default never needs it
    folder = _fake_model(models_dir / MODELS["vlm"].dirname)
    backends.get_vlm("cpu")
    backends.get_vlm("cpu", model="4b")
    expected = (folder, "cpu", {"four_bit": False, "revision": MODELS["vlm"].sha})
    assert torch_vlm.calls == [expected, expected]
    assert MODELS["vlm"].sha == "ebb281ec70b05090aa6165b016eac8ec08e71b17"


def test_get_vlm_without_the_package_fails_before_the_torch_backend_is_imported(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "quant_installed", lambda: False)
    _fake_model(models_dir / OPTIONAL_MODELS["vlm-8b"].dirname)
    monkeypatch.delitem(sys.modules, _VLM_MODULE, raising=False)
    with pytest.raises(CliError, match="bitsandbytes"):
        backends.get_vlm("cuda", model="8b-4bit")
    assert _VLM_MODULE not in sys.modules


def test_get_vlm_with_the_8b_folder_missing_names_the_fetch_command(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch, torch_vlm: _Recorder
) -> None:
    monkeypatch.setattr(models, "quant_installed", lambda: True)
    with pytest.raises(CliError) as info:
        backends.get_vlm("cuda", model="8b-4bit")
    assert info.value.help == [models.fetch_command("vlm-8b")]
    assert torch_vlm.calls == []


def test_get_vlm_unknown_model_is_a_usage_error_before_any_load(
    models_dir: Path, torch_vlm: _Recorder
) -> None:
    with pytest.raises(CliError) as info:
        backends.get_vlm("cuda", model="16b")
    assert info.value.code == 2
    assert torch_vlm.calls == []


# ---- TorchVlm passes `revision` to both loads (stubbed `from_pretrained`) -------------------


class _StubModel:
    device = "cuda:0"

    def to(self, device: str) -> "_StubModel":
        return self

    def eval(self) -> "_StubModel":
        return self


class _StubTokenizer:
    pad_token_id = 0
    padding_side = "right"


class _StubProcessor:
    tokenizer = _StubTokenizer()


def _stub_load(monkeypatch: pytest.MonkeyPatch, device: str) -> dict[str, Any]:
    """Replace the two `from_pretrained` calls and the GPU calls; returns the kwargs they saw."""
    import torch
    import transformers

    seen: dict[str, Any] = {}

    def load_model(path: str, **kwargs: Any) -> _StubModel:
        seen["model_kwargs"] = kwargs
        return _StubModel()

    def load_processor(path: str, **kwargs: Any) -> _StubProcessor:
        seen["processor_kwargs"] = kwargs
        return _StubProcessor()

    def pick_device(requested: str) -> str:
        return device

    monkeypatch.setattr(vlm, "pick_device", pick_device)
    monkeypatch.setattr(vlm, "apply_vram_cap", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(transformers.Qwen3VLForConditionalGeneration, "from_pretrained", load_model)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", load_processor)
    return seen


def test_four_bit_load_passes_the_given_revision_to_both_loads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _stub_load(monkeypatch, "cuda")
    vlm.TorchVlm(tmp_path, "cuda", four_bit=True, revision="x")
    assert seen["model_kwargs"]["revision"] == "x"
    assert seen["processor_kwargs"]["revision"] == "x"


def test_a_plain_load_with_a_given_revision_uses_it_instead_of_the_4b_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _stub_load(monkeypatch, "cuda")
    vlm.TorchVlm(tmp_path, "cuda", revision="y")
    assert seen["model_kwargs"]["revision"] == "y"
    assert seen["processor_kwargs"]["revision"] == "y"


def test_without_a_revision_the_load_keeps_its_old_behaviour(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _stub_load(monkeypatch, "cuda")
    vlm.TorchVlm(tmp_path, "cuda")
    assert seen["model_kwargs"]["revision"] == MODELS["vlm"].sha
    assert seen["processor_kwargs"]["revision"] == MODELS["vlm"].sha
    vlm.TorchVlm(tmp_path, "cuda", four_bit=True)
    assert "revision" not in seen["model_kwargs"]
    assert "revision" not in seen["processor_kwargs"]
