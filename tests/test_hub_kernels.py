"""Hub kernels stay off: the env switch and `use_kernels=False` on every model load (stubbed)."""

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

from analyze_video_axi.backends.torch import asr, sound, vlm


class _StubModel:
    """Stands in for any loaded model."""

    device = "cpu"

    def to(self, device: str) -> "_StubModel":
        return self

    def eval(self) -> "_StubModel":
        return self


class _StubTokenizer:
    pad_token_id = 0
    padding_side = "right"


class _StubProcessor:
    tokenizer = _StubTokenizer()
    feature_extractor = object()


def _stub_pipeline(*args: Any, **kwargs: Any) -> object:
    return object()


def _stub_processor(path: Any, **kwargs: Any) -> _StubProcessor:
    return _StubProcessor()


def _stub_extractor(path: Any, **kwargs: Any) -> object:
    return object()


def _record_model_load(monkeypatch: pytest.MonkeyPatch, cls: type) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def load(path: Any, **kwargs: Any) -> _StubModel:
        seen["kwargs"] = kwargs
        return _StubModel()

    monkeypatch.setattr(cls, "from_pretrained", load)
    return seen


def test_importing_the_torch_package_turns_hub_kernels_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    import analyze_video_axi.backends.torch as torch_package

    monkeypatch.setenv("USE_HUB_KERNELS", "YES")
    importlib.reload(torch_package)
    assert os.environ["USE_HUB_KERNELS"] == "NO"


def test_asr_model_load_passes_use_kernels_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import transformers

    seen = _record_model_load(monkeypatch, transformers.AutoModelForSpeechSeq2Seq)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", _stub_processor)
    # `import transformers` can bind another module object than the one `from transformers import`
    # reads (the package swaps itself in `sys.modules`), so patch the latter.
    monkeypatch.setattr(sys.modules["transformers"], "pipeline", _stub_pipeline)
    asr.TorchAsr(tmp_path, "cpu")
    assert seen["kwargs"]["use_kernels"] is False


def test_sound_model_load_passes_use_kernels_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import transformers

    seen = _record_model_load(monkeypatch, transformers.ASTForAudioClassification)
    monkeypatch.setattr(transformers.ASTFeatureExtractor, "from_pretrained", _stub_extractor)
    sound.TorchSound(tmp_path, "cpu")
    assert seen["kwargs"]["use_kernels"] is False


@pytest.mark.parametrize("four_bit", [False, True])
def test_vlm_model_load_passes_use_kernels_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, four_bit: bool
) -> None:
    import torch
    import transformers

    seen = _record_model_load(monkeypatch, transformers.Qwen3VLForConditionalGeneration)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", _stub_processor)
    device = "cuda" if four_bit else "cpu"

    def pick_device(requested: str) -> str:
        return device

    monkeypatch.setattr(vlm, "pick_device", pick_device)
    monkeypatch.setattr(vlm, "apply_vram_cap", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    vlm.TorchVlm(tmp_path, device, four_bit=four_bit)
    assert seen["kwargs"]["use_kernels"] is False
