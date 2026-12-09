"""Backend protocols and lazy factories.

Stages call `backends.get_asr(...)` through this module, so tests monkeypatch the factories.
Importing this module never imports torch or transformers; the factories import the torch backend.
A future MLX backend adds `backends/mlx/` and a branch in the three `get_*` functions.
"""

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

from analyze_video_axi.contracts import Segment
from analyze_video_axi.models import VLM_DEFAULT, require_model, require_vlm, spec_of, vlm_choice


class AsrBackend(Protocol):
    def transcribe(self, wav: Path) -> list[Segment]: ...  # ms relative to the start of this wav

    def close(self) -> None: ...


class SoundBackend(Protocol):
    def classify(
        self, wav: Path, *, window_s: float, top_k: int
    ) -> list[list[tuple[str, float]]]: ...  # one (label, score) list per window, in order

    def close(self) -> None: ...


VlmRequest = tuple[str, Sequence[Path]]  # (prompt, images); images may be empty


class VlmBackend(Protocol):
    def generate(
        self, prompt: str, images: Sequence[Path] = (), *, max_new_tokens: int = 384
    ) -> str: ...

    def generate_batch(
        self, requests: Sequence[VlmRequest], *, max_new_tokens: int = 384
    ) -> list[str]: ...  # one answer per request, same order, same length

    def close(self) -> None: ...


def get_asr(device: str) -> AsrBackend:
    model = require_model("asr")  # fail with the fetch command before any heavy import
    module = importlib.import_module("analyze_video_axi.backends.torch.asr")
    return cast(AsrBackend, module.TorchAsr(model, device))


def get_sound(device: str) -> SoundBackend:
    model = require_model("sound")
    module = importlib.import_module("analyze_video_axi.backends.torch.sound")
    return cast(SoundBackend, module.TorchSound(model, device))


def get_vlm(device: str, model: str = VLM_DEFAULT) -> VlmBackend:
    choice = vlm_choice(model)
    folder = require_vlm(model)  # fail with the fix before any heavy import
    module = importlib.import_module("analyze_video_axi.backends.torch.vlm")
    backend = module.TorchVlm(
        folder, device, four_bit=choice.quant is not None, revision=spec_of(choice.role).sha
    )
    return cast(VlmBackend, backend)
