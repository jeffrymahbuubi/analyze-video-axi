"""The Qwen3-VL backend: out-of-memory halving on CPU, batching on the real model.

The loop guard has its own file, `tests/test_loop_guard.py`.
"""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from analyze_video_axi.backends import VlmRequest
from analyze_video_axi.backends.torch import vlm
from analyze_video_axi.contracts import CliError

# ---- out-of-memory splitting ---------------------------------------------------------------


def _bare_vlm() -> vlm.TorchVlm:
    """A `TorchVlm` without a model: only the batching logic is used."""
    backend = vlm.TorchVlm.__new__(vlm.TorchVlm)
    return backend


def _requests(count: int) -> list[VlmRequest]:
    return [(f"prompt {i}", ()) for i in range(count)]


def _oom_above(limit: int, sizes: list[int], budget: list[int] | None = None) -> Any:
    """A fake `_generate_chunk`: out of memory above `limit` requests (at most `budget` times)."""
    import torch

    def chunk(self: vlm.TorchVlm, requests: Sequence[VlmRequest], max_new_tokens: int) -> list[str]:
        sizes.append(len(requests))
        if len(requests) > limit and (budget is None or budget[0] > 0):
            if budget is not None:
                budget[0] -= 1
            raise torch.cuda.OutOfMemoryError("fake")
        return [f"answer {prompt}" for prompt, _ in requests]

    return chunk


def test_one_out_of_memory_splits_only_that_batch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sizes: list[int] = []
    monkeypatch.setattr(vlm.TorchVlm, "_generate_chunk", _oom_above(4, sizes, budget=[1]))
    backend = _bare_vlm()
    answers = backend.generate_batch(_requests(8))
    assert answers == [f"answer prompt {i}" for i in range(8)]
    assert sizes == [8, 4, 4]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [
        "[vlm] out of GPU memory with 8 requests; retrying this batch as 4 + 4"
    ]
    # nothing is remembered: the next call of 8 is one chunk again
    sizes.clear()
    assert backend.generate_batch(_requests(8)) == [f"answer prompt {i}" for i in range(8)]
    assert sizes == [8]
    assert capsys.readouterr().err == ""


def test_a_half_that_does_not_fit_is_split_again_and_the_order_is_kept(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sizes: list[int] = []
    monkeypatch.setattr(vlm.TorchVlm, "_generate_chunk", _oom_above(2, sizes))
    answers = _bare_vlm().generate_batch(_requests(8))
    assert answers == [f"answer prompt {i}" for i in range(8)]
    assert sizes == [8, 4, 2, 2, 4, 2, 2]  # each half of 4 failed and was split into 2 + 2
    assert capsys.readouterr().err.splitlines() == [
        "[vlm] out of GPU memory with 8 requests; retrying this batch as 4 + 4",
        "[vlm] out of GPU memory with 4 requests; retrying this batch as 2 + 2",
        "[vlm] out of GPU memory with 4 requests; retrying this batch as 2 + 2",
    ]


def test_an_odd_batch_is_split_into_unequal_halves(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sizes: list[int] = []
    monkeypatch.setattr(vlm.TorchVlm, "_generate_chunk", _oom_above(4, sizes))
    answers = _bare_vlm().generate_batch(_requests(7))
    assert answers == [f"answer prompt {i}" for i in range(7)]
    assert sizes == [7, 3, 4]
    assert capsys.readouterr().err.splitlines() == [
        "[vlm] out of GPU memory with 7 requests; retrying this batch as 3 + 4"
    ]


def test_release_runs_before_each_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    sizes: list[int] = []
    inner = _oom_above(4, sizes, budget=[1])

    def chunk(self: vlm.TorchVlm, requests: Sequence[VlmRequest], max_new_tokens: int) -> list[str]:
        events.append(f"chunk {len(requests)}")
        return inner(self, requests, max_new_tokens)

    monkeypatch.setattr(vlm.TorchVlm, "_generate_chunk", chunk)
    monkeypatch.setattr(vlm, "release", lambda: events.append("release"))
    _bare_vlm().generate_batch(_requests(8))
    assert events == ["chunk 8", "release", "chunk 4", "chunk 4"]


def test_out_of_memory_on_a_single_request_raises_cli_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import torch

    def chunk(self: vlm.TorchVlm, requests: Sequence[VlmRequest], max_new_tokens: int) -> list[str]:
        raise torch.cuda.OutOfMemoryError("fake")

    monkeypatch.setattr(vlm.TorchVlm, "_generate_chunk", chunk)
    with pytest.raises(CliError, match="out of GPU memory"):
        _bare_vlm().generate_batch(_requests(1))
    assert "[vlm]" not in capsys.readouterr().err  # nothing was halved


def test_empty_batch_returns_empty_list_without_a_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def chunk(self: vlm.TorchVlm, requests: Sequence[VlmRequest], max_new_tokens: int) -> list[str]:
        raise AssertionError("no model call expected")

    monkeypatch.setattr(vlm.TorchVlm, "_generate_chunk", chunk)
    assert _bare_vlm().generate_batch([]) == []


def test_generate_is_a_batch_of_one(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[VlmRequest]] = []

    def chunk(self: vlm.TorchVlm, requests: Sequence[VlmRequest], max_new_tokens: int) -> list[str]:
        seen.append(list(requests))
        return ["only"]

    monkeypatch.setattr(vlm.TorchVlm, "_generate_chunk", chunk)
    assert _bare_vlm().generate("hello", [Path("a.jpg")]) == "only"
    assert seen == [[("hello", [Path("a.jpg")])]]


# ---- loading (stubbed `from_pretrained`) --------------------------------------------------


class _StubModel:
    """Stands in for the loaded model; `.to()` must not be called on a 4-bit model."""

    device = "cuda:0"

    def __init__(self) -> None:
        self.moved_to: list[str] = []
        self.evaluated = False

    def to(self, device: str) -> "_StubModel":
        self.moved_to.append(device)
        return self

    def eval(self) -> "_StubModel":
        self.evaluated = True
        return self


class _StubTokenizer:
    pad_token_id = 0
    padding_side = "right"


class _StubProcessor:
    tokenizer = _StubTokenizer()


def _stub_load(monkeypatch: pytest.MonkeyPatch, device: str) -> dict[str, Any]:
    """Replace the model, processor and GPU calls of `TorchVlm.__init__`; returns what they saw."""
    import torch
    import transformers

    seen: dict[str, Any] = {"model": _StubModel(), "processor_kwargs": []}

    def load_model(path: str, **kwargs: Any) -> _StubModel:
        seen["path"], seen["kwargs"] = path, kwargs
        return seen["model"]

    def load_processor(path: str, **kwargs: Any) -> _StubProcessor:
        seen["processor_kwargs"].append(kwargs)
        return _StubProcessor()

    def pick_device(requested: str) -> str:
        return device

    monkeypatch.setattr(vlm, "pick_device", pick_device)
    monkeypatch.setattr(vlm, "apply_vram_cap", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(transformers.Qwen3VLForConditionalGeneration, "from_pretrained", load_model)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", load_processor)
    return seen


def test_four_bit_passes_the_nf4_config_and_a_device_map_and_never_calls_to(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import torch

    seen = _stub_load(monkeypatch, "cuda")
    backend = vlm.TorchVlm(tmp_path, "cuda", four_bit=True)
    kwargs = seen["kwargs"]
    config = kwargs["quantization_config"]
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_compute_dtype == torch.bfloat16
    assert config.llm_int8_skip_modules == ["model.visual", "lm_head"]
    assert kwargs["device_map"] == {"": 0}
    assert kwargs["dtype"] == torch.bfloat16
    assert kwargs["use_safetensors"] is True
    assert kwargs["trust_remote_code"] is False
    assert kwargs["local_files_only"] is True
    assert "revision" not in kwargs  # the 4B revision does not belong to this folder
    assert seen["path"] == str(tmp_path)
    assert seen["model"].moved_to == []
    assert seen["model"].evaluated
    assert backend.processor.tokenizer.padding_side == "left"


def test_four_bit_on_the_cpu_is_a_cli_error_before_anything_loads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _stub_load(monkeypatch, "cpu")
    with pytest.raises(CliError, match=r"4-bit.*CUDA"):
        vlm.TorchVlm(tmp_path, "cpu", four_bit=True)
    assert "kwargs" not in seen
    assert seen["processor_kwargs"] == []


def test_the_default_load_is_unchanged_pinned_revision_moved_with_to(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from analyze_video_axi.models import MODELS

    seen = _stub_load(monkeypatch, "cuda")
    vlm.TorchVlm(tmp_path, "cuda")
    kwargs = seen["kwargs"]
    assert "quantization_config" not in kwargs
    assert "device_map" not in kwargs
    assert kwargs["revision"] == MODELS["vlm"].sha
    assert seen["model"].moved_to == ["cuda"]


# ---- real model ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_real_model_batches_images_and_text(tmp_path: Path) -> None:
    """Needs `ANALYZE_VIDEO_AXI_MODELS` (real weights) and `ANALYZE_VIDEO_AXI_SLICE` (the slice)."""
    from analyze_video_axi import backends
    from analyze_video_axi.media.ffmpeg import ffmpeg_bin, run_tool
    from analyze_video_axi.models import require_model
    from analyze_video_axi.stages import describe

    slice_path = Path(os.environ.get("ANALYZE_VIDEO_AXI_SLICE", ""))
    if not slice_path.is_file():
        pytest.skip("set ANALYZE_VIDEO_AXI_SLICE to the benchmark slice")
    try:
        require_model("vlm")
    except CliError as exc:
        pytest.skip(exc.message)

    def grab(seconds: float, out: Path) -> Path:
        cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-ss", str(seconds)]
        cmd.extend(["-i", str(slice_path), "-frames:v", "1", "-vf", "scale=1280:-2", str(out)])
        run_tool(cmd, timeout=60)
        return out

    slide = grab(1, tmp_path / "slide.jpg")
    code = grab(41, tmp_path / "code.jpg")
    prompt = describe._PROMPT_KEYFRAME  # pyright: ignore[reportPrivateUsage]
    requests: list[VlmRequest] = [
        (prompt, [slide]),
        ("Reply with the single word: ready", []),
        (prompt, [code]),
    ]

    backend = backends.get_vlm("auto")
    try:
        import torch

        if torch.cuda.is_available():  # the cap is set when the model loads on a GPU
            assert torch.cuda.get_per_process_memory_fraction() < 1.0
        answers = backend.generate_batch(requests, max_new_tokens=describe.MAX_NEW_TOKENS)
        for answer in answers:
            print(ascii(answer[:200]))
        assert len(answers) == 3
        assert all(answer.strip() for answer in answers)
        assert "ready" in answers[1].lower()
        batched = [describe.parse_description(answers[0]), describe.parse_description(answers[2])]
        alone = [
            describe.parse_description(
                backend.generate(prompt, [path], max_new_tokens=describe.MAX_NEW_TOKENS)
            )
            for path in (slide, code)
        ]
        assert all(item is not None for item in batched + alone)
        for together, single in zip(batched, alone, strict=True):
            assert together is not None and single is not None
            assert together["kind"] == single["kind"]
        assert backend.generate_batch([]) == []
    finally:
        backend.close()


@pytest.mark.gpu
def test_real_8b_model_in_4bit_answers_one_image(tmp_path: Path) -> None:
    """Needs the 8B folder under `ANALYZE_VIDEO_AXI_MODELS`, bitsandbytes and a CUDA GPU."""
    import torch
    from PIL import Image, ImageDraw

    from analyze_video_axi import backends, models

    if not torch.cuda.is_available():
        pytest.skip("4-bit loading needs a CUDA GPU")
    try:
        models.require_vlm("8b-4bit", "cuda")
    except CliError as exc:
        pytest.skip(exc.message)
    image = tmp_path / "text.png"
    picture = Image.new("RGB", (640, 360), "white")
    ImageDraw.Draw(picture).text((40, 160), "HELLO 4BIT", fill="black")
    picture.save(image)

    backend = backends.get_vlm("cuda", model="8b-4bit")
    try:
        answer = backend.generate(
            "Describe this image in one sentence.", [image], max_new_tokens=64
        )
        assert answer.strip()
        assert backend.generate_batch([]) == []
    finally:
        backend.close()
