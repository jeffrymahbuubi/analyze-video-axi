# pyright: basic
"""Qwen3-VL backend: batched greedy decoding, one user message per request (images, then text).

A row whose tail repeats with a period of up to `LOOP_MAX_PERIOD` tokens is stopped on its own
(the other rows go on); the text generated so far is returned as it is. The repeated tail must
cover `LOOP_WINDOW` tokens, and for a long period two periods (three copies of the block), so a
screen that shows the same block twice is not cut.
"""

import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from analyze_video_axi.backends import VlmRequest
from analyze_video_axi.backends.torch.runtime import apply_vram_cap, pick_device, release
from analyze_video_axi.contracts import CliError
from analyze_video_axi.models import MODELS

if TYPE_CHECKING:
    from torch import Tensor

MAX_PIXELS = 1280 * 720
LOOP_WINDOW = 192  # least tokens compared; with a period of 32 this means at least 6 repetitions
LOOP_MAX_PERIOD = 256  # a block of several code lines; loops of 36 and 171 tokens were seen
FOUR_BIT_SKIP_MODULES = ("model.visual", "lm_head")  # stay in bf16 when `four_bit`

_OOM_MESSAGE = "out of GPU memory in the vision model; free the GPU or use --device cpu"


def _load_image(path: Path, max_pixels: int = MAX_PIXELS) -> Any:
    """Open an image as RGB and shrink it to at most `max_pixels` (never enlarge)."""
    from PIL import Image

    with Image.open(path) as opened:
        image = opened.convert("RGB")
    pixels = image.width * image.height
    if pixels > max_pixels:
        scale = math.sqrt(max_pixels / pixels)
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def looping(
    generated: "Tensor", window: int = LOOP_WINDOW, max_period: int = LOOP_MAX_PERIOD
) -> "Tensor":
    """Per row of `(rows, generated_len)` token ids: does the tail repeat?

    True when, for a period `p` of 1 to `max_period`, the last `need(p) = max(window, 2 * p)`
    tokens equal the `need(p)` tokens `p` earlier: at least `window` tokens of loop, and three
    copies of a long block. False while a row is shorter than `need(p) + p` for every `p`.
    All periods are checked in one comparison (one gather, no loop over `p`).
    """
    import torch

    rows, length = generated.shape
    if length == 0 or max_period < 1:
        return torch.zeros(rows, dtype=torch.bool, device=generated.device)
    device = generated.device
    periods = torch.arange(1, max_period + 1, device=device)  # (P,)
    need = torch.clamp(2 * periods, min=window)  # (P,)
    back = torch.arange(int(need.max().item()), device=device)  # positions counted from the end
    recent_at = length - 1 - back  # (J,)
    earlier_at = recent_at[None, :] - periods[:, None]  # (P, J)
    valid = earlier_at >= 0  # implies recent_at >= 0
    recent = generated[:, recent_at.clamp(min=0)]  # (rows, J)
    earlier = generated[:, earlier_at.clamp(min=0)]  # (rows, P, J)
    same = (recent[:, None, :] == earlier) & valid[None, :, :]
    run = same.to(torch.int32).cumprod(dim=2).sum(dim=2)  # matching tokens from the end
    return (run >= need[None, :]).any(dim=1)


def loop_criteria(prompt_len: int) -> Any:
    """A `StoppingCriteria` that stops the rows for which `looping` is true (prompt removed)."""
    from transformers import StoppingCriteria

    class LoopCriteria(StoppingCriteria):
        def __call__(self, input_ids: "Tensor", scores: Any = None, **kwargs: Any) -> "Tensor":
            return looping(input_ids[:, prompt_len:])

    return LoopCriteria()


def _four_bit_config() -> Any:
    """NF4 with bf16 compute; the vision tower and `lm_head` stay unquantized (accuracy)."""
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=list(FOUR_BIT_SKIP_MODULES),
    )


class TorchVlm:
    """`VlmBackend` over Qwen3-VL. Loads from a local folder only; never downloads."""

    def __init__(
        self, model_dir: Path, device: str, *, four_bit: bool = False, revision: str | None = None
    ) -> None:
        """Load from `model_dir`. `four_bit`: NF4, CUDA only. `revision`: the pin of that folder
        (default: the 4B pin for a plain load, none for a 4-bit load)."""
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = pick_device(device)
        if four_bit and self.device != "cuda":
            raise CliError(
                "4-bit loading needs a CUDA GPU; this run would use the CPU",
                help=["Use the default 4B model, or run on a machine with a GPU"],
            )
        if self.device == "cuda":
            apply_vram_cap()  # before the weights load; stays in force for the whole process
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        common: dict[str, Any] = {"trust_remote_code": False, "local_files_only": True}
        if revision is None and not four_bit:
            revision = MODELS["vlm"].sha
        if revision is not None:
            common["revision"] = revision
        self.processor: Any = AutoProcessor.from_pretrained(str(model_dir), **common)
        if self.processor.tokenizer.pad_token_id is None:
            raise CliError(
                "the VLM tokenizer has no pad token, so batched decoding cannot pad the prompts",
                help=["Run `analyze-video-axi doctor` to check the downloaded model"],
            )
        self.processor.tokenizer.padding_side = "left"
        if four_bit:
            self.model: Any = Qwen3VLForConditionalGeneration.from_pretrained(
                str(model_dir),
                dtype=dtype,
                use_safetensors=True,
                use_kernels=False,
                quantization_config=_four_bit_config(),
                device_map={"": 0},  # quantized weights go straight to the GPU; no `.to()`
                **common,
            )
        else:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                str(model_dir), dtype=dtype, use_safetensors=True, use_kernels=False, **common
            )
            self.model.to(self.device)
        self.model.eval()
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def generate(
        self, prompt: str, images: Sequence[Path] = (), *, max_new_tokens: int = 384
    ) -> str:
        return self.generate_batch([(prompt, images)], max_new_tokens=max_new_tokens)[0]

    def generate_batch(
        self, requests: Sequence[VlmRequest], *, max_new_tokens: int = 384
    ) -> list[str]:
        """One answer per request, in order.

        When the GPU runs out of memory, only this request list is split in two halves (again,
        recursively, when a half does not fit either). Nothing is remembered: the next call tries
        its full size again. One request that does not fit raises `CliError`.
        """
        import torch

        if not requests:
            return []
        try:
            return self._generate_chunk(requests, max_new_tokens)
        except torch.cuda.OutOfMemoryError as exc:
            release()
            if len(requests) == 1:
                raise CliError(
                    _OOM_MESSAGE,
                    help=[
                        "Run the command again; finished frames and scenes are kept and not redone"
                    ],
                ) from exc
            half = len(requests) // 2
            print(
                f"[vlm] out of GPU memory with {len(requests)} requests;"
                f" retrying this batch as {half} + {len(requests) - half}",
                file=sys.stderr,
                flush=True,
            )
        # outside the except block: the traceback must not keep the failed tensors alive
        first = self.generate_batch(requests[:half], max_new_tokens=max_new_tokens)
        return first + self.generate_batch(requests[half:], max_new_tokens=max_new_tokens)

    def _generate_chunk(self, requests: Sequence[VlmRequest], max_new_tokens: int) -> list[str]:
        """One `model.generate` call for all requests (may raise `torch.cuda.OutOfMemoryError`)."""
        import torch
        from transformers import StoppingCriteriaList

        conversations: list[list[dict[str, Any]]] = []
        for prompt, images in requests:
            content: list[dict[str, Any]] = [
                {"type": "image", "image": _load_image(path)} for path in images
            ]
            content.append({"type": "text", "text": prompt})
            conversations.append([{"role": "user", "content": content}])
        inputs = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        )
        inputs.pop("token_type_ids", None)
        inputs = inputs.to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                stopping_criteria=StoppingCriteriaList([loop_criteria(prompt_len)]),
            )
        texts = self.processor.batch_decode(
            output[:, prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return [str(text) for text in texts]

    def close(self) -> None:
        self.model = None
        self.processor = None
        release()
