# pyright: basic
"""Device choice and GPU memory helpers. `torch` is imported only when a function needs it."""

import gc
import os
import sys

from analyze_video_axi.contracts import CliError

_MIB = 1024 * 1024
VRAM_MARGIN_MB = 1024  # left to what the allocator cap cannot see: CUDA context, desktop, others
VRAM_CAP_ENV = "ANALYZE_VIDEO_AXI_VRAM_CAP_MB"
_VRAM_CAP_MIN_MB = 1024


def pick_device(requested: str) -> str:
    """'auto' | 'cuda' | 'cpu' -> 'cuda' | 'cpu'; forcing cuda without a GPU is a `CliError`."""
    if requested == "cpu":
        return "cpu"
    if requested not in ("auto", "cuda"):
        raise CliError(
            f"unknown device {requested!r}: use auto, cuda or cpu",
            help=["Run `analyze-video-axi index --help` for the valid flags"],
            code=2,
        )
    try:
        import torch

        available = bool(torch.cuda.is_available())
    except Exception as exc:
        if requested == "cuda":
            raise CliError(
                f"--device cuda was requested but torch failed to load: {exc}",
                help=["Run `analyze-video-axi doctor` to check the device"],
            ) from exc
        return "cpu"
    if available:
        return "cuda"
    if requested == "cuda":
        raise CliError(
            "--device cuda was requested but no CUDA GPU is available",
            help=[
                "Run `analyze-video-axi doctor` to check the device",
                "Run the command again with `--device cpu` (slow) or `--device auto`",
            ],
        )
    return "cpu"


def release() -> None:
    """Free Python garbage and cached GPU memory (a no-op for torch when it was never imported)."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def vram_peak_mb() -> int | None:
    """Peak GPU memory allocated by this process in MiB, or None without a GPU or torch."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated() / _MIB)


def vram_cap_mb(total_mb: int, value: str | None) -> int | None:
    """The GPU memory cap in MiB, or None for no cap. Pure: no torch, no environment access.

    None or "" -> the card's total minus `VRAM_MARGIN_MB` (never below half the total);
    "0" -> None; digits of at least 1024 -> that value, at most the total; else `CliError`.
    """
    text = (value or "").strip()
    if not text:
        return max(total_mb - VRAM_MARGIN_MB, total_mb // 2)
    if text.isascii() and text.isdigit():
        number = int(text)
        if number == 0:
            return None
        if number >= _VRAM_CAP_MIN_MB:
            return min(number, total_mb)
    raise CliError(
        f"{VRAM_CAP_ENV}={value!r} is not valid: use 0 or a whole number of MiB from 1024",
        help=[f"Set {VRAM_CAP_ENV} to 0 (no limit) or to a number of MiB from 1024, or unset it"],
        code=2,
    )


def apply_vram_cap() -> int | None:
    """Limit this process to `vram_cap_mb` of the current CUDA device; returns the cap in MiB.

    Returns None when there is no GPU or the cap is off (`0` also lifts a cap set earlier in this
    process). Safe to call more than once.
    """
    import torch

    if not torch.cuda.is_available():
        return None
    total = int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
    cap = vram_cap_mb(total // _MIB, os.environ.get(VRAM_CAP_ENV))
    if cap is None:
        torch.cuda.set_per_process_memory_fraction(1.0)
        return None
    torch.cuda.set_per_process_memory_fraction(min(1.0, float(cap * _MIB) / float(total)))
    return cap
