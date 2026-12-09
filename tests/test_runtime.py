"""GPU memory cap: the pure rule, its application with a fake CUDA, and one real check."""

from typing import Any

import pytest

from analyze_video_axi.backends.torch import runtime
from analyze_video_axi.contracts import CliError

_MIB = 1024 * 1024

# ---- vram_cap_mb --------------------------------------------------------------------------


def test_default_cap_is_the_total_minus_the_margin() -> None:
    assert runtime.vram_cap_mb(16311, None) == 15287
    assert runtime.vram_cap_mb(16311, "") == 15287


def test_default_cap_never_drops_below_half_the_total() -> None:
    assert runtime.vram_cap_mb(2048, None) == 1024


def test_zero_turns_the_cap_off() -> None:
    assert runtime.vram_cap_mb(16311, "0") is None


def test_a_number_of_mib_is_the_cap() -> None:
    assert runtime.vram_cap_mb(16311, "12000") == 12000
    assert runtime.vram_cap_mb(16311, "1024") == 1024


def test_a_cap_above_the_total_is_limited_to_the_total() -> None:
    assert runtime.vram_cap_mb(16311, "99999") == 16311


@pytest.mark.parametrize("value", ["lots", "-1", "512", "1.5", "1023", " x "])
def test_an_invalid_value_is_a_usage_error(value: str) -> None:
    with pytest.raises(CliError) as caught:
        runtime.vram_cap_mb(16311, value)
    assert caught.value.code == 2
    assert runtime.VRAM_CAP_ENV in caught.value.message
    assert "1024" in caught.value.message


# ---- apply_vram_cap -----------------------------------------------------------------------


class _Props:
    def __init__(self, total_memory: int) -> None:
        self.total_memory = total_memory


def _fake_cuda(
    monkeypatch: pytest.MonkeyPatch, *, available: bool = True, total_mb: int = 16311
) -> list[Any]:
    """Replace the torch.cuda calls `apply_vram_cap` uses; returns the recorded fractions."""
    import torch

    fractions: list[Any] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def properties(device: int) -> _Props:
        return _Props(total_mb * _MIB)

    def record(fraction: float) -> None:
        fractions.append(fraction)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", record)
    return fractions


def test_apply_sets_the_default_fraction_as_a_float(monkeypatch: pytest.MonkeyPatch) -> None:
    fractions = _fake_cuda(monkeypatch)
    monkeypatch.delenv(runtime.VRAM_CAP_ENV, raising=False)
    assert runtime.apply_vram_cap() == 15287
    assert fractions == [15287 / 16311]
    assert isinstance(fractions[0], float)


def test_apply_uses_the_environment_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    fractions = _fake_cuda(monkeypatch)
    monkeypatch.setenv(runtime.VRAM_CAP_ENV, "12000")
    assert runtime.apply_vram_cap() == 12000
    assert fractions == [12000 / 16311]


def test_apply_keeps_the_fraction_at_most_one(monkeypatch: pytest.MonkeyPatch) -> None:
    fractions = _fake_cuda(monkeypatch)
    monkeypatch.setenv(runtime.VRAM_CAP_ENV, "99999")
    assert runtime.apply_vram_cap() == 16311
    assert fractions == [1.0]


def test_apply_with_zero_lifts_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    fractions = _fake_cuda(monkeypatch)
    monkeypatch.setenv(runtime.VRAM_CAP_ENV, "0")
    assert runtime.apply_vram_cap() is None
    assert fractions == [1.0]


def test_apply_without_a_gpu_sets_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    fractions = _fake_cuda(monkeypatch, available=False)
    monkeypatch.delenv(runtime.VRAM_CAP_ENV, raising=False)
    assert runtime.apply_vram_cap() is None
    assert fractions == []


def test_apply_with_an_invalid_value_is_a_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fractions = _fake_cuda(monkeypatch)
    monkeypatch.setenv(runtime.VRAM_CAP_ENV, "lots")
    with pytest.raises(CliError) as caught:
        runtime.apply_vram_cap()
    assert caught.value.code == 2
    assert fractions == []


# ---- real GPU -----------------------------------------------------------------------------


@pytest.mark.gpu
def test_a_small_cap_makes_a_large_allocation_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    monkeypatch.setenv(runtime.VRAM_CAP_ENV, "1024")
    try:
        assert runtime.apply_vram_cap() == 1024
        with pytest.raises(torch.cuda.OutOfMemoryError):
            torch.empty(2 * 1024**3, dtype=torch.uint8, device="cuda")
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)  # pyright: ignore[reportUnknownMemberType]
        torch.cuda.empty_cache()
