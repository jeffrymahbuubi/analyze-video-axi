"""Perceptual duplicate detection (dHash + mean luma) and motion activity from strip frames."""

import itertools
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

HASH_SIZE = 8  # 9x8 grey thumbnail -> 64 bits
HAMMING_MAX = 4
LUMA_MAX = 12.0
# ASSUMED starting values (design decision 6); the slice benchmark tunes them.
ACTIVITY_DIFF = 2.0  # mean absolute grey difference of two strip frames that counts as movement
ACTIVITY_MIN = 0.15  # share of moving pairs at which an interval counts as active
THUMB_SIZE = (64, 36)

Thumb = NDArray[np.uint8]


def fingerprint(path: Path) -> tuple[int, float]:
    """The dHash (64 bits) and the mean luma (0..255) of one image."""
    with Image.open(path) as image:
        grey = image.convert("L").resize((HASH_SIZE + 1, HASH_SIZE), Image.Resampling.LANCZOS)
    pixels = np.asarray(grey, dtype=np.int16)
    bits = 0
    for flag in (pixels[:, :-1] > pixels[:, 1:]).ravel():
        bits = (bits << 1) | int(flag)
    return bits, float(pixels.mean())


def is_duplicate(a: tuple[int, float], b: tuple[int, float]) -> bool:
    """Same picture: Hamming distance <= 4 and mean luma difference <= 12.

    dHash drops absolute brightness, so the luma test keeps black/white or red/blue cuts apart.
    """
    return (a[0] ^ b[0]).bit_count() <= HAMMING_MAX and abs(a[1] - b[1]) <= LUMA_MAX


def mark_duplicates(frames: Sequence[tuple[int, Path]]) -> dict[int, int | None]:
    """`ms -> ms of the last unique frame it repeats` (None for a unique frame), in time order."""
    result: dict[int, int | None] = {}
    last: tuple[int, tuple[int, float]] | None = None
    for ms, path in sorted(frames):
        current = fingerprint(path)
        if last is not None and is_duplicate(current, last[1]):
            result[ms] = last[0]
        else:
            result[ms] = None
            last = (ms, current)
    return result


def grey_thumb(path: Path) -> Thumb:
    """64x36 grey thumbnail of a strip frame."""
    with Image.open(path) as image:
        grey = image.convert("L").resize(THUMB_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(grey, dtype=np.uint8)


def interval_activity(thumbs: Sequence[Thumb], *, diff: float = ACTIVITY_DIFF) -> float:
    """Share of consecutive thumbnail pairs whose mean absolute difference exceeds `diff`."""
    if len(thumbs) < 2:
        return 0.0
    moving = 0
    for before, after in itertools.pairwise(thumbs):
        delta = np.abs(before.astype(np.int16) - after.astype(np.int16)).mean()
        if float(delta) > diff:
            moving += 1
    return moving / (len(thumbs) - 1)
