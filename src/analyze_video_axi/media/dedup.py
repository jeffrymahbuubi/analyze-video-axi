"""Duplicate keyframes and motion activity from strip frames.

A keyframe repeats the last unique keyframe when the dHash + mean luma fingerprints match and, with
a mask of the moving region (a webcam box) left out, no more than `CHANGED_MAX` of the picture has
changed. A change in progress (a scroll) is kept a duplicate until the screen rests. Without a mask
the rule is the fingerprint alone.

`mark_seen` runs after the duplicate rule, on the unique keyframes: a frame that shows a screen
already described (at most `REUSE_MAX` of the picture changed against an earlier described frame)
gets that frame's ms, so the describe stage can copy its answer instead of asking the model again.
"""

import itertools
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import NamedTuple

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

SCREEN_SIZE = (320, 180)  # width, height of the compared grey thumbnail
PIXEL_DIFF = 24  # grey levels; a pixel has changed above this
CHANGED_MAX = 0.003  # changed share above this: the screen has changed
REUSE_MAX = 0.002  # changed share up to which a frame shows a screen described earlier
SETTLE_MS = 1500  # a change followed by another change within this is not yet at rest
MASK_GRID = (9, 16)  # rows, columns
MASK_CELL_DIFF = 4.0  # mean absolute difference of a cell between strip frames that counts as busy
MASK_BUSY_SHARE = 0.5  # share of strip pairs in which a cell is busy to be part of the mask
MASK_MIN_PAIRS = 10  # fewer strip pairs: no mask
MASK_MAX_SHARE = 0.5  # a mask over more of the picture than this switches the pixel test off
_PAIR_GAP = 1.25  # strip frames further apart than step_ms * this are not neighbours

Thumb = NDArray[np.uint8]
Screen = NDArray[np.uint8]  # SCREEN_SIZE grey thumbnail, shape (180, 320)
Mask = NDArray[np.bool_]  # shape MASK_GRID, True = moving region (ignored)


class Verdict(NamedTuple):
    duplicate_of: int | None  # ms of the last unique frame, None for a unique frame
    share: float | None  # changed share against the last unique frame; None when not computed
    transient: bool  # True: changed, but kept a duplicate by the settle rule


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


def screen_thumb(path: Path) -> Screen:
    """320x180 grey thumbnail of a keyframe (JPEG draft decode keeps it cheap)."""
    with Image.open(path) as image:
        image.draft("L", SCREEN_SIZE)
        grey = image.convert("L").resize(SCREEN_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(grey, dtype=np.uint8)


def moving_mask(strip: Sequence[tuple[int, Thumb]], *, step_ms: int) -> Mask:
    """Cells of the picture that move in most strip pairs (a webcam box), grown by one cell."""
    rows, cols = MASK_GRID
    ordered = sorted(strip, key=lambda item: item[0])
    busy = np.zeros(MASK_GRID, dtype=np.int64)
    pairs = 0
    for (ms_a, a), (ms_b, b) in itertools.pairwise(ordered):
        if ms_b - ms_a > step_ms * _PAIR_GAP:
            continue
        pairs += 1
        delta = np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.float64)
        height, width = delta.shape
        cells = delta.reshape(rows, height // rows, cols, width // cols).mean(axis=(1, 3))
        busy += cells > MASK_CELL_DIFF
    mask = np.zeros(MASK_GRID, dtype=np.bool_)
    if pairs < MASK_MIN_PAIRS:
        return mask
    core = busy >= MASK_BUSY_SHARE * pairs
    padded = np.pad(core, 1)
    for dy in range(3):
        for dx in range(3):
            mask |= padded[dy : dy + rows, dx : dx + cols]
    return mask


def _keep_pixels(mask: Mask, shape: tuple[int, ...]) -> NDArray[np.bool_]:
    """Pixels of a `shape` screen outside the mask (True = compared)."""
    rows, cols = MASK_GRID
    return np.kron(~mask, np.ones((shape[0] // rows, shape[1] // cols), dtype=np.bool_))


def changed_share(a: Screen, b: Screen, mask: Mask) -> float:
    """Share of the pixels outside the mask that differ by more than `PIXEL_DIFF` levels."""
    keep = _keep_pixels(mask, a.shape)
    total = int(keep.sum())
    if total == 0:
        return 0.0
    changed = np.abs(a.astype(np.int16) - b.astype(np.int16)) > PIXEL_DIFF
    return int(np.count_nonzero(changed & keep)) / total


def judge_duplicates(frames: Sequence[tuple[int, Path]], mask: Mask | None) -> dict[int, Verdict]:
    """A `Verdict` per keyframe, in time order, against the last unique keyframe."""
    ordered = sorted(frames)
    pixels = mask is not None and float(mask.mean()) <= MASK_MAX_SHARE
    screens: dict[int, Screen] = {}

    def screen(index: int) -> Screen:
        ms, path = ordered[index]
        if ms not in screens:
            screens[ms] = screen_thumb(path)
        return screens[ms]

    result: dict[int, Verdict] = {}
    last: tuple[int, int, tuple[int, float]] | None = None  # (index, ms, fingerprint)
    for index, (ms, path) in enumerate(ordered):
        keep = {ms} if last is None else {ms, last[1]}  # only these two are compared again
        for old in [k for k in screens if k not in keep]:
            del screens[old]
        current = fingerprint(path)
        if last is None or not is_duplicate(current, last[2]):
            result[ms] = Verdict(None, None, False)
            last = (index, ms, current)
            continue
        if mask is None or not pixels:
            result[ms] = Verdict(last[1], None, False)
            continue
        share = changed_share(screen(index), screen(last[0]), mask)
        if share <= CHANGED_MAX:
            result[ms] = Verdict(last[1], share, False)
            continue
        following = ordered[index + 1] if index + 1 < len(ordered) else None
        if (
            following is not None
            and following[0] - ms <= SETTLE_MS
            and changed_share(screen(index + 1), screen(index), mask) > CHANGED_MAX
        ):
            result[ms] = Verdict(last[1], share, True)
            continue
        result[ms] = Verdict(None, share, False)
        last = (index, ms, current)
    return result


def mark_duplicates(
    frames: Sequence[tuple[int, Path]], mask: Mask | None = None
) -> dict[int, int | None]:
    """`ms -> ms of the last unique frame it repeats` (None for a unique frame), in time order.

    Without a mask this is the fingerprint rule alone.
    """
    return {ms: verdict.duplicate_of for ms, verdict in judge_duplicates(frames, mask).items()}


def mark_seen(
    frames: Sequence[tuple[int, Path]], mask: Mask | None, *, may_reuse: Collection[int]
) -> dict[int, int | None]:
    """`ms -> ms of the described frame whose answer it can take` (None: describe it itself).

    The unique keyframes are handled in time order. A frame in `may_reuse` takes the described
    frame with the lowest `changed_share` when that is at most `REUSE_MAX` (the earliest on a
    tie); it is not a source itself. Every other frame is described and can be matched later.
    Without a mask, or with one over `MASK_MAX_SHARE` (camera footage), nothing matches.
    """
    ordered = sorted(frames)
    result: dict[int, int | None] = {ms: None for ms, _ in ordered}
    if mask is None or float(mask.mean()) > MASK_MAX_SHARE or not ordered:
        return result
    keep: NDArray[np.bool_] | None = None
    total = 0
    described = np.empty((0, 0), dtype=np.uint8)  # one row of kept pixels per described frame
    sources: list[int] = []
    for ms, path in ordered:
        thumb = screen_thumb(path)
        if keep is None:
            keep = _keep_pixels(mask, thumb.shape)
            total = int(keep.sum())
            described = np.empty((len(ordered), total), dtype=np.uint8)
        pixels = thumb[keep]
        if ms in may_reuse and sources:
            before = described[: len(sources)]
            delta = np.maximum(before, pixels) - np.minimum(before, pixels)
            changed = np.count_nonzero(delta > PIXEL_DIFF, axis=1)
            best = int(np.argmin(changed))  # the earliest of the lowest shares
            share = int(changed[best]) / total if total else 0.0
            if share <= REUSE_MAX:
                result[ms] = sources[best]
                continue
        described[len(sources)] = pixels
        sources.append(ms)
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
