"""Screens seen before: `mark_seen`, `intervals` and the `same_as` column of the frames stage."""

import time
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from analyze_video_axi.contracts import DeadAir, IndexOptions, Range, StageContext
from analyze_video_axi.media import dedup
from analyze_video_axi.media.dedup import (
    MASK_GRID,
    REUSE_MAX,
    Mask,
    Thumb,
    changed_share,
    mark_seen,
    screen_thumb,
)
from analyze_video_axi.stages import frames as frames_stage
from analyze_video_axi.store import create_job, job_id_for

Box = tuple[int, int, int, int]
LINES_A = [(40, 300), (80, 420), (120, 260), (160, 380), (200, 200)]
LINES_B = [(60, 200), (100, 500), (140, 340), (180, 120), (240, 440)]
POINTER: Box = (300, 280, 310, 290)  # 10x10 px: 0.04% of the picture
BLOCK_1: Box = (400, 100, 419, 119)  # 19x19 px: 0.16%
BLOCK_2: Box = (100, 300, 119, 319)  # 0.16%, elsewhere
BLOCK_QUARTER: Box = (500, 200, 523, 223)  # 24x24 px: 0.25%, over REUSE_MAX, under CHANGED_MAX

OPTIONS: IndexOptions = {
    "skip_dead_air": True,
    "max_frames": 900,
    "scene_threshold": 0.10,
    "device": "cpu",
}


def _draw(path: Path, lines: list[tuple[int, int]] = LINES_A, blocks: Sequence[Box] = ()) -> Path:
    """A 640x360 'code screen': dark bars (y, length) and dark boxes (x0, y0, x1, y1)."""
    image = Image.new("RGB", (640, 360), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for y, length in lines:
        draw.rectangle((20, y, 20 + length, y + 8), fill=(30, 30, 30))
    for box in blocks:
        draw.rectangle(box, fill=(20, 20, 20))
    image.save(path, "JPEG", quality=95)
    return path


def _empty() -> Mask:
    return np.zeros(MASK_GRID, dtype=np.bool_)


def _seen(
    frames: dict[int, Path], mask: Mask | None, may_reuse: Collection[int]
) -> dict[int, int | None]:
    return mark_seen(list(frames.items()), mask, may_reuse=may_reuse)


# --- mark_seen -----------------------------------------------------------------------------------


def test_a_screen_that_returns_takes_the_first_one(tmp_path: Path) -> None:
    frames = {
        0: _draw(tmp_path / "a.jpg"),
        1: _draw(tmp_path / "b.jpg", LINES_B),
        2: _draw(tmp_path / "a2.jpg"),
    }
    assert _seen(frames, _empty(), {2}) == {0: None, 1: None, 2: 0}


def test_a_frame_outside_may_reuse_is_described_and_becomes_a_source(tmp_path: Path) -> None:
    a = _draw(tmp_path / "a.jpg")
    frames = {0: a, 1: _draw(tmp_path / "b.jpg", LINES_B), 2: a, 3: a}
    assert _seen(frames, _empty(), {3}) == {0: None, 1: None, 2: None, 3: 0}  # tie: the earliest
    assert _seen(frames, _empty(), set()) == {0: None, 1: None, 2: None, 3: None}


def test_the_lowest_share_wins_over_the_earliest(tmp_path: Path) -> None:
    near = _draw(tmp_path / "near.jpg")
    frames = {
        0: _draw(tmp_path / "pointer.jpg", blocks=[POINTER]),
        1: _draw(tmp_path / "b.jpg", LINES_B),
        2: near,
        3: near,
    }
    assert _seen(frames, _empty(), {3})[3] == 2


def test_a_frame_that_reuses_is_never_a_source(tmp_path: Path) -> None:
    frames = {
        0: _draw(tmp_path / "a.jpg"),
        1: _draw(tmp_path / "a1.jpg", blocks=[BLOCK_1]),  # 0.16% from A
        2: _draw(tmp_path / "a2.jpg", blocks=[BLOCK_1, BLOCK_2]),  # 0.16% from A1, 0.32% from A
    }
    thumbs = {ms: screen_thumb(path) for ms, path in frames.items()}
    assert changed_share(thumbs[2], thumbs[1], _empty()) <= REUSE_MAX
    assert changed_share(thumbs[2], thumbs[0], _empty()) > REUSE_MAX
    assert _seen(frames, _empty(), {1, 2}) == {0: None, 1: 0, 2: None}


def test_pointer_sized_change_matches(tmp_path: Path) -> None:
    frames = {0: _draw(tmp_path / "a.jpg"), 1: _draw(tmp_path / "p.jpg", blocks=[POINTER])}
    assert _seen(frames, _empty(), {1}) == {0: None, 1: 0}


def test_a_quarter_percent_change_is_a_duplicate_match_not_a_reuse_match(tmp_path: Path) -> None:
    frames = {0: _draw(tmp_path / "a.jpg"), 1: _draw(tmp_path / "q.jpg", blocks=[BLOCK_QUARTER])}
    share = changed_share(screen_thumb(frames[1]), screen_thumb(frames[0]), _empty())
    assert REUSE_MAX < share <= dedup.CHANGED_MAX
    assert _seen(frames, _empty(), {1}) == {0: None, 1: None}


def test_change_inside_masked_cells_is_ignored(tmp_path: Path) -> None:
    box: Box = (8, 8, 32, 32)  # 24x24 px inside cell (0, 0), 40x40 px of the 640x360 picture
    frames = {0: _draw(tmp_path / "a.jpg"), 1: _draw(tmp_path / "m.jpg", blocks=[box])}
    mask = _empty()
    mask[0, 0] = True
    assert _seen(frames, mask, {1}) == {0: None, 1: 0}
    assert _seen(frames, _empty(), {1}) == {0: None, 1: None}


@pytest.mark.parametrize("mask", [None, np.ones(MASK_GRID, dtype=np.bool_)])
def test_without_a_usable_mask_nothing_matches(tmp_path: Path, mask: Mask | None) -> None:
    a = _draw(tmp_path / "a.jpg")
    assert _seen({0: a, 1: a}, mask, {1}) == {0: None, 1: None}


def test_every_frame_has_a_key_and_the_input_order_does_not_matter(tmp_path: Path) -> None:
    a = _draw(tmp_path / "a.jpg")
    b = _draw(tmp_path / "b.jpg", LINES_B)
    frames = {30: a, 10: b, 20: a, 40: b}
    forward = mark_seen(sorted(frames.items()), _empty(), may_reuse={20, 40})
    backward = mark_seen(sorted(frames.items(), reverse=True), _empty(), may_reuse={20, 40})
    assert forward == backward == {10: None, 20: None, 30: None, 40: 10}


def test_no_frames_give_an_empty_result() -> None:
    assert mark_seen([], _empty(), may_reuse=set()) == {}


# --- the shares are the shares of changed_share --------------------------------------------------


def _noisy_pair(tmp_path: Path, rng: np.random.Generator, index: int) -> tuple[Path, Path]:
    base = rng.integers(0, 256, size=(360, 640), dtype=np.uint8)
    other = base.copy()
    for _ in range(int(rng.integers(1, 6))):  # a few rectangles change
        y, x = int(rng.integers(0, 330)), int(rng.integers(0, 600))
        h, w = int(rng.integers(2, 30)), int(rng.integers(2, 40))
        other[y : y + h, x : x + w] = 255 - other[y : y + h, x : x + w]
    paths = (tmp_path / f"p{index}a.png", tmp_path / f"p{index}b.png")
    Image.fromarray(base).save(paths[0], "PNG")
    Image.fromarray(other).save(paths[1], "PNG")
    return paths


def test_the_share_is_the_one_of_changed_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(3)
    for index in range(6):
        first, second = _noisy_pair(tmp_path, rng, index)
        mask = rng.random(MASK_GRID) < 0.3
        share = changed_share(screen_thumb(second), screen_thumb(first), mask)
        assert share > 0
        frames = {0: first, 1: second}
        monkeypatch.setattr(dedup, "REUSE_MAX", share)
        assert _seen(frames, mask, {1}) == {0: None, 1: 0}  # equal share still matches
        monkeypatch.setattr(dedup, "REUSE_MAX", share - 1e-12)
        assert _seen(frames, mask, {1}) == {0: None, 1: None}


def test_three_hundred_frames_in_a_few_seconds(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    frames: dict[int, Path] = {}
    for index in range(300):  # all different: each frame is compared with every earlier one
        pixels = rng.integers(0, 256, size=(36, 64), dtype=np.uint8)
        image = Image.fromarray(pixels).resize((640, 360), Image.Resampling.NEAREST)
        frames[index] = tmp_path / f"n{index}.png"
        image.save(frames[index], "PNG")
    start = time.perf_counter()
    result = _seen(frames, _empty(), set(frames))
    assert time.perf_counter() - start < 5.0
    assert all(value is None for value in result.values())


# --- intervals -----------------------------------------------------------------------------------


def _flat(value: int) -> Thumb:
    return np.full((36, 64), value, dtype=np.uint8)


def test_intervals_end_at_the_next_unique_frame_and_measure_the_strip() -> None:
    kept: list[Range] = [{"start_ms": 0, "end_ms": 4000}, {"start_ms": 5000, "end_ms": 8000}]
    stamps = [0, 1000, 2000, 5000]
    duplicates: dict[int, int | None] = {0: None, 1000: 0, 2000: None, 5000: None}
    values = {0: 0, 500: 100, 1000: 0, 1500: 100, 2000: 7, 2500: 7, 3000: 7, 3500: 7}
    values |= {5000: 0, 5500: 0, 6000: 100, 6500: 100}
    thumbs = {ms: _flat(value) for ms, value in values.items()}
    assert frames_stage.intervals(stamps, duplicates, kept, thumbs) == {
        0: (2000, 1.0),  # cut at the next unique frame; every pair of 0..1500 moves
        1000: (2000, 0.0),  # a duplicate has no activity
        2000: (4000, 0.0),  # to the end of its kept range; flat strip
        5000: (8000, 0.333),  # one moving pair of three, rounded to 3 places
    }


# --- the frames stage ----------------------------------------------------------------------------

STRIP_MS = list(range(0, 30000, 2000))


def _deadair() -> DeadAir:
    return {
        "settings": {
            "silence_db": -40.0,
            "silence_s": 15.0,
            "freeze_noise": 0.003,
            "freeze_s": 20.0,
            "merge_gap_s": 30.0,
            "min_dead_s": 60.0,
        },
        "silence": [],
        "freeze": [],
        "dead": [],
        "candidates": [],
        "kept": [{"start_ms": 0, "end_ms": 30000}],
    }


def _stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    moving_from: int | None,
    cap_hit: bool = False,
    pass_nothing: bool = False,
) -> tuple[list[dict[str, object]], str, list[set[int]]]:
    """Run the stage on faked extraction: A at 0, B at 10 s, A again at 20 s and at 21 s.

    The strip is flat, except from `moving_from` on, where every other strip frame is darker.
    Returns the rows, the stage note and the `may_reuse` sets `mark_seen` was called with.
    """
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    job = create_job(video, job_id_for(video), OPTIONS)
    job.save("deadair", _deadair())
    screens = {0: LINES_A, 10000: LINES_B, 20000: LINES_A, 21000: LINES_A}

    def fake_keyframes(
        video: Path, frames_dir: Path, kept: object, *, scene_threshold: float, max_frames: int
    ) -> tuple[list[int], bool]:
        for ms, lines in screens.items():
            _draw(job.frame_path(ms), lines)
        return list(screens), cap_hit

    def fake_strip(video: Path, strip_dir: Path, kept: object, *, step_ms: int) -> list[int]:
        for index, ms in enumerate(STRIP_MS):
            moving = moving_from is not None and ms >= moving_from and index % 2 == 1
            Image.new("L", (64, 36), 100 if moving else 0).save(job.strip_path(ms), "PNG")
        return STRIP_MS

    calls: list[set[int]] = []
    real = dedup.mark_seen

    def spy(
        frames: object, mask: Mask | None, *, may_reuse: Collection[int]
    ) -> dict[int, int | None]:
        calls.append(set(may_reuse))
        return real(frames, mask, may_reuse=set() if pass_nothing else may_reuse)  # type: ignore[arg-type]

    monkeypatch.setattr(frames_stage, "extract_keyframes", fake_keyframes)
    monkeypatch.setattr(frames_stage, "extract_strip", fake_strip)
    monkeypatch.setattr(frames_stage, "mark_seen", spy)
    ctx = StageContext(job=job, video=video, options=OPTIONS, progress=lambda d, t: None)
    result = frames_stage.run(ctx)
    rows = [dict(row) for row in job.load_frames()["frames"]]
    return rows, result.note, calls


def test_a_returning_screen_with_a_still_interval_gets_same_as(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, note, calls = _stage(tmp_path, monkeypatch, moving_from=None)
    by_ms = {row["ms"]: row for row in rows}
    assert by_ms[20000]["same_as"] == 0 and by_ms[20000]["duplicate_of"] is None
    assert by_ms[21000]["duplicate_of"] == 20000 and by_ms[21000]["same_as"] is None
    assert by_ms[0]["same_as"] is None and by_ms[10000]["same_as"] is None
    assert list(by_ms[0])[2:4] == ["duplicate_of", "same_as"]
    assert note.endswith("; 1 repeat an earlier screen")
    assert calls == [{0, 10000, 20000}]  # the quiet unique frames


def test_a_returning_screen_followed_by_movement_is_described_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, note, calls = _stage(tmp_path, monkeypatch, moving_from=20000)
    assert all(row["same_as"] is None for row in rows)
    assert "repeat" not in note
    assert calls == [{0, 10000}]


def test_the_note_puts_the_repeats_before_the_frame_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, note, _ = _stage(tmp_path, monkeypatch, moving_from=None, cap_hit=True)
    assert note.endswith("; 1 repeat an earlier screen; frame cap hit at 900")


def test_an_empty_may_reuse_gives_no_same_as(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, note, _ = _stage(tmp_path, monkeypatch, moving_from=None, pass_nothing=True)
    assert all(row["same_as"] is None for row in rows)
    assert "repeat" not in note
