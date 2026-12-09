"""Duplicate keyframes: pixel test, moving mask, settle rule and the frames stage wiring."""

import itertools
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from analyze_video_axi.contracts import DeadAir, Frame, IndexOptions, StageContext
from analyze_video_axi.media.dedup import (
    CHANGED_MAX,
    MASK_GRID,
    MASK_MIN_PAIRS,
    Mask,
    Thumb,
    changed_share,
    fingerprint,
    is_duplicate,
    judge_duplicates,
    mark_duplicates,
    moving_mask,
    screen_thumb,
)
from analyze_video_axi.stages import frames as frames_stage
from analyze_video_axi.store import create_job, job_id_for
from helpers import make_video

Box = tuple[int, int, int, int]
BASE_LINES = [(40, 300), (80, 420), (120, 260), (160, 380), (200, 200)]


def _screen(
    path: Path,
    lines: list[tuple[int, int]] = BASE_LINES,
    *,
    background: int = 255,
    blocks: tuple[Box, ...] = (),
) -> Path:
    """A 640x360 'code screen': dark bars (y, length) and dark boxes (x0, y0, x1, y1)."""
    image = Image.new("RGB", (640, 360), (background,) * 3)
    draw = ImageDraw.Draw(image)
    for y, length in lines:
        draw.rectangle((20, y, 20 + length, y + 8), fill=(30, 30, 30))
    for box in blocks:
        draw.rectangle(box, fill=(20, 20, 20))
    image.save(path, "JPEG", quality=95)
    return path


def _empty() -> Mask:
    return np.zeros(MASK_GRID, dtype=np.bool_)


def _cells(*cells: tuple[int, int]) -> Mask:
    mask = _empty()
    for row, col in cells:
        mask[row, col] = True
    return mask


# --- screen_thumb and changed_share --------------------------------------------------------------


def test_screen_thumb_shape_and_type(tmp_path: Path) -> None:
    thumb = screen_thumb(_screen(tmp_path / "a.jpg"))
    assert thumb.shape == (180, 320)
    assert thumb.dtype == np.uint8


def test_equal_screens_have_no_change(tmp_path: Path) -> None:
    a = screen_thumb(_screen(tmp_path / "a.jpg"))
    b = screen_thumb(_screen(tmp_path / "b.jpg"))
    assert changed_share(a, b, _empty()) == 0.0


def test_changed_share_is_the_share_of_the_picture(tmp_path: Path) -> None:
    a = screen_thumb(_screen(tmp_path / "a.jpg", []))
    # 64x36 pixels of a 640x360 picture: 1% of it.
    b = screen_thumb(_screen(tmp_path / "b.jpg", [], blocks=((100, 100, 163, 135),)))
    assert changed_share(a, b, _empty()) == pytest.approx(0.01, abs=0.003)


def test_change_inside_masked_cells_is_ignored(tmp_path: Path) -> None:
    a = screen_thumb(_screen(tmp_path / "a.jpg", []))
    b = screen_thumb(_screen(tmp_path / "b.jpg", [], blocks=((120, 120, 159, 159),)))
    around = list(itertools.product(range(2, 5), range(2, 5)))
    assert changed_share(a, b, _empty()) > 0.005
    assert changed_share(a, b, _cells(*around)) == 0.0


def test_fully_masked_picture_has_no_change(tmp_path: Path) -> None:
    a = screen_thumb(_screen(tmp_path / "a.jpg", []))
    b = screen_thumb(_screen(tmp_path / "b.jpg", [], background=0))
    assert changed_share(a, b, np.ones(MASK_GRID, dtype=np.bool_)) == 0.0


# --- moving_mask ---------------------------------------------------------------------------------


def _strip(
    toggles: set[int], count: int = 20, *, step_ms: int = 2000, region: tuple[int, int] = (2, 5)
) -> list[tuple[int, Thumb]]:
    """Strip thumbnails where the cell at `region` (row, col) flips at the pairs in `toggles`."""
    row, col = region
    value = 0
    thumbs: list[tuple[int, Thumb]] = []
    for i in range(count):
        if i - 1 in toggles:
            value = 100 - value
        thumb = np.full((36, 64), 50, dtype=np.uint8)
        thumb[row * 4 : row * 4 + 4, col * 4 : col * 4 + 4] = value
        thumbs.append((i * step_ms, thumb))
    return thumbs


def test_always_moving_cell_is_masked_with_a_ring() -> None:
    mask = moving_mask(_strip(set(range(19))), step_ms=2000)
    expected = _empty()
    expected[1:4, 4:7] = True  # the cell (2, 5) and one cell around it
    assert np.array_equal(mask, expected)


def test_cell_moving_in_a_third_of_the_pairs_is_not_masked() -> None:
    mask = moving_mask(_strip({0, 3, 6, 9, 12, 15}), step_ms=2000)  # 6 of 19 pairs
    assert not mask.any()


def test_mask_needs_ten_pairs() -> None:
    nine = _strip(set(range(8)), MASK_MIN_PAIRS)  # 9 pairs
    ten = _strip(set(range(9)), MASK_MIN_PAIRS + 1)  # 10 pairs
    assert not moving_mask(nine, step_ms=2000).any()
    assert moving_mask(ten, step_ms=2000).any()


def test_far_apart_pairs_are_not_counted() -> None:
    near = _strip(set(range(19)), step_ms=2500)
    far = _strip(set(range(19)), step_ms=2600)
    assert moving_mask(near, step_ms=2000).any()
    assert not moving_mask(far, step_ms=2000).any()


def test_strip_order_does_not_matter() -> None:
    strip = _strip(set(range(19)))
    assert np.array_equal(moving_mask(strip, step_ms=2000), moving_mask(strip[::-1], step_ms=2000))


# --- judge_duplicates and mark_duplicates --------------------------------------------------------


def test_without_a_mask_it_is_the_fingerprint_rule(tmp_path: Path) -> None:
    a = _screen(tmp_path / "a.jpg")
    more = _screen(tmp_path / "more.jpg", [*BASE_LINES, (240, 150)])
    dark = _screen(tmp_path / "dark.jpg", [], background=20)
    result = judge_duplicates([(1000, a), (2000, more), (3000, dark)], None)
    assert result[1000] == (None, None, False)
    assert result[2000] == (1000, None, False)
    assert result[3000] == (None, None, False)
    assert mark_duplicates([(3000, dark), (2000, more), (1000, a)]) == {
        1000: None,
        2000: 1000,
        3000: None,
    }


def test_one_more_line_is_unique_with_an_empty_mask(tmp_path: Path) -> None:
    a = _screen(tmp_path / "a.jpg")
    more = _screen(tmp_path / "more.jpg", [*BASE_LINES, (240, 150)])
    assert is_duplicate(fingerprint(a), fingerprint(more))  # the fingerprint alone says "same"
    result = judge_duplicates([(1000, a), (2000, more)], _empty())
    assert result[2000].duplicate_of is None
    assert result[2000].share is not None and result[2000].share > CHANGED_MAX
    assert not result[2000].transient


def test_pointer_sized_change_stays_a_duplicate(tmp_path: Path) -> None:
    a = _screen(tmp_path / "a.jpg")
    pointer = _screen(tmp_path / "p.jpg", blocks=((500, 300, 509, 309),))  # 10x10 pixels
    result = judge_duplicates([(1000, a), (2000, pointer)], _empty())
    assert result[2000].duplicate_of == 1000
    assert result[2000].share is not None and 0 < result[2000].share <= CHANGED_MAX


def test_change_inside_the_mask_is_a_duplicate_only_with_the_mask(tmp_path: Path) -> None:
    a = _screen(tmp_path / "a.jpg")
    webcam = _screen(tmp_path / "w.jpg", blocks=((40, 280, 79, 319),))  # inside cell (7, 1)
    assert is_duplicate(fingerprint(a), fingerprint(webcam))
    masked = _cells(*itertools.product(range(6, 9), range(0, 4)))
    assert mark_duplicates([(1000, a), (2000, webcam)], masked)[2000] == 1000
    assert mark_duplicates([(1000, a), (2000, webcam)], _empty())[2000] is None


def test_mask_over_half_of_the_picture_gives_the_fingerprint_result(tmp_path: Path) -> None:
    a = _screen(tmp_path / "a.jpg")
    more = _screen(tmp_path / "more.jpg", [*BASE_LINES, (240, 150)])
    mask = _empty()
    mask[:5, :] = True  # 5 of 9 rows
    result = judge_duplicates([(1000, a), (2000, more)], mask)
    assert result[2000] == (1000, None, False)


# --- settle rule ---------------------------------------------------------------------------------


def _growing(tmp_path: Path, count: int) -> list[Path]:
    """Screens where each one adds a line to the one before."""
    lines = list(BASE_LINES)
    paths: list[Path] = []
    for i in range(count):
        if i:
            lines.append((200 + 28 * i, 150))
        paths.append(_screen(tmp_path / f"g{i}.jpg", lines))
    return paths


def test_change_in_progress_is_kept_until_the_screen_rests(tmp_path: Path) -> None:
    paths = _growing(tmp_path, 4)
    rest = tmp_path / "rest.jpg"
    rest.write_bytes(paths[3].read_bytes())  # the screen stays as it is
    paths.append(rest)
    frames = [(i * 1000, p) for i, p in enumerate(paths)]
    result = judge_duplicates(frames, _empty())
    assert [result[ms].duplicate_of for ms, _ in frames] == [None, 0, 0, None, 3000]
    assert [result[ms].transient for ms, _ in frames] == [False, True, True, False, False]
    assert result[3000].share is not None and result[3000].share > CHANGED_MAX


def test_changes_far_apart_are_all_unique(tmp_path: Path) -> None:
    paths = _growing(tmp_path, 4)
    frames = [(i * 20_000, p) for i, p in enumerate(paths)]
    result = judge_duplicates(frames, _empty())
    assert all(v.duplicate_of is None and not v.transient for v in result.values())


def test_a_different_screen_after_a_change_ends_it(tmp_path: Path) -> None:
    a = _screen(tmp_path / "a.jpg")
    more = _screen(tmp_path / "more.jpg", [*BASE_LINES, (240, 150)])
    dark = _screen(tmp_path / "dark.jpg", [], background=20)
    result = judge_duplicates([(0, a), (1000, more), (2000, dark)], _empty())
    assert result[1000].duplicate_of == 0 and result[1000].transient
    assert result[2000].duplicate_of is None


# --- frames stage --------------------------------------------------------------------------------

OPTIONS: IndexOptions = {
    "skip_dead_air": True,
    "max_frames": 900,
    "scene_threshold": 0.10,
    "device": "cpu",
}


def _deadair(end_ms: int) -> DeadAir:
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
        "kept": [{"start_ms": 0, "end_ms": end_ms}],
    }


ROW_KEYS = sorted(Frame.__required_keys__)  # optional keys (same_as) are checked by their own tests


@pytest.mark.usefixtures("ffmpeg")
def test_stage_passes_the_moving_mask_to_mark_duplicates(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = make_video(tmp_path / "v.mp4", seconds=6, audio=False)
    job = create_job(video, job_id_for(video), OPTIONS)
    job.save("deadair", _deadair(6000))
    sentinel = _cells((0, 0), (8, 15))
    seen: list[Mask | None] = []
    steps: list[int] = []

    def fake_mask(strip: object, *, step_ms: int) -> Mask:
        steps.append(step_ms)
        return sentinel

    def spy(frames: object, mask: Mask | None = None) -> dict[int, int | None]:
        seen.append(mask)
        return mark_duplicates(frames, mask)  # type: ignore[arg-type]

    monkeypatch.setattr(frames_stage, "moving_mask", fake_mask)
    monkeypatch.setattr(frames_stage, "mark_duplicates", spy)
    ctx = StageContext(job=job, video=video, options=OPTIONS, progress=lambda d, t: None)
    frames_stage.run(ctx)
    assert len(seen) == 1 and seen[0] is sentinel
    assert steps == [frames_stage.STRIP_STEP_MS]
    row = job.load_frames()["frames"][0]
    assert sorted(k for k in row if k in Frame.__required_keys__) == ROW_KEYS
    assert set(row) <= set(Frame.__annotations__)
