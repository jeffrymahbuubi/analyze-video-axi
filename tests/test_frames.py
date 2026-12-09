"""U5: keyframe extraction, duplicate marking, activity, the frames stage and the frame command."""

import argparse
import itertools
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from analyze_video_axi.commands import frame as frame_command
from analyze_video_axi.contracts import (
    CliError,
    DeadAir,
    Frames,
    IndexOptions,
    Job,
    Range,
    StageContext,
)
from analyze_video_axi.media import frames as media_frames
from analyze_video_axi.media.dedup import (
    fingerprint,
    grey_thumb,
    interval_activity,
    is_duplicate,
    mark_duplicates,
)
from analyze_video_axi.media.ffmpeg import ffmpeg_bin, run_tool
from analyze_video_axi.stages import frames as frames_stage
from analyze_video_axi.store import create_job, job_id_for
from helpers import make_job, make_video

OPTIONS: IndexOptions = {
    "skip_dead_air": True,
    "max_frames": 900,
    "scene_threshold": 0.10,
    "device": "cpu",
}


# --- dedup ---------------------------------------------------------------------------------------


def _screen(path: Path, lines: list[tuple[int, int]], *, background: int = 255) -> Path:
    """A 640x360 'code screen': dark bars (y, length) on a flat background."""
    image = Image.new("RGB", (640, 360), (background,) * 3)
    draw = ImageDraw.Draw(image)
    for y, length in lines:
        draw.rectangle((20, y, 20 + length, y + 8), fill=(30, 30, 30))
    image.save(path, "JPEG", quality=90)
    return path


BASE_LINES = [(40, 300), (80, 420), (120, 260), (160, 380), (200, 200)]


def test_identical_images_are_duplicates(tmp_path: Path) -> None:
    a = _screen(tmp_path / "a.jpg", BASE_LINES)
    b = _screen(tmp_path / "b.jpg", BASE_LINES)
    assert is_duplicate(fingerprint(a), fingerprint(b))


def test_one_line_change_keeps_the_same_fingerprint(tmp_path: Path) -> None:
    # About the fingerprint only: dHash on 9x8 cannot see one typed line. The pixel test of
    # `judge_duplicates` (tests/test_dedup.py) is what makes such a frame unique.
    a = _screen(tmp_path / "a.jpg", BASE_LINES)
    b = _screen(tmp_path / "b.jpg", [*BASE_LINES, (240, 150)])
    hash_a, luma_a = fingerprint(a)
    hash_b, luma_b = fingerprint(b)
    assert (hash_a ^ hash_b).bit_count() <= 4
    assert abs(luma_a - luma_b) <= 12
    assert is_duplicate((hash_a, luma_a), (hash_b, luma_b))


def test_different_images_are_not_duplicates(tmp_path: Path) -> None:
    a = _screen(tmp_path / "a.jpg", BASE_LINES)
    dark = _screen(tmp_path / "dark.jpg", [], background=20)
    other = tmp_path / "other.jpg"
    gradient = np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (360, 1))
    Image.fromarray(gradient).convert("RGB").save(other, "JPEG")
    assert not is_duplicate(fingerprint(a), fingerprint(dark))
    assert not is_duplicate(fingerprint(a), fingerprint(other))


def test_mark_duplicates_refers_to_the_last_unique_frame(tmp_path: Path) -> None:
    a = _screen(tmp_path / "a.jpg", BASE_LINES)
    a2 = _screen(tmp_path / "a2.jpg", BASE_LINES)
    dark = _screen(tmp_path / "dark.jpg", [], background=20)
    dark2 = _screen(tmp_path / "dark2.jpg", [], background=20)
    result = mark_duplicates([(3000, dark), (1000, a), (2000, a2), (4000, dark2)])
    assert result == {1000: None, 2000: 1000, 3000: None, 4000: 3000}


def test_interval_activity(tmp_path: Path) -> None:
    still = [grey_thumb(_screen(tmp_path / f"s{i}.jpg", BASE_LINES)) for i in range(4)]
    assert interval_activity(still) == 0.0
    assert interval_activity(still[:1]) == 0.0
    assert interval_activity([]) == 0.0
    moving = [
        grey_thumb(_screen(tmp_path / f"m{i}.jpg", BASE_LINES, background=bg))
        for i, bg in enumerate([255, 150, 255, 150])
    ]
    assert interval_activity(moving) == 1.0
    mixed = [still[0], still[1], moving[1], moving[2]]
    assert 0.0 < interval_activity(mixed) < 1.0


# --- media/frames.py -----------------------------------------------------------------------------


def test_frame_floor() -> None:
    # the time floor spends only half of the budget: max(1, kept / (max_frames // 2))
    assert media_frames.frame_floor_s(60.0, 900) == 1.0
    assert media_frames.frame_floor_s(450.0, 900) == 1.0
    assert media_frames.frame_floor_s(9000.0, 900) == 20.0
    assert media_frames.frame_floor_s(0.0, 900) == 1.0
    # max_frames // 2 == 0 must not divide by zero
    assert media_frames.frame_floor_s(100.0, 1) == 100.0


def test_thin_keeps_everything_under_budget() -> None:
    kept: list[Range] = [{"start_ms": 0, "end_ms": 10000}]
    assert media_frames.thin_keyframes([5000, 0, 2000], kept, 3) == [0, 2000, 5000]


def test_thin_spreads_evenly_over_the_kept_time() -> None:
    kept: list[Range] = [{"start_ms": 0, "end_ms": 100000}]
    stamps = list(range(0, 100000, 250))  # 400 candidates
    thinned = media_frames.thin_keyframes(stamps, kept, 20)
    assert len(thinned) == 20 and len(set(thinned)) == 20
    assert thinned[0] == 0  # the first frame of the range survives
    assert thinned[-1] >= 90000
    gaps = [b - a for a, b in itertools.pairwise(thinned)]
    assert max(gaps) <= 2 * 100000 / 20


def test_thin_clustered_candidates_still_cover_the_end() -> None:
    kept: list[Range] = [{"start_ms": 0, "end_ms": 100000}]
    # a burst of scene changes at the start, then a sparse floor every 10 s
    stamps = [*range(0, 3000, 100), *range(10000, 100000, 10000)]
    thinned = media_frames.thin_keyframes(stamps, kept, 12)
    assert len(thinned) == 12
    assert thinned[-1] >= 90000


def test_thin_keeps_the_first_frame_of_each_kept_range() -> None:
    kept: list[Range] = [{"start_ms": 0, "end_ms": 10000}, {"start_ms": 50000, "end_ms": 60000}]
    stamps = [*range(0, 10000, 500), *range(50000, 60000, 500)]
    thinned = media_frames.thin_keyframes(stamps, kept, 6)
    assert len(thinned) == 6
    assert 0 in thinned and 50000 in thinned
    assert any(ms < 10000 for ms in thinned[1:]) and thinned[-1] >= 55000


def test_thin_with_more_ranges_than_budget() -> None:
    kept: list[Range] = [{"start_ms": i * 10000, "end_ms": i * 10000 + 5000} for i in range(10)]
    stamps = [r["start_ms"] + o for r in kept for o in (0, 1000, 2000)]
    thinned = media_frames.thin_keyframes(stamps, kept, 4)
    assert len(thinned) == 4
    assert all(ms % 10000 == 0 for ms in thinned)


def test_select_expr_limits_to_kept_ranges() -> None:
    kept: list[Range] = [{"start_ms": 0, "end_ms": 4000}, {"start_ms": 8000, "end_ms": 12000}]
    expr = media_frames.select_expr(kept, 0.1, 2.0)
    assert "gte(t,8.000)*lt(t,12.000)" in expr
    assert "isnan(prev_selected_t)" in expr
    assert "gt(scene,0.1)" in expr


def test_parse_showinfo() -> None:
    stderr = (
        "[Parsed_showinfo_2 @ 000] n:   0 pts:      0 pts_time:0 duration: 1\n"
        "[Parsed_showinfo_2 @ 000] n:   1 pts:  40960 pts_time:4.0005 duration: 1\n"
        "[other @ 000] pts_time:9\n"
    )
    assert media_frames.parse_showinfo_ms(stderr) == [0, 4000]


# --- frames stage --------------------------------------------------------------------------------


def _deadair(kept: list[Range]) -> DeadAir:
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
        "kept": kept,
    }


def _stage_job(video: Path, kept: list[Range], options: IndexOptions = OPTIONS) -> Job:
    job = create_job(video, job_id_for(video), options)
    job.save("deadair", _deadair(kept))
    return job


def _run_stage(job: Job, video: Path, options: IndexOptions = OPTIONS) -> list[tuple[int, int]]:
    calls: list[tuple[int, int]] = []
    ctx = StageContext(
        job=job, video=video, options=options, progress=lambda d, t: calls.append((d, t))
    )
    result = frames_stage.run(ctx)
    assert result.items == len(job.load_frames()["frames"])
    return calls


def _frames(job: Job) -> Frames:
    return job.load_frames()


@pytest.mark.usefixtures("ffmpeg")
def test_static_slide_has_one_unique_frame(home: Path, tmp_path: Path) -> None:
    video = tmp_path / "static.mp4"
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi"]
    cmd += ["-i", "color=c=0x336699:s=320x240:r=10:d=8"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", str(video)]
    run_tool(cmd, timeout=60)
    job = _stage_job(video, [{"start_ms": 0, "end_ms": 8000}])
    _run_stage(job, video)
    rows = _frames(job)["frames"]
    assert len(rows) >= 6  # a keyframe about every second
    assert [r["ms"] for r in rows if r["duplicate_of"] is None] == [rows[0]["ms"]]
    assert all(r["duplicate_of"] == rows[0]["ms"] for r in rows[1:])
    assert all(r["status"] == "pending" and r["activity"] == 0.0 for r in rows)


@pytest.mark.usefixtures("ffmpeg")
def test_colour_changes_become_unique_frames(home: Path, tmp_path: Path) -> None:
    video = make_video(tmp_path / "v.mp4", seconds=12, audio=False)
    job = _stage_job(video, [{"start_ms": 0, "end_ms": 12000}])
    calls = _run_stage(job, video)
    doc = _frames(job)
    rows = doc["frames"]
    unique = [r for r in rows if r["duplicate_of"] is None]
    # ffmpeg's "green" is (0,128,0): the same mean luma as red (76), so the luma test cannot tell
    # them apart. Red -> blue is a visible cut.
    assert [round(r["ms"], -3) for r in unique] == [0, 8000]
    assert [u["end_ms"] for u in unique] == [unique[1]["ms"], 12000]
    assert doc["strip_step_ms"] == 2000
    assert doc["cap_hit"] is False
    assert calls[0] == (0, len(rows)) and calls[-1] == (len(rows), len(rows))
    for row in rows:  # a duplicate points to a unique frame earlier in time
        if row["duplicate_of"] is not None:
            assert row["duplicate_of"] < row["ms"]
            assert any(u["ms"] == row["duplicate_of"] for u in unique)


@pytest.mark.usefixtures("ffmpeg")
def test_keyframes_only_inside_kept_ranges(home: Path, tmp_path: Path) -> None:
    video = make_video(tmp_path / "v.mp4", seconds=12, audio=False)
    kept: list[Range] = [{"start_ms": 0, "end_ms": 4000}, {"start_ms": 8000, "end_ms": 12000}]
    job = _stage_job(video, kept)
    _run_stage(job, video)
    rows = _frames(job)["frames"]
    assert rows
    assert all(any(k["start_ms"] <= r["ms"] < k["end_ms"] for k in kept) for r in rows)
    assert not any(4000 <= r["ms"] < 8000 for r in rows)
    assert any(r["ms"] >= 8000 for r in rows)
    first_range = [r for r in rows if r["ms"] < 4000]
    assert max(r["end_ms"] for r in first_range) <= 4000  # an interval ends with its kept range
    strip = sorted(p.name for p in (job.dir / "work" / "strip").glob("*.jpg"))
    assert strip == [
        f"s{ms:08d}.jpg" for ms in (0, 2000, 8000, 10000)
    ]  # a 2 s grid per kept range, nothing in the dead span


@pytest.mark.usefixtures("ffmpeg")
def test_frame_file_names_and_strip(home: Path, tmp_path: Path) -> None:
    video = make_video(tmp_path / "v.mp4", seconds=12, audio=False)
    job = _stage_job(video, [{"start_ms": 0, "end_ms": 12000}])
    _run_stage(job, video)
    rows = _frames(job)["frames"]
    for row in rows:
        assert row["file"] == f"frames/t{row['ms']:08d}.jpg"
        assert job.frame_path(row["ms"]).is_file()
    on_disk = sorted(p.name for p in (job.dir / "frames").iterdir())
    assert on_disk == sorted(f"t{r['ms']:08d}.jpg" for r in rows)
    assert not list((job.dir / "frames").glob("raw-*"))
    assert sorted(p.stem for p in (job.dir / "work" / "strip").glob("*.jpg")) == [
        f"s{ms:08d}" for ms in range(0, 12000, 2000)
    ]
    with Image.open(job.strip_path(0)) as strip:
        assert strip.width == 640
    assert re.fullmatch(r"t\d{8}\.jpg", rows[0]["file"].split("/")[1])


def _flicker_video(path: Path, seconds: int) -> Path:
    """A tiny 10 fps clip that flips between black and white every second (a scene change each)."""
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi"]
    cmd += ["-i", f"color=c=black:s=64x48:r=10:d={seconds}"]
    cmd += ["-vf", "geq=lum='255*mod(floor(T),2)':cb=128:cr=128"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", str(path)]
    run_tool(cmd, timeout=60)
    return path


@pytest.mark.usefixtures("ffmpeg")
def test_scene_dense_video_is_covered_to_the_end(home: Path, tmp_path: Path) -> None:
    # 59 scene changes plus the floor: more than 20 candidates, fewer than the 4 x 20 safety bound
    video = _flicker_video(tmp_path / "flicker.mp4", 60)
    options: IndexOptions = {**OPTIONS, "max_frames": 20}
    kept: list[Range] = [{"start_ms": 0, "end_ms": 60000}]
    job = _stage_job(video, kept, options)
    _run_stage(job, video, options)
    doc = _frames(job)
    stamps = [r["ms"] for r in doc["frames"]]
    assert doc["cap_hit"] is True
    assert len(stamps) == 20 and stamps == sorted(set(stamps))
    assert stamps[0] == 0
    assert stamps[-1] >= 0.9 * 60000  # the last keyframe lies in the final 10%
    assert max(b - a for a, b in itertools.pairwise(stamps)) <= 2 * 60000 / 20
    on_disk = sorted(p.name for p in (job.dir / "frames").iterdir())
    assert on_disk == [f"t{ms:08d}.jpg" for ms in stamps]  # thinned files are deleted


@pytest.mark.usefixtures("ffmpeg")
def test_cap_hit_and_rerun_starts_clean(home: Path, tmp_path: Path) -> None:
    video = _flicker_video(tmp_path / "flicker.mp4", 12)
    options: IndexOptions = {**OPTIONS, "max_frames": 2}
    job = _stage_job(video, [{"start_ms": 0, "end_ms": 12000}], options)
    _run_stage(job, video, options)
    doc = _frames(job)
    assert doc["cap_hit"] is True
    assert len(doc["frames"]) == 2
    stale = job.dir / "frames" / "t99999999.jpg"
    stale.write_bytes(b"x")
    _run_stage(job, video, options)
    assert not stale.exists()
    assert len(list((job.dir / "frames").glob("t*.jpg"))) == 2


@pytest.mark.usefixtures("ffmpeg")
def test_empty_kept_ranges_write_no_frames(home: Path, tmp_path: Path) -> None:
    video = make_video(tmp_path / "v.mp4", seconds=12, audio=False)
    job = _stage_job(video, [])
    _run_stage(job, video)
    assert _frames(job)["frames"] == []


# --- frame command -------------------------------------------------------------------------------


def _args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    frame_command.configure(parser)
    return parser.parse_args(list(argv))


def test_command_exposes_summary() -> None:
    assert frame_command.SUMMARY


@pytest.mark.usefixtures("ffmpeg")
def test_zoom_into_code(home: Path) -> None:
    job = make_job(home)
    make_video(home / "workshop.mp4", seconds=12)  # the manifest points here
    payload = frame_command.run(_args(job.id, "--at", "0:00:05", "--crop", "10,20,301,201"))
    path = Path(str(payload.data["path"]))
    assert path.is_file()
    assert path.parent == job.dir / "extracted"
    assert path.name == "t00005000-10-20-301-201.jpg"
    assert (payload.data["width"], payload.data["height"]) == (301, 201)
    with Image.open(path) as image:
        assert image.format == "JPEG"
        assert image.size == (301, 201)


@pytest.mark.usefixtures("ffmpeg")
def test_full_frame_is_reused(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = make_job(home)
    make_video(home / "workshop.mp4", seconds=12)
    first = frame_command.run(_args(job.id, "--at", "5"))
    assert (first.data["width"], first.data["height"]) == (320, 240)
    assert Path(str(first.data["path"])).name == "t00005000.jpg"

    def boom(*_: object, **__: object) -> None:
        raise AssertionError("ffmpeg must not run again")

    monkeypatch.setattr(frame_command, "extract_exact_frame", boom)
    second = frame_command.run(_args(job.id, "--at", "5s"))
    assert second.data["path"] == first.data["path"]
    # even with the original gone, the extracted file is returned
    (home / "workshop.mp4").unlink()
    third = frame_command.run(_args(job.id, "--at", "0:00:05"))
    assert third.data["path"] == first.data["path"]


def test_original_file_is_gone(home: Path) -> None:
    job = make_job(home)
    with pytest.raises(CliError) as err:
        frame_command.run(_args(job.id, "--at", "0:01:00"))
    assert err.value.code == 1
    assert "frames" in " ".join([err.value.message, *err.value.help])
    assert "gone" in err.value.message


def test_time_past_the_end(home: Path) -> None:
    job = make_job(home)  # duration 10 minutes
    with pytest.raises(CliError) as err:
        frame_command.run(_args(job.id, "--at", "0:11:00"))
    assert err.value.code == 2
    assert "0:10:00" in err.value.message


@pytest.mark.parametrize(
    "crop", ["1,2,3", "a,b,c,d", "0,0,0,10", "1900,0,100,100", "0,1000,10,100"]
)
def test_bad_crop_is_a_usage_error(home: Path, crop: str) -> None:
    job = make_job(home)
    with pytest.raises(CliError) as err:
        frame_command.run(_args(job.id, "--at", "0:01:00", "--crop", crop))
    assert err.value.code == 2


def test_bad_time_is_a_usage_error(home: Path) -> None:
    job = make_job(home)
    with pytest.raises(CliError) as err:
        frame_command.run(_args(job.id, "--at", "soon"))
    assert err.value.code == 2
