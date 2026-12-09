"""Tests for `bench/dupscan.py`: the JSON lines of `scan_job` and `main` on a synthetic job."""

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from analyze_video_axi.bench import dupscan
from analyze_video_axi.contracts import CliError, Frame, Job, write_json

JOB_A = "aaaa0000aaaa0000"
JOB_B = "bbbb0000bbbb0000"
BASE = [(40, 300), (80, 420), (120, 260), (160, 380), (200, 200)]
EXTRA = (240, 400)
LINE_A = (280, 300)
LINE_B = (240, 300)
POINTER = (300, 300, 309, 309)
WEBCAM = (10, 100, 70, 200)  # inside the flickering strip region (and its masked ring)

# (ms, picture, stored duplicate_of): the stored column follows the fingerprint-only rule.
SCENES: list[tuple[int, str, int | None]] = [
    (0, "base", None),
    (20_000, "base", 0),
    (40_000, "pointer", 0),
    (60_000, "webcam", 0),
    (80_000, "extra", 0),  # one more line: new content
    (100_000, "extra", 0),
    (120_000, "dark", None),
    (140_000, "dark", None),  # stored unique, but the same picture as 120 s
    (160_000, "base", None),  # the 0 s screen comes back
    (170_000, "a", 160_000),  # a change in progress ...
    (171_000, "b", 160_000),  # ... that rests here ...
    (172_000, "b", 160_000),
]
# (kind, status, seconds) of the stored unique frames.
DESCRIBED = {
    0: ("code", "ok", 4.0),
    120_000: ("slide", "ok", 6.0),
    140_000: ("slide", "ok", 2.0),
    160_000: ("code", "ok", 8.0),
}


def _picture(path: Path, name: str) -> None:
    dark = name == "dark"
    image = Image.new("RGB", (640, 360), (30, 30, 30) if dark else (255, 255, 255))
    draw = ImageDraw.Draw(image)
    ink = (230, 230, 230) if dark else (30, 30, 30)
    lines = BASE + {"extra": [EXTRA], "a": [LINE_A], "b": [LINE_B]}.get(name, [])
    for y, length in lines:
        draw.rectangle((20, y, 20 + length, y + 8), fill=ink)
    if name == "pointer":
        draw.rectangle(POINTER, fill=ink)
    if name == "webcam":
        draw.rectangle(WEBCAM, fill=ink)
    image.save(path, "JPEG", quality=95)


def _row(ms: int, dup_of: int | None) -> Frame:
    kind, status, seconds = DESCRIBED.get(ms, ("", "pending", 0.0))
    return {
        "ms": ms,
        "file": f"frames/t{ms:08d}.jpg",
        "duplicate_of": dup_of,
        "end_ms": ms + 1000,
        "activity": 0.0,
        "status": status,
        "kind": kind,
        "title": "",
        "description": "",
        "text": "",
        "motion": "",
        "raw": "",
        "seconds": seconds,
    }


def _strip(folder: Path, *, region: tuple[int, int, int, int]) -> None:
    """14 strip frames (64x36); `region` (x0, y0, x1, y1) flickers between two grey levels."""
    folder.mkdir(parents=True)
    for i in range(14):
        image = Image.new("L", (64, 36), 128)
        ImageDraw.Draw(image).rectangle(region, fill=40 if i % 2 else 210)
        image.save(folder / f"s{i * 2000:08d}.jpg", "JPEG", quality=95)


def _make(
    home: Path,
    job_id: str = JOB_A,
    *,
    strip: tuple[int, int, int, int] | None = (0, 8, 7, 23),
    statuses: dict[int, tuple[str, str, float]] | None = None,
) -> Job:
    """A job under `home/jobs/<id>`: keyframes of `SCENES`, a strip with a flickering box."""
    job = Job(home / "jobs" / job_id)
    (job.dir / "frames").mkdir(parents=True)
    write_json(job.dir / "manifest.json", {"id": job_id})
    described = {**DESCRIBED, **(statuses or {})}
    rows: list[Frame] = []
    for ms, name, dup_of in SCENES:
        _picture(job.frame_path(ms), name)
        row = _row(ms, dup_of)
        if ms in described:
            row["kind"], row["status"], row["seconds"] = described[ms]
        rows.append(row)
    job.save("frames", {"strip_step_ms": 2000, "cap_hit": False, "frames": rows})
    job.save("deadair", {"kept": [{"start_ms": 0, "end_ms": 180_000}]})
    if strip is not None:
        _strip(job.dir / "work" / "strip", region=strip)
    return job


def _digest(folder: Path) -> dict[str, str]:
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


# --- scan_job: keys and values -------------------------------------------------------------------


def test_scan_job_reports_every_key(home: Path) -> None:
    result = dupscan.scan_job(_make(home))
    assert list(result) == [
        "job",
        "frames",
        "strip_pairs",
        "mask_cells",
        "pixel_check",
        "unique_before",
        "unique_after",
        "newly_unique",
        "newly_duplicate",
        "transient",
        "largest_kept",
        "repeats_earlier",
        "describe_seconds",
        "extra_seconds",
        "reuse",
        "reuse_active",
        "reuse_pairs",
        "reuse_seconds",
        "reuse_agreement",
        "reuse_stored",
        "reuse_flips",
    ]
    assert result["job"] == JOB_A
    assert result["frames"] == 12
    assert result["strip_pairs"] == 13
    # 4x2 flickering cells grown by one cell in every direction: rows 1-6 x columns 0-2.
    assert result["mask_cells"] == 18
    assert result["pixel_check"] is True
    assert result["unique_before"] == 4
    assert result["unique_after"] == 5  # 0, 80, 120, 160 and 171 s; 140 s is a duplicate now


def test_new_content_in_the_same_layout_is_newly_unique(home: Path) -> None:
    result = dupscan.scan_job(_make(home))
    # 80 s: one more line; 171 s: the screen where the scroll rests. The webcam box at 60 s and
    # the pointer at 40 s stay duplicates.
    assert result["newly_unique"] == [80_000, 171_000]
    assert result["newly_duplicate"] == [140_000]
    assert result["transient"] == [170_000]


def test_largest_kept_is_ordered_by_share(home: Path) -> None:
    kept = dupscan.scan_job(_make(home))["largest_kept"]
    assert [k["ms"] for k in kept] == [170_000, 40_000, 20_000, 60_000, 100_000]
    assert [k["of"] for k in kept] == [160_000, 0, 0, 0, 80_000]
    shares = [k["share"] for k in kept]
    assert shares == sorted(shares, reverse=True)
    assert (
        0.003 < shares[0] < 0.05
    )  # the change in progress: a real change, kept by the settle rule
    assert 0 < shares[1] <= 0.003  # the pointer
    assert shares[2:] == [0.0, 0.0, 0.0]  # identical pictures and a change inside the mask
    assert all(round(s, 5) == s for s in shares)


def test_largest_kept_has_at_most_five_entries(home: Path) -> None:
    assert len(dupscan.scan_job(_make(home))["largest_kept"]) == 5


# --- repeats_earlier, describe_seconds, extra_seconds --------------------------------------------


def test_a_returning_screen_counts_one_repeat(home: Path) -> None:
    # Unique now: 0, 80, 120, 160 and 171 s. Only the base screen at 160 s matches an earlier one.
    assert dupscan.scan_job(_make(home))["repeats_earlier"] == 1


def test_describe_seconds_sums_the_stored_unique_frames(home: Path) -> None:
    assert dupscan.scan_job(_make(home))["describe_seconds"] == 20.0


def test_extra_seconds_uses_the_mean_of_the_same_kind(home: Path) -> None:
    # 80 s and 171 s were duplicates of 0 s and 160 s (kind code, ok frames 4 s and 8 s: mean 6 s);
    # 140 s (2 s) is a duplicate now.
    assert dupscan.scan_job(_make(home))["extra_seconds"] == 10.0


def test_extra_seconds_falls_back_to_the_overall_mean(home: Path) -> None:
    # No ok frame of kind code: the overall mean of the ok frames (slides 6 s and 2 s) is 4 s.
    job = _make(home, statuses={0: ("code", "failed", 4.0), 160_000: ("code", "failed", 8.0)})
    assert dupscan.scan_job(job)["extra_seconds"] == 4.0 + 4.0 - 2.0


# --- --sample and --seed -------------------------------------------------------------------------


def test_sample_lists_images_in_time_order(home: Path) -> None:
    sample = dupscan.scan_job(_make(home), sample=2)["sample"]
    assert [s["ms"] for s in sample] == [80_000, 171_000]
    assert [s["time"] for s in sample] == ["0:01:20", "0:02:51"]
    for entry in sample:
        assert Path(entry["at"]).is_file()
        assert Path(entry["was_duplicate_of"]).is_file()
        assert entry["share"] > 0.003
    assert Path(sample[0]["was_duplicate_of"]).name == "t00000000.jpg"
    assert Path(sample[1]["was_duplicate_of"]).name == "t00160000.jpg"


def test_sample_is_repeatable_and_limited(home: Path) -> None:
    job = _make(home)
    one = dupscan.scan_job(job, sample=1, seed=3)["sample"]
    assert len(one) == 1
    assert dupscan.scan_job(job, sample=1, seed=3)["sample"] == one
    assert len(dupscan.scan_job(job, sample=50)["sample"]) == 2


def test_no_sample_key_without_the_flag(home: Path) -> None:
    assert "sample" not in dupscan.scan_job(_make(home))
    assert dupscan.scan_job(_make(home, JOB_B), sample=0)["sample"] == []


# --- edges ---------------------------------------------------------------------------------------


def test_job_without_a_strip_still_applies_the_pixel_test(home: Path) -> None:
    result = dupscan.scan_job(_make(home, strip=None))
    assert result["strip_pairs"] == 0
    assert result["mask_cells"] == 0
    assert result["pixel_check"] is True
    # Nothing is masked, so the moving box at 60 s counts as a change.
    assert 60_000 in result["newly_unique"]
    assert 80_000 in result["newly_unique"]


def test_mask_over_half_of_the_picture_switches_the_pixel_check_off(home: Path) -> None:
    result = dupscan.scan_job(_make(home, strip=(0, 0, 63, 35)))
    assert result["mask_cells"] == 144
    assert result["pixel_check"] is False
    assert result["repeats_earlier"] == 0
    assert result["largest_kept"] == []  # no share is computed
    assert result["newly_unique"] == []  # the fingerprint rule is what is stored
    assert result["transient"] == []
    assert result["newly_duplicate"] == [140_000]
    assert result["extra_seconds"] == -2.0


def test_missing_keyframe_image_is_a_cli_error_naming_the_file(home: Path) -> None:
    job = _make(home)
    job.frame_path(40_000).unlink()
    with pytest.raises(CliError, match=r"t00040000\.jpg"):
        dupscan.scan_job(job)


# --- main ----------------------------------------------------------------------------------------


def test_main_prints_one_json_line_per_job(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _make(home, JOB_A)
    _make(home, JOB_B)
    assert dupscan.main([JOB_A, "bbbb"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert [json.loads(line)["job"] for line in lines] == [JOB_A, JOB_B]
    assert json.loads(lines[0])["newly_unique"] == [80_000, 171_000]


def test_main_passes_sample_and_seed(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _make(home)
    assert dupscan.main([JOB_A, "--sample", "1", "--seed", "3"]) == 0
    sample = json.loads(capsys.readouterr().out)["sample"]
    assert sample == dupscan.scan_job(Job(home / "jobs" / JOB_A), sample=1, seed=3)["sample"]


def test_main_unknown_job_exits_2(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _make(home)
    assert dupscan.main(["ffffffff"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: no job id starts with ffffffff")


def test_main_missing_keyframe_exits_2(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    job = _make(home)
    job.frame_path(40_000).unlink()
    assert dupscan.main([JOB_A]) == 2
    assert "t00040000.jpg" in capsys.readouterr().err


def test_the_job_folder_is_unchanged(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    job = _make(home)
    before = _digest(job.dir)
    assert dupscan.main([JOB_A, "--sample", "2"]) == 0
    capsys.readouterr()
    assert _digest(job.dir) == before
