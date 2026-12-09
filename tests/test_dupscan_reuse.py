"""Tests for the `reuse*` keys of `bench/dupscan.py`: reuse pairs, agreement, stored `same_as`."""

import hashlib
import json
from difflib import SequenceMatcher
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from analyze_video_axi.bench import dupscan
from analyze_video_axi.contracts import CliError, Frame, Job, write_json
from analyze_video_axi.media.dedup import REUSE_MAX

JOB_ID = "cccc0000cccc0000"
LINES = [(40, 300), (80, 420), (120, 260), (160, 380), (200, 200)]
POINTER = (300, 300, 309, 309)

# (ms, picture, stored duplicate_of): A, B, A (pointer), C, B (pointer), A (pointer) again.
SCENES: list[tuple[int, str, int | None]] = [
    (0, "a", None),
    (20_000, "b", None),
    (40_000, "a+pointer", None),  # A returns, quiet interval: reuses 0
    (41_000, "a+pointer", 40_000),  # a plain duplicate: never a reuse
    (60_000, "c", None),
    (70_000, "b+pointer", None),  # B returns, quiet interval: reuses 20 s
    (80_000, "a+pointer", None),  # A returns, but the strip moves after it: described
]
Answers = dict[int, tuple[str, str, float]]
# ms -> (kind, text, seconds); every unique frame holds a model answer unless a test removes it.
ANSWERS: Answers = {
    0: ("code", "def main(): pass", 4.0),
    20_000: ("slide", "Agenda for today", 6.0),
    40_000: ("code", "def main(): pass", 3.0),
    60_000: ("slide", "Thanks everyone", 5.0),
    70_000: ("code", "completely different words here", 2.0),
    80_000: ("code", "def main(): pass", 7.0),
}
PAIRS = [[40_000, 0], [70_000, 20_000]]
LOW_SIMILARITY = SequenceMatcher(
    None, ANSWERS[70_000][1], ANSWERS[20_000][1].lower(), autojunk=False
).ratio()
EMPTY_AGREEMENT: dict[str, object] = {
    "pairs": 0,
    "kind_equal": 0,
    "text_median": None,
    "text_low": [],
}


def _picture(path: Path, name: str) -> None:
    dark = name.startswith("b")
    image = Image.new("RGB", (640, 360), (30, 30, 30) if dark else (255, 255, 255))
    draw = ImageDraw.Draw(image)
    ink = (230, 230, 230) if dark else (30, 30, 30)
    if name.startswith(("a", "b")):
        for y, length in LINES:
            draw.rectangle((20, y, 20 + length, y + 8), fill=ink)
    else:
        draw.rectangle((100, 60, 540, 300), fill=(200, 40, 40))
    if name.endswith("+pointer"):
        draw.rectangle(POINTER, fill=ink)
    image.save(path, "JPEG", quality=95)


def _strip(folder: Path, *, moving_from: int) -> None:
    """50 strip frames (64x36); from `moving_from` ms on the whole picture flickers."""
    folder.mkdir(parents=True)
    for i in range(50):
        level = (40 if i % 2 else 210) if i * 2000 >= moving_from else 128
        Image.new("L", (64, 36), level).save(folder / f"s{i * 2000:08d}.jpg", "JPEG", quality=95)


def _row(ms: int, dup_of: int | None, answers: Answers) -> Frame:
    answered = ms in answers and dup_of is None
    kind, text, seconds = answers[ms] if answered else ("", "", 0.0)
    return {
        "ms": ms,
        "file": f"frames/t{ms:08d}.jpg",
        "duplicate_of": dup_of,
        "end_ms": ms + 1000,
        "activity": 0.0,
        "status": "ok" if answered else "pending",
        "kind": kind,
        "title": "",
        "description": "",
        "text": text,
        "motion": "",
        "raw": "{}" if answered else "",
        "seconds": seconds,
    }


def _make(
    home: Path,
    *,
    moving_from: int = 80_000,
    answers: Answers | None = None,
    stored: dict[int, int | None] | None = None,
    deadair: bool = True,
) -> Job:
    """A job under `home/jobs`: the keyframes of `SCENES`, a strip that moves from `moving_from`."""
    job = Job(home / "jobs" / JOB_ID)
    (job.dir / "frames").mkdir(parents=True)
    write_json(job.dir / "manifest.json", {"id": JOB_ID, "stages": {}})
    given = ANSWERS if answers is None else answers
    rows: list[Frame] = []
    for ms, name, dup_of in SCENES:
        _picture(job.frame_path(ms), name)
        row = _row(ms, dup_of, given)
        if stored is not None:
            row["same_as"] = stored.get(ms)
        rows.append(row)
    job.save("frames", {"strip_step_ms": 2000, "cap_hit": False, "frames": rows})
    if deadair:
        job.save("deadair", {"kept": [{"start_ms": 0, "end_ms": 100_000}]})
    _strip(job.dir / "work" / "strip", moving_from=moving_from)
    return job


def _digest(folder: Path) -> dict[str, str]:
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


# --- reuse, reuse_active, reuse_pairs, reuse_seconds (4.1) ---------------------------------------


def test_the_new_keys_follow_the_old_ones_in_order(home: Path) -> None:
    keys = list(dupscan.scan_job(_make(home), sample=1, reuse_sample=1))
    assert keys[-9:] == [
        "reuse",
        "reuse_active",
        "reuse_pairs",
        "reuse_seconds",
        "reuse_agreement",
        "reuse_stored",
        "reuse_flips",
        "sample",
        "reuse_sample",
    ]


def test_quiet_returns_are_pairs_and_the_active_return_is_counted_apart(home: Path) -> None:
    result = dupscan.scan_job(_make(home))
    assert result["pixel_check"] is True
    assert result["unique_after"] == 6  # the 41 s frame is a duplicate
    assert result["reuse_pairs"] == PAIRS
    assert result["reuse"] == 2
    assert result["reuse_active"] == 1  # 80 s shows screen A again, but its interval is active


def test_nothing_is_active_when_the_strip_stays_still(home: Path) -> None:
    result = dupscan.scan_job(_make(home, moving_from=10**9))
    assert result["reuse_pairs"] == [*PAIRS, [80_000, 0]]
    assert result["reuse_active"] == 0


def test_reuse_seconds_sums_only_frames_with_a_stored_answer(home: Path) -> None:
    assert dupscan.scan_job(_make(home))["reuse_seconds"] == 5.0  # 3.0 + 2.0
    answers = {ms: v for ms, v in ANSWERS.items() if ms != 70_000}
    assert dupscan.scan_job(_make(home / "x", answers=answers))["reuse_seconds"] == 3.0


def test_a_copy_with_an_empty_raw_holds_no_answer(home: Path) -> None:
    job = _make(home)
    document = job.load_frames()
    for row in document["frames"]:
        if row["ms"] == 70_000:
            row["raw"] = ""  # what the describe stage stores for a copied answer
    job.save("frames", document)
    assert dupscan.scan_job(job)["reuse_seconds"] == 3.0


def test_without_pixel_check_nothing_is_reused(home: Path) -> None:
    result = dupscan.scan_job(_make(home, moving_from=0))
    assert result["pixel_check"] is False
    assert result["reuse"] == 0
    assert result["reuse_active"] == 0
    assert result["reuse_pairs"] == []
    assert result["reuse_seconds"] == 0.0
    assert result["reuse_agreement"] == EMPTY_AGREEMENT


# --- reuse_agreement (4.2) -----------------------------------------------------------------------


def test_agreement_counts_kind_and_text_of_answered_pairs(home: Path) -> None:
    agreement = dupscan.scan_job(_make(home))["reuse_agreement"]
    # 40 s equals 0 s (kind and text); 70 s has another kind and unrelated text.
    assert LOW_SIMILARITY < 0.5
    assert agreement["pairs"] == 2
    assert agreement["kind_equal"] == 1
    assert agreement["text_median"] == pytest.approx((1.0 + LOW_SIMILARITY) / 2, abs=0.001)
    assert agreement["text_low"] == [70_000]


def test_agreement_ignores_case_and_whitespace(home: Path) -> None:
    answers = {**ANSWERS, 40_000: ("code", "DEF  main():\n pass", 3.0)}
    agreement = dupscan.scan_job(_make(home, answers=answers))["reuse_agreement"]
    assert agreement["pairs"] == 2
    assert agreement["text_low"] == [70_000]
    assert agreement["text_median"] == pytest.approx((1.0 + LOW_SIMILARITY) / 2, abs=0.001)


def test_a_pair_with_an_unanswered_frame_is_left_out(home: Path) -> None:
    answers = {ms: v for ms, v in ANSWERS.items() if ms != 70_000}
    agreement = dupscan.scan_job(_make(home, answers=answers))["reuse_agreement"]
    assert agreement == {"pairs": 1, "kind_equal": 1, "text_median": 1.0, "text_low": []}
    no_sources = {ms: v for ms, v in ANSWERS.items() if ms not in (0, 20_000)}
    result = dupscan.scan_job(_make(home / "x", answers=no_sources))
    assert result["reuse_agreement"] == EMPTY_AGREEMENT


def test_two_empty_texts_agree_fully(home: Path) -> None:
    answers = {**ANSWERS, 0: ("code", "", 4.0), 40_000: ("code", "", 3.0)}
    agreement = dupscan.scan_job(_make(home, answers=answers))["reuse_agreement"]
    assert agreement["pairs"] == 2
    assert agreement["text_low"] == [70_000]  # the empty pair is not low
    assert agreement["text_median"] == pytest.approx((1.0 + LOW_SIMILARITY) / 2, abs=0.001)


# --- reuse_stored and reuse_flips (4.3) ----------------------------------------------------------


def test_stored_values_equal_to_the_recomputed_ones_report_no_flips(home: Path) -> None:
    result = dupscan.scan_job(_make(home, stored={40_000: 0, 70_000: 20_000}))
    assert result["reuse_stored"] == result["reuse"] == 2
    assert result["reuse_flips"] == []


def test_a_changed_stored_value_is_listed(home: Path) -> None:
    result = dupscan.scan_job(_make(home, stored={40_000: 0, 70_000: 0}))
    assert result["reuse_stored"] == 2
    assert result["reuse_flips"] == [70_000]
    missing = dupscan.scan_job(_make(home / "x", stored={40_000: 0}))
    assert missing["reuse_stored"] == 1
    assert missing["reuse_flips"] == [70_000]
    extra = dupscan.scan_job(_make(home / "y", stored={40_000: 0, 70_000: 20_000, 80_000: 0}))
    assert extra["reuse_flips"] == [80_000]


def test_a_job_without_the_field_reports_zero_and_no_flips(home: Path) -> None:
    result = dupscan.scan_job(_make(home))
    assert result["reuse"] == 2
    assert result["reuse_stored"] == 0
    assert result["reuse_flips"] == []


# --- --reuse-sample (4.4) ------------------------------------------------------------------------


def test_reuse_sample_lists_the_pairs_with_images_and_shares(home: Path) -> None:
    sample = dupscan.scan_job(_make(home), reuse_sample=2)["reuse_sample"]
    assert [[e["ms"], e["same_as"]] for e in sample] == PAIRS
    assert [e["time"] for e in sample] == ["0:00:40", "0:01:10"]
    for entry in sample:
        assert Path(entry["at"]).is_file()
        assert Path(entry["same_as_at"]).is_file()
        assert 0 < entry["share"] <= REUSE_MAX
        assert round(entry["share"], 5) == entry["share"]
    assert Path(sample[1]["same_as_at"]).name == "t00020000.jpg"
    assert [e["kind_equal"] for e in sample] == [True, False]
    assert sample[0]["text_similarity"] == 1.0
    assert 0 <= sample[1]["text_similarity"] < 0.5


def test_reuse_sample_leaves_kind_and_text_null_without_both_answers(home: Path) -> None:
    answers = {ms: v for ms, v in ANSWERS.items() if ms != 70_000}
    sample = dupscan.scan_job(_make(home, answers=answers), reuse_sample=2)["reuse_sample"]
    assert sample[1]["kind_equal"] is None
    assert sample[1]["text_similarity"] is None
    assert sample[0]["kind_equal"] is True


def test_reuse_sample_is_repeatable_limited_and_time_ordered(home: Path) -> None:
    job = _make(home, moving_from=10**9)  # three pairs
    one = dupscan.scan_job(job, reuse_sample=1, seed=3)["reuse_sample"]
    assert len(one) == 1
    assert dupscan.scan_job(job, reuse_sample=1, seed=3)["reuse_sample"] == one
    two = dupscan.scan_job(job, reuse_sample=2, seed=5)["reuse_sample"]
    assert [e["ms"] for e in two] == sorted(e["ms"] for e in two)
    assert len(dupscan.scan_job(job, reuse_sample=50)["reuse_sample"]) == 3


def test_reuse_sample_is_empty_without_pairs_and_absent_without_the_option(home: Path) -> None:
    assert "reuse_sample" not in dupscan.scan_job(_make(home))
    job = _make(home / "x", moving_from=0)
    assert dupscan.scan_job(job, reuse_sample=3)["reuse_sample"] == []


# --- edges (4.5) ---------------------------------------------------------------------------------


def test_a_job_without_deadair_is_a_cli_error(home: Path) -> None:
    job = _make(home, deadair=False)
    with pytest.raises(CliError, match=r"deadair\.json"):
        dupscan.scan_job(job)


def test_main_without_deadair_exits_2(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _make(home, deadair=False)
    assert dupscan.main([JOB_ID]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: deadair.json is not available: stage deadair is unknown")


def test_main_passes_reuse_sample_and_seed(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    job = _make(home, moving_from=10**9)
    assert dupscan.main([JOB_ID, "--reuse-sample", "1", "--seed", "3"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["reuse_sample"] == dupscan.scan_job(job, reuse_sample=1, seed=3)["reuse_sample"]
    assert "sample" not in report


def test_the_job_folder_is_unchanged_by_every_option(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = _make(home, stored={40_000: 0})
    before = _digest(job.dir)
    assert dupscan.main([JOB_ID, "--sample", "2", "--reuse-sample", "2"]) == 0
    capsys.readouterr()
    assert _digest(job.dir) == before
