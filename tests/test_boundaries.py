"""Tests for boundary precision, the boundary window and `bench/regroup.py` (offline)."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from analyze_video_axi.bench import evaluators as ev
from analyze_video_axi.bench import regroup
from analyze_video_axi.bench.golden import BoundaryItem, load_golden
from analyze_video_axi.contracts import CliError, DeadRange, Frame, Scene, Scenes, fmt_time
from helpers import make_job

# --- helpers -------------------------------------------------------------------------------------


def _scenes(starts: Sequence[int], end_ms: int = 600_000) -> Scenes:
    """Scenes at the given starts; each ends where the next starts."""
    ends = [*starts[1:], end_ms][: len(starts)]
    return {
        "scenes": [
            {
                "n": n,
                "start_ms": start,
                "end_ms": end,
                "kind": "slide",
                "title": "",
                "summary": "",
                "frames": [start],
                "status": "ok",
            }
            for n, (start, end) in enumerate(zip(starts, ends, strict=True), start=1)
        ]
    }


def _item(item_id: str, time_ms: int, tolerance_ms: int = 10_000) -> BoundaryItem:
    return BoundaryItem(item_id, time_ms, tolerance_ms)


def _golden_file(tmp_path: Path, **extra: Any) -> Path:
    data: dict[str, Any] = {
        "video": "v.mp4",
        "items": [{"type": "boundary", "id": "b1", "time": "0:02:00", "tolerance_s": 10}],
    }
    data.update(extra)
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# --- golden loader: boundaries_complete and boundary_window --------------------------------------


def test_boundaries_complete_defaults_to_false(tmp_path: Path) -> None:
    assert load_golden(_golden_file(tmp_path)).boundaries_complete is False


@pytest.mark.parametrize("value", [True, False])
def test_boundaries_complete_reads_a_boolean(tmp_path: Path, value: bool) -> None:
    golden = load_golden(_golden_file(tmp_path, boundaries_complete=value))
    assert golden.boundaries_complete is value


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_boundaries_complete_must_be_a_boolean(tmp_path: Path, value: object) -> None:
    path = _golden_file(tmp_path, boundaries_complete=value)
    with pytest.raises(CliError, match="boundaries_complete") as caught:
        load_golden(path)
    assert str(path) in caught.value.message


def test_boundary_window_defaults_to_none(tmp_path: Path) -> None:
    assert load_golden(_golden_file(tmp_path)).boundary_window is None


def test_boundary_window_is_read_as_milliseconds(tmp_path: Path) -> None:
    window = {"start": "1:00:00", "end": "1:25:00"}
    golden = load_golden(_golden_file(tmp_path, boundary_window=window))
    assert golden.boundary_window == (3_600_000, 5_100_000)


@pytest.mark.parametrize(
    "window",
    [
        {"start": "1:25:00", "end": "1:00:00"},
        {"start": "1:00:00", "end": "1:00:00"},
        {"start": "1:00:00", "end": "soon"},
        {"start": "1:00:00"},
        {"start": 3600, "end": 5100},
        "1:00:00-1:25:00",
    ],
)
def test_boundary_window_errors_name_the_file(tmp_path: Path, window: object) -> None:
    path = _golden_file(tmp_path, boundary_window=window)
    with pytest.raises(CliError, match="boundary_window") as caught:
        load_golden(path)
    assert str(path) in caught.value.message


# --- boundary_precision --------------------------------------------------------------------------


def test_precision_is_1_when_every_start_is_listed() -> None:
    scenes = _scenes([0, 120_000, 330_000])
    score = ev.boundary_precision(scenes, [_item("b1", 118_000), _item("b2", 335_000)])
    assert score.name == "boundary_precision"
    assert (score.value, score.hits, score.total) == (1.0, 2, 2)
    assert score.misses == ()


def test_precision_counts_an_extra_start_as_a_miss() -> None:
    scenes = _scenes([0, 120_000, 200_000, 330_000])
    score = ev.boundary_precision(scenes, [_item("b1", 120_000), _item("b2", 330_000)])
    assert score.value == pytest.approx(2 / 3)
    assert score.misses == ("scene start at 0:03:20: no boundary within tolerance",)


def test_precision_matches_two_starts_near_one_item_once() -> None:
    scenes = _scenes([0, 118_000, 124_000])
    score = ev.boundary_precision(scenes, [_item("b1", 120_000)])
    assert (score.hits, score.total, score.value) == (1, 2, 0.5)
    assert len(score.misses) == 1


def test_precision_takes_the_nearest_item_first() -> None:
    # 125 s is within both items; it takes b2 (nearest), so 112 s can still take b1.
    scenes = _scenes([0, 112_000, 125_000])
    items = [_item("b1", 105_000), _item("b2", 124_000)]
    assert ev.boundary_precision(scenes, items).value == 1.0


def test_precision_of_a_single_scene_is_none() -> None:
    score = ev.boundary_precision(_scenes([0]), [_item("b1", 120_000)])
    assert (score.value, score.total, score.hits) == (None, 0, 0)


def test_precision_without_items_misses_every_start() -> None:
    score = ev.boundary_precision(_scenes([0, 60_000, 90_000]), [])
    assert (score.value, score.hits, score.total) == (0.0, 0, 2)
    assert score.misses == (
        "scene start at 0:01:00: no boundary within tolerance",
        "scene start at 0:01:30: no boundary within tolerance",
    )


def test_precision_respects_the_tolerance_of_each_item() -> None:
    scenes = _scenes([0, 120_000, 330_000])
    items = [_item("tight", 125_000, 3_000), _item("loose", 345_000, 20_000)]
    score = ev.boundary_precision(scenes, items)
    assert score.hits == 1  # 330 s is 15 s from `loose` (20 s), 120 s is 5 s from `tight` (3 s)
    assert score.misses == ("scene start at 0:02:00: no boundary within tolerance",)


def test_precision_never_counts_the_first_scene() -> None:
    scenes = _scenes([0, 120_000])
    assert ev.boundary_precision(scenes, [_item("b0", 0)]).total == 1


# --- scenes_in_window ----------------------------------------------------------------------------


def _starts(scenes: Scenes) -> list[int]:
    return [s["start_ms"] for s in scenes["scenes"]]


def test_window_none_keeps_every_scene() -> None:
    scenes = _scenes([0, 100_000, 200_000])
    assert ev.scenes_in_window(scenes, None) is scenes


def test_window_keeps_the_covering_scene_and_the_starts_inside() -> None:
    scenes = _scenes([0, 50_000, 100_000, 150_000, 200_000, 250_000])
    window = ev.scenes_in_window(scenes, (120_000, 220_000))
    assert _starts(window) == [100_000, 150_000, 200_000]


def test_window_excludes_starts_on_either_edge() -> None:
    scenes = _scenes([0, 100_000, 150_000, 200_000, 250_000])
    window = ev.scenes_in_window(scenes, (100_000, 200_000))
    assert _starts(window) == [100_000, 150_000]  # 100 s covers the window start, 200 s is out


def test_window_before_the_first_scene_has_no_covering_scene() -> None:
    scenes = _scenes([60_000, 100_000, 200_000])
    assert _starts(ev.scenes_in_window(scenes, (30_000, 150_000))) == [60_000, 100_000]


def test_window_makes_the_covering_scene_the_first_not_a_boundary() -> None:
    scenes = _scenes([0, 100_000, 150_000, 300_000])
    window = ev.scenes_in_window(scenes, (120_000, 200_000))
    score = ev.boundary_precision(window, [_item("b1", 150_000)])
    assert (score.hits, score.total) == (1, 1)


# --- regroup_job ---------------------------------------------------------------------------------


def _fake_group(starts: Sequence[int], end_ms: int = 600_000) -> Any:
    scenes: list[Scene] = _scenes(starts, end_ms)["scenes"]

    def group(frames: Sequence[Frame], dead: Sequence[DeadRange]) -> list[Scene]:
        return scenes

    return group


NEW_STARTS = [60_000, 120_000, 150_000, 330_000, 420_000]


def test_regroup_job_reports_counts_and_new_starts(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)  # stored scene starts: 60000, 150000, 420000
    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", _fake_group(NEW_STARTS))
    result = regroup.regroup_job(job.load_frames(), [], job.load_scenes())
    assert result == {
        "scenes_before": 3,
        "scenes_after": 5,
        "growth": 0.6667,
        "shortest_s": 30.0,
        "starts_ms": NEW_STARTS,
        "new_starts_ms": [120_000, 330_000],
    }


def test_regroup_job_with_no_stored_scenes_has_no_growth(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", _fake_group([]))
    result = regroup.regroup_job(job.load_frames(), [], {"scenes": []})
    assert result["growth"] is None
    assert result["shortest_s"] is None


def test_regroup_job_calls_the_current_group_scenes(home: Path) -> None:
    job = make_job(home)
    result = regroup.regroup_job(job.load_frames(), job.load_deadair()["dead"], job.load_scenes())
    assert result["scenes_after"] == len(result["starts_ms"]) >= 1
    assert result["starts_ms"] == sorted(result["starts_ms"])
    assert set(result["new_starts_ms"]) <= set(result["starts_ms"])


# --- main ----------------------------------------------------------------------------------------


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, list[dict[str, Any]]]:
    code = regroup.main(argv)
    out = capsys.readouterr().out
    return code, [json.loads(line) for line in out.splitlines()]


def _boundary_golden(tmp_path: Path, **extra: Any) -> Path:
    items = [
        {"type": "boundary", "id": "b1", "time": "0:02:00", "tolerance_s": 10},
        {"type": "boundary", "id": "b2", "time": "0:05:30", "tolerance_s": 10},
        {"type": "boundary", "id": "b3", "time": "0:08:20", "tolerance_s": 10},
    ]
    return _golden_file(tmp_path, items=items, **extra)


def test_main_prints_the_fields_for_every_job(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    other = make_job(home, job_id="aaaa1111bbbb2222", n_scenes=2)
    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", _fake_group(NEW_STARTS))
    code, lines = _run([job.id, other.id[:6]], capsys)
    assert code == 0
    assert [line["job"] for line in lines] == [job.id, other.id]
    assert lines[0]["scenes_before"] == 3
    assert lines[1]["scenes_before"] == 2
    assert lines[0]["new_starts_ms"] == [120_000, 330_000]
    assert set(lines[0]) == {
        "job",
        "scenes_before",
        "scenes_after",
        "growth",
        "shortest_s",
        "starts_ms",
        "new_starts_ms",
    }


def test_main_golden_without_complete_flag_has_no_precision(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", _fake_group(NEW_STARTS))
    code, (line,) = _run([job.id, "--golden", str(_boundary_golden(tmp_path))], capsys)
    assert code == 0
    assert line["boundary_recall"] == pytest.approx(2 / 3)
    assert len(line["recall_misses"]) == 1
    assert line["recall_misses"][0].startswith("b3:")
    assert line["boundary_precision"] is None


def test_main_golden_with_complete_flag_scores_precision(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", _fake_group(NEW_STARTS))
    golden = _boundary_golden(tmp_path, boundaries_complete=True)
    _, (line,) = _run([job.id, "--golden", str(golden)], capsys)
    # starts after the first: 120, 150, 330, 420 s; only 120 and 330 s are listed
    assert line["boundary_precision"] == 0.5
    assert line["precision_misses"] == [
        "scene start at 0:02:30: no boundary within tolerance",
        "scene start at 0:07:00: no boundary within tolerance",
    ]


def test_main_golden_window_limits_both_scores(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", _fake_group(NEW_STARTS))
    window = {"start": "0:01:30", "end": "0:05:00"}
    golden = _boundary_golden(tmp_path, boundaries_complete=True, boundary_window=window)
    _, (line,) = _run([job.id, "--golden", str(golden)], capsys)
    # scenes in the window: 60 s (covers the start), 120 s, 150 s; the 330 s start is outside
    assert line["boundary_recall"] == pytest.approx(1 / 3)
    assert line["boundary_precision"] == 0.5
    assert line["precision_misses"] == ["scene start at 0:02:30: no boundary within tolerance"]


def test_main_golden_applies_to_every_job(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    other = make_job(home, job_id="aaaa1111bbbb2222")
    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", _fake_group(NEW_STARTS))
    _, lines = _run([job.id, other.id, "--golden", str(_boundary_golden(tmp_path))], capsys)
    assert [line["boundary_recall"] for line in lines] == [pytest.approx(2 / 3)] * 2


NEW_UNIQUE_STARTS = [60_000, 90_000, 120_000, 240_000, 330_000, 510_000]


def test_main_sample_is_repeatable_and_bounded(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)  # stored starts 60000, 150000, 420000
    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", _fake_group(NEW_UNIQUE_STARTS))
    _, (first,) = _run([job.id, "--sample", "3"], capsys)
    _, (second,) = _run([job.id, "--sample", "3", "--seed", "7"], capsys)
    assert first["sample"] == second["sample"]
    assert len(first["sample"]) == 3
    new = set(first["new_starts_ms"])
    assert new == {90_000, 120_000, 240_000, 330_000, 510_000}
    assert {entry["ms"] for entry in first["sample"]} <= new
    assert [e["ms"] for e in first["sample"]] == sorted(e["ms"] for e in first["sample"])
    unique = [60_000, 90_000, 120_000, 150_000, 240_000, 330_000, 420_000, 510_000]
    for entry in first["sample"]:
        before = unique[unique.index(entry["ms"]) - 1]
        assert entry["before"] == str(job.frame_path(before))  # skips the duplicate at 105000
        assert entry["at"] == str(job.frame_path(entry["ms"]))
        assert Path(entry["before"]).is_file()
        assert Path(entry["at"]).is_file()
    assert first["sample"][0]["time"] == fmt_time(first["sample"][0]["ms"])


def test_main_sample_larger_than_the_new_starts_returns_them_all(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", _fake_group(NEW_UNIQUE_STARTS))
    _, (line,) = _run([job.id, "--sample", "50"], capsys)
    assert [e["ms"] for e in line["sample"]] == line["new_starts_ms"]


def test_main_sample_seed_changes_the_choice(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", _fake_group(NEW_UNIQUE_STARTS))
    chosen = {
        tuple(
            e["ms"]
            for e in _run([job.id, "--sample", "2", "--seed", str(s)], capsys)[1][0]["sample"]
        )
        for s in range(10)
    }
    assert len(chosen) > 1


def test_main_without_sample_has_no_sample_key(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    _, (line,) = _run([job.id], capsys)
    assert "sample" not in line


def test_main_missing_deadair_means_no_dead_air(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    seen: list[Sequence[DeadRange]] = []

    def group(frames: Sequence[Frame], dead: Sequence[DeadRange]) -> list[Scene]:
        seen.append(dead)
        return _scenes(NEW_STARTS)["scenes"]

    job.path("deadair").unlink()
    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", group)
    code, _ = _run([job.id], capsys)
    assert code == 0
    assert seen == [[]]


def test_main_passes_the_stored_dead_air(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    seen: list[Sequence[DeadRange]] = []

    def group(frames: Sequence[Frame], dead: Sequence[DeadRange]) -> list[Scene]:
        seen.append(dead)
        return _scenes(NEW_STARTS)["scenes"]

    monkeypatch.setattr(regroup.scenes_stage, "group_scenes", group)
    _run([job.id], capsys)
    assert seen == [[{"start_ms": 0, "end_ms": 60_000, "reason": "silence"}]]


def test_main_unknown_job_is_exit_2(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_job(home)
    assert regroup.main(["ffff0000"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no job id starts with ffff0000" in captured.err


def test_main_bad_golden_is_exit_2(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    golden = _boundary_golden(tmp_path, boundaries_complete="yes")
    assert regroup.main([job.id, "--golden", str(golden)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "boundaries_complete" in captured.err


def test_main_job_without_scenes_is_exit_2(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    job = make_job(home, status="running")
    assert regroup.main([job.id]) == 2
    assert "scenes.json is not available" in capsys.readouterr().err


def test_main_writes_nothing_to_the_job(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    before = {p: p.read_bytes() for p in job.dir.rglob("*") if p.is_file()}
    golden = _boundary_golden(tmp_path, boundaries_complete=True)
    assert regroup.main([job.id, "--golden", str(golden), "--sample", "5"]) == 0
    capsys.readouterr()
    after = {p: p.read_bytes() for p in job.dir.rglob("*") if p.is_file()}
    assert after == before
