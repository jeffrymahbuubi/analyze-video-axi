"""Tests for the benchmark harness (U13): golden loader, evaluators, scoring run, judge sheet.

Everything scores the fixed synthetic job of `make_job`; indexing and lookups are stubbed.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import analyze_video_axi.bench.__main__ as bench_main
from analyze_video_axi.bench import (
    BARS,
    Bar,
    Inputs,
    bar_status,
    check_lookups,
    evaluate_job,
    make_judge_sheet,
    render_report,
)
from analyze_video_axi.bench import evaluators as ev
from analyze_video_axi.bench.golden import TEMPLATE, load_cuts, load_golden
from analyze_video_axi.contracts import CliError, Job, read_json, write_json
from analyze_video_axi.media.ffmpeg import ffprobe_bin, run_tool
from analyze_video_axi.store import job_id_for
from helpers import make_job, make_video

# --- golden loader -------------------------------------------------------------------------------


def _write(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_template_is_a_valid_golden_file(tmp_path: Path) -> None:
    golden = load_golden(_write(tmp_path / "g.json", TEMPLATE))
    assert golden.video == "slice.mp4"
    assert len(golden.items) == 7
    assert golden.text[0].time_ms == 12_000
    assert golden.text[0].strings == ("def parse(line):", "Agenda")
    assert golden.boundary[0].tolerance_ms == 10_000
    assert golden.question[0].modality == "screen"


def _bad(**patch: Any) -> dict[str, Any]:
    item: dict[str, Any] = {"type": "kind", "id": "k1", "time": "0:00:12", "kind": "code"}
    item.update(patch)
    return {"video": "v.mp4", "items": [item]}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_bad(time="0:1:2"), "H:MM:SS"),
        (_bad(time=12), "H:MM:SS"),
        (_bad(kind="poster"), "`kind` must be one of"),
        (_bad(type="mystery"), "unknown type"),
        (_bad(kind=None), "non-empty string"),
        (
            {"video": "v.mp4", "items": [{"type": "speech", "start": "0:00:30", "end": "0:00:10"}]},
            "later than",
        ),
        (
            {"video": "v.mp4", "items": [{"type": "speech", "start": "0:00:10", "end": "0:00:30"}]},
            "`terms`",
        ),
        (
            {"video": "v.mp4", "items": [{"type": "motion", "start": "0:00:10", "end": "0:00:30"}]},
            "true or false",
        ),
        (
            {
                "video": "v.mp4",
                "items": [
                    {
                        "type": "question",
                        "question": "q",
                        "keywords": ["a"],
                        "modality": "smell",
                        "start": "0:00:10",
                        "end": "0:00:30",
                    }
                ],
            },
            "`modality` must be one of",
        ),
        (
            {
                "video": "v.mp4",
                "items": [{"type": "boundary", "time": "0:00:10", "tolerance_s": -1}],
            },
            "tolerance_s",
        ),
        ({"video": "v.mp4", "items": []}, "non-empty list"),
        ({"items": [{"type": "kind"}]}, "`video`"),
        ({"video": "v.mp4", "items": ["x"]}, "must be an object"),
    ],
)
def test_invalid_golden_item_names_file_and_item(
    tmp_path: Path, data: dict[str, Any], message: str
) -> None:
    path = _write(tmp_path / "g.json", data)
    with pytest.raises(CliError) as err:
        load_golden(path)
    assert message in err.value.message
    assert str(path) in err.value.message
    assert err.value.help


def test_duplicate_item_id_rejected(tmp_path: Path) -> None:
    data = _bad()
    data["items"].append(dict(data["items"][0]))
    with pytest.raises(CliError, match="duplicate item id"):
        load_golden(_write(tmp_path / "g.json", data))


def test_unreadable_golden_files(tmp_path: Path) -> None:
    with pytest.raises(CliError, match="cannot read"):
        load_golden(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{nope", encoding="utf-8")
    with pytest.raises(CliError, match="not valid JSON"):
        load_golden(broken)
    listing = _write(tmp_path / "list.json", [])
    with pytest.raises(CliError, match="JSON object"):
        load_golden(listing)


def test_load_cuts_reads_removed_ranges_in_ms(tmp_path: Path) -> None:
    cuts = _write(
        tmp_path / "cuts.json",
        {"removed": [{"start_s": 0.0, "end_s": 921.3}, {"start_s": 3423.6, "end_s": 3763.0}]},
    )
    assert load_cuts(cuts) == [(0, 921_300), (3_423_600, 3_763_000)]
    with pytest.raises(CliError, match="start_s and end_s"):
        load_cuts(_write(tmp_path / "bad.json", {"removed": [{"start_s": 1}]}))


# --- evaluators (make_job frames at 60/90/120/150/240/330/420/510 s) ----------------------------


@pytest.fixture
def job(home: Path) -> Job:
    return make_job(home)


def _golden(tmp_path: Path, items: list[dict[str, Any]]) -> Any:
    return load_golden(_write(tmp_path / "g.json", {"video": "workshop.mp4", "items": items}))


def test_text_recall(job: Job, tmp_path: Path) -> None:
    frames = job.load_frames()
    ok = _golden(
        tmp_path,
        [{"type": "text", "id": "a", "time": "0:01:05", "strings": ["agenda", "  GOALS "]}],
    ).text
    assert ev.text_recall(frames, ok).value == 1.0
    # the newline between "Day 1: parsing" and "Day 2: testing" is whitespace-normalised
    multi = _golden(
        tmp_path,
        [{"type": "text", "id": "m", "time": "0:01:30", "strings": ["parsing day 2"]}],
    ).text
    assert ev.text_recall(frames, multi).value == 1.0
    bad = _golden(
        tmp_path,
        [
            {"type": "text", "id": "b", "time": "0:01:05", "strings": ["Agenda", "banana"]},
            {"type": "text", "id": "c", "time": "0:00:30", "strings": ["Agenda"]},  # dead air
        ],
    ).text
    score = ev.text_recall(frames, bad)
    assert (score.hits, score.total) == (1, 3)
    assert score.misses == ("b: 'banana'", "c: 'Agenda'")


def test_kind_accuracy(job: Job, tmp_path: Path) -> None:
    items = _golden(
        tmp_path,
        [
            {"type": "kind", "id": "a", "time": "0:02:05", "kind": "code"},
            {"type": "kind", "id": "b", "time": "0:03:00", "kind": "terminal"},
            {"type": "kind", "id": "c", "time": "0:02:05", "kind": "slide"},
        ],
    ).kind
    score = ev.kind_accuracy(job.load_frames(), items)
    assert (score.hits, score.total) == (2, 3)
    assert score.misses == ("c: expected slide, got code",)


def test_speech_recall(job: Job, tmp_path: Path) -> None:
    items = _golden(
        tmp_path,
        [
            {
                "type": "speech",
                "id": "a",
                "start": "0:04:00",
                "end": "0:04:40",
                "terms": ["Parse function", "here is"],
            }
        ],
    ).speech
    assert ev.speech_recall(job.load_transcript(), items).value == 1.0
    failing = _golden(
        tmp_path,
        [
            {
                "type": "speech",
                "id": "b",
                "start": "0:04:00",
                "end": "0:04:40",
                "terms": ["parse", "banana", "tests"],  # "tests" is spoken, but in another window
            }
        ],
    ).speech
    score = ev.speech_recall(job.load_transcript(), failing)
    assert (score.hits, score.total) == (1, 3)
    assert score.misses == ("b: 'banana'", "b: 'tests'")


def test_motion_f1(job: Job, tmp_path: Path) -> None:
    frames = job.load_frames()  # only the 120 s frame (to 150 s) carries motion text
    both = _golden(
        tmp_path,
        [
            {"type": "motion", "id": "a", "start": "0:02:00", "end": "0:02:30", "active": True},
            {"type": "motion", "id": "b", "start": "0:01:00", "end": "0:01:30", "active": False},
        ],
    ).motion
    assert ev.motion_f1(frames, both).value == 1.0
    wrong = _golden(
        tmp_path,
        [
            {"type": "motion", "id": "a", "start": "0:01:00", "end": "0:01:30", "active": True},
            {"type": "motion", "id": "b", "start": "0:02:00", "end": "0:02:30", "active": False},
        ],
    ).motion
    score = ev.motion_f1(frames, wrong)
    assert score.value == 0.0
    assert len(score.misses) == 2
    only_static = _golden(
        tmp_path,
        [{"type": "motion", "id": "s", "start": "0:01:00", "end": "0:01:30", "active": False}],
    ).motion
    assert ev.motion_f1(frames, only_static).value == 1.0
    assert ev.motion_f1(frames, []).value is None


def test_boundary_recall(job: Job, tmp_path: Path) -> None:
    items = _golden(
        tmp_path,
        [
            {"type": "boundary", "id": "a", "time": "0:02:35"},  # scene 2 starts at 150 s
            {"type": "boundary", "id": "b", "time": "0:03:20"},  # 50 s from the nearest start
            {"type": "boundary", "id": "c", "time": "0:03:20", "tolerance_s": 60},
        ],
    ).boundary
    score = ev.boundary_recall(job.load_scenes(), items)
    assert (score.hits, score.total) == (2, 3)
    assert "50.0 s away" in score.misses[0]


def test_sound_recall(job: Job, tmp_path: Path) -> None:
    items = _golden(
        tmp_path,
        [
            {"type": "sound", "id": "a", "start": "0:03:15", "end": "0:03:35", "label": "applause"},
            {"type": "sound", "id": "b", "start": "0:03:15", "end": "0:03:35", "label": "laughter"},
            {"type": "sound", "id": "c", "start": "0:00:10", "end": "0:00:20", "label": "applause"},
        ],
    ).sound
    score = ev.sound_recall(job.load_sounds(), items)
    assert (score.hits, score.total) == (1, 3)
    assert score.misses == ("b: no 'laughter' event", "c: no 'applause' event")


def test_answerable_by_modality(job: Job, tmp_path: Path) -> None:
    window = {"start": "0:04:00", "end": "0:04:40"}
    items = _golden(
        tmp_path,
        [
            {"type": "question", "id": "s", "question": "Which function?", "modality": "speech",
             "keywords": ["parse", "function"], **window},
            {"type": "question", "id": "t", "question": "Which page?", "modality": "screen",
             "keywords": ["parser", "reference"], **window},
            {"type": "question", "id": "x", "question": "Unknown?", "modality": "visual",
             "keywords": ["quantum"], **window},
        ],
    ).question  # fmt: skip
    result = ev.answerable(
        job.load_transcript(), job.load_frames(), job.load_sounds(), job.load_scenes(), items
    )
    assert (result.total, result.speech_only, result.full) == (3, 1, 2)
    assert result.by_modality["speech"] == {"total": 1, "speech_only": 1, "full": 1}
    assert result.by_modality["screen"] == {"total": 1, "speech_only": 0, "full": 1}
    assert result.missed_full == ("x: Unknown?",)


def test_deadair_iou() -> None:
    assert ev.deadair_iou([(0, 60_000)], [(0, 60_000)]).value == 1.0
    assert ev.deadair_iou([(0, 120_000)], [(0, 60_000)]).value == 0.5
    assert ev.deadair_iou([(0, 10_000)], [(20_000, 30_000)]).value == 0.0
    assert ev.deadair_iou([], []).value == 1.0
    overlapping = ev.deadair_iou([(0, 10_000), (5_000, 20_000)], [(0, 20_000)])
    assert overlapping.value == 1.0


def test_nothing_in_dead_air(job: Job) -> None:
    args = (job.load_frames(), job.load_transcript(), job.load_sounds())
    clean = ev.nothing_in_dead_air(*args, [(0, 60_000)])
    assert clean.value == 1.0
    assert clean.total == 8 + 12 + 2
    dirty = ev.nothing_in_dead_air(*args, [(0, 100_000)])
    assert dirty.value is not None
    assert dirty.value < 1.0
    assert "frame at 60000 ms" in dirty.misses
    # a 2 s inset (keyframe snap) forgives an edge item that sits just inside the range
    assert ev.nothing_in_dead_air(*args, [(0, 61_000)], inset_ms=2000).value == 1.0


def test_latency_stats(job: Job) -> None:
    stats = ev.latency_stats(job.load_frames(), job.manifest(), 540_000)
    assert (stats.frame_p50_s, stats.frame_p95_s, stats.frames_timed) == (3.5, 3.5, 8)
    assert stats.total_s == pytest.approx(144.4)
    assert stats.rtf == pytest.approx(144.4 / 540)
    slow = ev.latency_stats(job.load_frames(), job.manifest(), 100_000)
    assert slow.rtf is not None
    assert slow.rtf > 1
    frames = job.load_frames()
    for i, frame in enumerate(f for f in frames["frames"] if f["duplicate_of"] is None):
        frame["seconds"] = float(i + 1)  # 1..8 s
    spread = ev.latency_stats(frames, job.manifest(), 540_000)
    assert (spread.frame_p50_s, spread.frame_p95_s) == (4.0, 8.0)


def test_failed_frame_rate_and_vram_and_scene_delta(home: Path) -> None:
    good = make_job(home)
    assert ev.failed_frame_rate(good.load_frames()).value == 0.0
    partial = make_job(home, status="partial", job_id="aaaa1111bbbb2222")
    assert ev.failed_frame_rate(partial.load_frames()).value == 1 / 8
    assert ev.peak_vram_mb(good.manifest()) == 9800
    assert ev.scene_count_delta(11, 10).value == pytest.approx(0.1)
    assert ev.scene_count_delta(20, 10).value == 1.0


# --- bars ----------------------------------------------------------------------------------------


def test_bar_status() -> None:
    low = Bar("x", "x", ">=", 0.8)
    high = Bar("y", "y", "<=", 0.02)
    assert bar_status(low, 0.8) == "met"
    assert bar_status(low, 0.79) == "missed"
    assert bar_status(high, 0.02) == "met"
    assert bar_status(high, 0.03) == "missed"
    assert bar_status(low, None) == "n/a"
    assert bar_status(low, 0.9, pending=True) == "pending"
    assert {b.key for b in BARS} >= {"text_recall", "deadair_iou", "peak_vram_gb"}


# --- lookup budget -------------------------------------------------------------------------------


def test_check_lookups_counts_pages_and_flags_overflow(job: Job) -> None:
    seen: list[list[str]] = []

    def small(args: Sequence[str]) -> str:
        seen.append(list(args))
        return "x" * 100

    ok = check_lookups(job, small, ["parse function"])
    # 1 scenes page + 3 scenes x (scene + frames + transcript) + sounds + 1 search
    assert ok["checked"] == 1 + 9 + 1 + 1
    assert ok["within_budget"] == ok["checked"]
    assert ["search", job.id, "parse function"] in seen
    assert ["frames", job.id, "--scene", "1", "--offset", "0"] in seen

    def big(args: Sequence[str]) -> str:
        if args[0] == "sounds":
            raise CliError("boom")
        return "x" * 20_000 if args[0] == "scenes" else "ok"

    bad = check_lookups(job, big)
    assert bad["within_budget"] == bad["checked"] - 2
    assert bad["over_budget"] == ["scenes --offset 0: 5000 tokens"]
    assert bad["failures"] == ["sounds: boom"]


# --- run, judge sheet, report --------------------------------------------------------------------


def _full_golden(tmp_path: Path) -> Path:
    items: list[dict[str, Any]] = [
        {"type": "text", "id": "t", "time": "0:01:05", "strings": ["Agenda"]},
        {"type": "kind", "id": "k", "time": "0:02:05", "kind": "code"},
        {"type": "speech", "id": "s", "start": "0:04:00", "end": "0:04:40", "terms": ["parse"]},
        {"type": "motion", "id": "m", "start": "0:02:00", "end": "0:02:30", "active": True},
        {"type": "boundary", "id": "b", "time": "0:02:35"},
        {"type": "sound", "id": "n", "start": "0:03:15", "end": "0:03:35", "label": "applause"},
        {"type": "question", "id": "q", "question": "Which page?", "modality": "screen",
         "keywords": ["reference"], "start": "0:04:00", "end": "0:04:40"},
    ]  # fmt: skip
    return _write(tmp_path / "g.json", {"video": "workshop.mp4", "items": items})


def _cuts(tmp_path: Path) -> Path:
    return _write(tmp_path / "cuts.json", {"removed": [{"start_s": 0.0, "end_s": 60.0}]})


def _status(results: dict[str, Any]) -> dict[str, str]:
    return {b["key"]: b["status"] for b in results["bars"]}


def test_run_scores_a_job_and_writes_results_and_report(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    video = tmp_path / "workshop.mp4"
    calls: list[Path] = []

    def indexer(path: Path) -> Job:
        calls.append(path)
        return job

    out_root = tmp_path / "bench"
    directory = bench_main.run_bench(
        video,
        label="T",
        inputs=Inputs(golden=_full_golden(tmp_path), cuts=_cuts(tmp_path)),
        out_root=out_root,
        indexer=indexer,
        runner=lambda _args: "short output",
    )
    assert calls == [video]
    assert directory == out_root / f"T-{job.id}"
    results = read_json(directory / "results.json")
    status = _status(results)
    for key in (
        "text_recall",
        "kind_accuracy",
        "speech_recall",
        "motion_f1",
        "boundary_recall",
        "deadair_iou",
        "nothing_in_dead_air",
        "failed_frames",
        "lookups_within_budget",
        "index_time_ratio",
        "peak_vram_gb",
    ):
        assert status[key] == "met", key
    assert status["judged_faithfulness"] == "n/a"
    assert status["scene_count_delta"] == "n/a"
    assert results["counts"]["scenes"] == 3
    assert results["answerable"]["by_modality"]["screen"]["full"] == 1
    assert results["measures"]["sound_recall"]["value"] == 1.0
    report = (directory / "report.md").read_text(encoding="utf-8")
    assert "| On-screen text recall | 1.000 | >= 0.8 | met |" in report
    assert "## Questions answerable from speech alone" in report


def test_run_marks_missed_bars_and_baseline(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    golden = _write(
        tmp_path / "g.json",
        {
            "video": "workshop.mp4",
            "items": [{"type": "text", "id": "t", "time": "0:01:05", "strings": ["Agenda", "zzz"]}],
        },
    )
    baseline = _write(tmp_path / "b.json", {"counts": {"scenes": 10}})
    directory = bench_main.run_bench(
        tmp_path / "workshop.mp4",
        label="C",
        inputs=Inputs(golden=golden, baseline=baseline),
        out_root=tmp_path / "bench",
        indexer=lambda _p: job,
        runner=lambda args: "x" * 20_000 if args[0] == "scenes" else "ok",
    )
    results = read_json(directory / "results.json")
    status = _status(results)
    assert status["text_recall"] == "missed"
    assert status["scene_count_delta"] == "missed"  # 3 scenes against 10
    assert status["lookups_within_budget"] == "missed"
    assert "| missed |" in render_report(results)
    assert results["lookups"]["over_budget"]


def _boundary_run(home: Path, tmp_path: Path, extra: dict[str, Any]) -> dict[str, str]:
    job = make_job(home)
    items = [{"type": "boundary", "id": "b", "time": "0:02:35"}]
    golden = _write(tmp_path / "g.json", {"video": "workshop.mp4", "items": items, **extra})
    directory = bench_main.run_bench(
        tmp_path / "workshop.mp4",
        label="P",
        inputs=Inputs(golden=golden),
        out_root=tmp_path / "bench",
        indexer=lambda _p: job,
        runner=lambda _args: "ok",
    )
    return _status(read_json(directory / "results.json"))


def test_complete_boundary_list_scores_precision(home: Path, tmp_path: Path) -> None:
    status = _boundary_run(home, tmp_path, {"boundaries_complete": True})
    assert status["boundary_precision"] in ("met", "missed")


def test_boundary_precision_is_na_without_complete_list(home: Path, tmp_path: Path) -> None:
    status = _boundary_run(home, tmp_path, {})
    assert status["boundary_precision"] == "n/a"
    assert status["boundary_recall"] == "met"


def test_golden_for_another_video_is_a_warning(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    golden = _write(
        tmp_path / "g.json",
        {
            "video": "other.mp4",
            "items": [{"type": "kind", "id": "k", "time": "0:02:05", "kind": "code"}],
        },
    )
    results = evaluate_job(job, "T", Inputs(golden=golden))
    assert results["warnings"] == ["golden file is for other.mp4 but the job is workshop.mp4"]


def test_missing_transcript_is_scored_as_empty(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    job.path("transcript").unlink()
    golden = _write(
        tmp_path / "g.json",
        {
            "video": "workshop.mp4",
            "items": [
                {
                    "type": "speech",
                    "id": "s",
                    "start": "0:04:00",
                    "end": "0:04:40",
                    "terms": ["parse"],
                }
            ],
        },
    )
    results = evaluate_job(job, "T", Inputs(golden=golden))
    assert results["measures"]["speech_recall"]["value"] == 0.0
    assert any("transcript.json" in w for w in results["warnings"])


def test_judge_sheet_is_seeded_and_report_scores_labels(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)
    first = make_judge_sheet(job, 5, seed=3)
    assert make_judge_sheet(job, 5, seed=3) == first
    assert make_judge_sheet(job, 5, seed=4) != first
    items = first["items"]
    assert len(items) == 5
    assert [i["ms"] for i in items] == sorted(i["ms"] for i in items)
    assert all(i["label"] is None and Path(i["image"]).is_file() for i in items)
    assert len(make_judge_sheet(job, 50, seed=3)["items"]) == 8  # only 8 unique described frames

    out_root = tmp_path / "bench"
    cuts = _cuts(tmp_path)
    directory = bench_main.run_bench(
        tmp_path / "workshop.mp4",
        label="B",
        inputs=Inputs(cuts=cuts),
        out_root=out_root,
        indexer=lambda _p: job,
        runner=lambda _a: "ok",
    )
    assert _status(read_json(directory / "results.json"))["judged_faithfulness"] == "n/a"

    args = ["judge-sheet", job.id, "--label", "B", "-n", "4", "--out-root", str(out_root)]
    assert bench_main.main(args) == 0
    sheet_path = directory / "judge-sheet.json"
    assert bench_main.main(args) == 1  # refuses to overwrite a sheet that may hold labels
    assert "--force" in capsys.readouterr().err

    sheet = read_json(sheet_path)
    for item, label in zip(sheet["items"], (True, True, True), strict=False):
        item["label"] = label
    write_json(sheet_path, sheet)
    assert bench_main.main(["report", str(directory)]) == 0
    partly = read_json(directory / "results.json")
    assert _status(partly)["judged_faithfulness"] == "pending"  # one frame still null

    sheet["items"][3]["label"] = False
    write_json(sheet_path, sheet)
    assert bench_main.main(["report", str(directory)]) == 0
    done = read_json(directory / "results.json")
    faith = next(b for b in done["bars"] if b["key"] == "judged_faithfulness")
    assert faith["value"] == 0.75
    assert faith["status"] == "missed"
    assert done["lookups"]["checked"] == partly["lookups"]["checked"]  # kept, not re-run

    sheet["items"][0]["label"] = "yes"
    write_json(sheet_path, sheet)
    assert bench_main.main(["report", str(directory)]) == 1
    assert "`label` must be true, false or null" in capsys.readouterr().err


# --- entry points --------------------------------------------------------------------------------


def test_template_command_prints_loadable_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bench_main.main(["template"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert len(load_golden(_write(tmp_path / "g.json", printed)).items) == 7


def test_cli_runner_goes_through_the_package_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    class Done:
        stdout = "out"

    def fake_run_tool(cmd: list[str], *, timeout: int) -> Done:
        seen.append(cmd)
        return Done()

    monkeypatch.setattr(bench_main, "run_tool", fake_run_tool)
    assert bench_main.cli_runner(["scenes", "abc"]) == "out"
    cmd = seen[0]
    assert "from analyze_video_axi import main" in cmd[2]
    assert cmd[3:] == ["scenes", "abc"]


def test_index_video_opens_the_job_and_rejects_failed_runs(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"not really a video")
    commands: list[list[str]] = []

    def fake_cli(args: Sequence[str], *, timeout: int) -> str:
        commands.append(list(args))
        return ""

    monkeypatch.setattr(bench_main, "_cli", fake_cli)
    job = make_job(home, job_id=job_id_for(video))
    assert bench_main.index_video(video).id == job.id
    assert commands == [["index", str(video)]]

    failed = tmp_path / "w.mp4"
    failed.write_bytes(b"another one")
    make_job(home, status="failed", job_id=job_id_for(failed))
    with pytest.raises(CliError, match="ended with status failed"):
        bench_main.index_video(failed)
    with pytest.raises(CliError, match="video not found"):
        bench_main.index_video(tmp_path / "missing.mp4")


def test_slice_stream_copies_a_range(ffmpeg: str, tmp_path: Path) -> None:
    video = make_video(tmp_path / "v.mp4", seconds=12)
    out = tmp_path / "out" / "slice.mp4"
    assert (
        bench_main.main(
            ["slice", str(video), "--start", "0:00:02", "--end", "0:00:08", "--out", str(out)]
        )
        == 0
    )
    probe = run_tool(
        [
            ffprobe_bin(),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(out),
        ],
        timeout=30,
    )
    assert 4.0 <= float(probe.stdout.strip()) <= 9.0
    assert (
        bench_main.main(
            ["slice", str(video), "--start", "0:00:08", "--end", "0:00:02", "--out", str(out)]
        )
        == 2
    )
    assert (
        bench_main.main(
            ["slice", str(video), "--start", "0:00:01", "--end", "0:00:02", "--out", str(video)]
        )
        == 2
    )
