"""Tests for `bench/reparse.py`: counts with a fake parser, the JSON lines of `main`, read-only."""

import json
from pathlib import Path

import pytest

from analyze_video_axi.bench import reparse
from analyze_video_axi.contracts import Frame, Frames, Job
from analyze_video_axi.stages.describe import TEXT_CUT_MARK
from helpers import make_job


def _frame(ms: int, status: str, raw: str, **fields: str) -> Frame:
    return {
        "ms": ms,
        "file": f"frames/t{ms:08d}.jpg",
        "duplicate_of": None,
        "end_ms": ms + 1000,
        "activity": 0.0,
        "status": status,
        "kind": fields.get("kind", ""),
        "title": fields.get("title", ""),
        "description": fields.get("description", ""),
        "text": fields.get("text", ""),
        "motion": "",
        "raw": raw,
        "seconds": 1.0,
    }


def _fields(title: str, text: str = "t") -> dict[str, str]:
    return {"kind": "code", "title": title, "description": "D.", "text": text, "motion": ""}


def _fake_parse(raw: str) -> dict[str, str] | None:
    """`raw` is one of the keys below; anything else does not parse."""
    table = {
        "fixed": _fields("A"),
        "cut": _fields("B", "partial\n" + TEXT_CUT_MARK),
        "ok-same": _fields("C"),
        "ok-new-title": _fields("NEW"),
    }
    return table.get(raw)


def _frames(rows: list[Frame]) -> Frames:
    return {"strip_step_ms": 2000, "cap_hit": False, "frames": rows}


def _mixed() -> Frames:
    dup = _frame(5000, "pending", "")
    dup["duplicate_of"] = 4000
    return _frames(
        [
            _frame(1000, "failed", "fixed"),
            _frame(2000, "failed", "cut"),
            _frame(3000, "failed", "garbage"),
            _frame(4000, "ok", "ok-new-title", **_fields("OLD")),
            _frame(6000, "ok", "ok-same", **_fields("C")),
            dup,
            _frame(7000, "pending", ""),
        ]
    )


def test_count_salvage_counts_every_key() -> None:
    result = reparse.count_salvage(_mixed(), _fake_parse)
    assert result == {
        "unique": 6,
        "failed_before": 3,
        "repaired": 1,
        "cut": 1,
        "still_failed": [3000],
        "changed_ok": [4000],
        "failed_after": round(1 / 6, 4),
    }


def test_count_salvage_empty_document() -> None:
    result = reparse.count_salvage(_frames([]), _fake_parse)
    assert result["unique"] == 0
    assert result["failed_after"] == 0.0


def test_mark_alone_counts_as_cut() -> None:
    frames = _frames([_frame(1000, "failed", "x")])
    result = reparse.count_salvage(frames, lambda _raw: _fields("A", TEXT_CUT_MARK))
    assert (result["repaired"], result["cut"]) == (0, 1)


def test_ok_frame_that_no_longer_parses_is_changed() -> None:
    frames = _frames([_frame(1000, "ok", "gone", **_fields("A"))])
    assert reparse.count_salvage(frames, _fake_parse)["changed_ok"] == [1000]


def test_ok_frame_ignores_motion() -> None:
    frames = _frames([_frame(1000, "ok", "ok-same", **_fields("C"))])
    parsed = _fields("C") | {"motion": "typing"}
    assert reparse.count_salvage(frames, lambda _raw: parsed)["changed_ok"] == []


def _with_matching_raws(job: Job) -> Job:
    """Give every described frame a stored answer that parses to its stored fields."""
    frames = job.load_frames()
    for frame in frames["frames"]:
        if frame["kind"]:
            frame["raw"] = json.dumps(
                {
                    "kind": frame["kind"],
                    "title": frame["title"],
                    "description": frame["description"],
                    "text": frame["text"],
                }
            )
    job.save("frames", frames)
    return job


def test_main_prints_one_json_line_per_job(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    job = _with_matching_raws(make_job(home))
    other = _with_matching_raws(make_job(home, job_id="aaaa1111bbbb2222", status="partial"))
    assert reparse.main([job.id, other.id[:6]]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    first, second = (json.loads(line) for line in lines)
    assert first["job"] == job.id
    assert first["unique"] == 8
    assert first["failed_before"] == 0
    assert first["changed_ok"] == []
    assert second["job"] == other.id
    assert second["failed_before"] == 1
    assert second["still_failed"] == [510_000]  # its stored raw is empty


def test_main_returns_1_when_an_ok_frame_would_change(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home)  # the stored raws are `{"kind": ...}` only: they no longer parse
    assert reparse.main([job.id]) == 1
    result = json.loads(capsys.readouterr().out)
    assert len(result["changed_ok"]) == 8


def test_main_unknown_job_is_exit_2(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_job(home)
    assert reparse.main(["ffff0000"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no job id starts with ffff0000" in captured.err


def test_main_writes_nothing_to_the_job(home: Path) -> None:
    job = _with_matching_raws(make_job(home))
    before = {p: p.read_bytes() for p in job.dir.rglob("*") if p.is_file()}
    reparse.main([job.id])
    after = {p: p.read_bytes() for p in job.dir.rglob("*") if p.is_file()}
    assert after == before
