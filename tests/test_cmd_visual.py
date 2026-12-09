"""Tests for the visual lookups: `scenes`, `scene` and `frames` (called through `run(args)`)."""

import argparse
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from analyze_video_axi.commands import frames as frames_cmd
from analyze_video_axi.commands import scene as scene_cmd
from analyze_video_axi.commands import scenes as scenes_cmd
from analyze_video_axi.contracts import (
    DETAIL_TEXT_LIMIT,
    KINDS,
    CliError,
    Job,
    Payload,
    Segment,
    Transcript,
)
from helpers import JOB_ID, make_job


def call(module: ModuleType, *argv: str) -> Payload:
    parser = argparse.ArgumentParser(prog=module.__name__)
    module.configure(parser)
    return cast(Payload, module.run(parser.parse_args(list(argv))))


def rows(payload: Payload, key: str) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], payload.data[key])


def test_modules_declare_summary() -> None:
    for module in (scenes_cmd, scene_cmd, frames_cmd):
        assert isinstance(module.SUMMARY, str) and module.SUMMARY


# --- scenes -----------------------------------------------------------------------------------


def test_scenes_default_rows(home: Path) -> None:
    job = make_job(home)
    payload = call(scenes_cmd, JOB_ID)
    assert payload.rows_key == "scenes"
    assert payload.total == 3
    assert payload.data["job"] == JOB_ID
    assert payload.data["source"] == str(job.path("scenes"))
    got = rows(payload, "scenes")
    assert list(got[0]) == ["n", "start", "dur", "kind", "title"]
    # 8 unique frames in 3 scenes: sizes 3,3,2; scene 1 runs 60000..150000 ms
    assert got[0] == {
        "n": 1,
        "start": "0:01:00",
        "dur": "1:30",
        "kind": "slide",
        "title": "Workshop goals and agenda",
    }
    assert [r["n"] for r in got] == [1, 2, 3]
    # next-step hint, no paging hint as everything is shown
    assert any("scene" in h and "<n>" in h for h in payload.help)
    assert not any("--offset" in h for h in payload.help)


def test_scenes_whole_video_first_page_and_next_hint(home: Path) -> None:
    make_job(home, n_scenes=8)
    payload = call(scenes_cmd, JOB_ID, "--limit", "5")
    assert len(rows(payload, "scenes")) == 5
    assert payload.total == 8
    assert payload.offset == 0
    assert any(
        "scenes " + JOB_ID + " --limit 5 --offset 5" in h and "next 3 scenes" in h
        for h in payload.help
    )


def test_scenes_paging(home: Path) -> None:
    make_job(home, n_scenes=8)
    payload = call(scenes_cmd, JOB_ID, "--limit", "3", "--offset", "3")
    assert [r["n"] for r in rows(payload, "scenes")] == [4, 5, 6]
    assert payload.total == 8
    assert payload.offset == 3
    assert any("--offset 6" in h for h in payload.help)


def test_scenes_offset_past_end_is_definitive(home: Path) -> None:
    make_job(home)
    payload = call(scenes_cmd, JOB_ID, "--offset", "10")
    assert rows(payload, "scenes") == []
    assert "0 scenes at offset 10" in payload.data["result"]


def test_scenes_fields_summary_end_frames(home: Path) -> None:
    make_job(home)
    payload = call(scenes_cmd, JOB_ID, "--fields", "summary,end,frames")
    first = rows(payload, "scenes")[0]
    assert list(first) == ["n", "start", "dur", "kind", "title", "summary", "end", "frames"]
    assert first["end"] == "0:02:30"
    assert first["summary"].startswith("Scene 1:")
    # scene 1 holds 3 unique frames (60000, 90000, 120000) plus the duplicate at 105000
    assert first["frames"] == 3


def test_scenes_unknown_field(home: Path) -> None:
    make_job(home)
    with pytest.raises(CliError) as exc:
        call(scenes_cmd, JOB_ID, "--fields", "summary,bogus")
    assert exc.value.code == 2
    assert "bogus" in exc.value.message
    assert "summary, end, frames" in exc.value.help[0]


def test_scenes_not_built_yet(home: Path) -> None:
    make_job(home, status="running")
    with pytest.raises(CliError) as exc:
        call(scenes_cmd, JOB_ID)
    assert exc.value.code == 1
    assert "stage scenes is pending" in exc.value.message
    assert f"show {JOB_ID}" in exc.value.help[0]


def test_scenes_filters(home: Path) -> None:
    make_job(home)
    # scene 1 = 60000..150000, scene 2 = 150000..420000, scene 3 = 420000..600000
    late = call(scenes_cmd, JOB_ID, "--from", "0:07:00")
    assert [r["n"] for r in rows(late, "scenes")] == [3]
    window = call(scenes_cmd, JOB_ID, "--from", "5:00", "--to", "6:00")
    assert [r["n"] for r in rows(window, "scenes")] == [2]
    assert window.total == 1
    kind = call(scenes_cmd, JOB_ID, "--kind", "terminal")
    assert [r["n"] for r in rows(kind, "scenes")] == [2]


def test_scenes_equivalent_time_inputs(home: Path) -> None:
    make_job(home)
    outputs = [
        [r["n"] for r in rows(call(scenes_cmd, JOB_ID, "--from", t), "scenes")]
        for t in ("0:05:00", "5:00", "300", "300s")
    ]
    assert outputs[0] == outputs[1] == outputs[2] == outputs[3] == [2, 3]


def test_scenes_invalid_time(home: Path) -> None:
    make_job(home)
    with pytest.raises(CliError) as exc:
        call(scenes_cmd, JOB_ID, "--from", "abc")
    assert exc.value.code == 2
    assert "1:02:03" in exc.value.help[0]


def test_scenes_empty_window_is_definitive(home: Path) -> None:
    make_job(home)
    payload = call(scenes_cmd, JOB_ID, "--kind", "webcam")
    assert rows(payload, "scenes") == []
    assert payload.total == 0
    assert payload.data["result"] == "0 scenes match the filters"


def test_scenes_bad_window_and_kind_and_paging(home: Path) -> None:
    make_job(home)
    for argv in (
        ["--from", "10:00", "--to", "5:00"],
        ["--kind", "video"],
        ["--limit", "0"],
        ["--offset", "-1"],
    ):
        with pytest.raises(CliError) as exc:
            call(scenes_cmd, JOB_ID, *argv)
        assert exc.value.code == 2
    assert set(KINDS) >= {"slide", "code"}


def test_scenes_long_summary_truncated_unless_full(home: Path) -> None:
    job = make_job(home)
    doc = job.load_scenes()
    doc["scenes"][0]["summary"] = "x" * 500
    job.save("scenes", doc)
    cut = rows(call(scenes_cmd, JOB_ID, "--fields", "summary"), "scenes")[0]["summary"]
    assert cut.endswith("... (truncated, 500 chars total)")
    whole = rows(call(scenes_cmd, JOB_ID, "--fields", "summary", "--full"), "scenes")[0]["summary"]
    assert whole == "x" * 500


def test_scenes_duration_formats(home: Path) -> None:
    assert scenes_cmd.fmt_dur(250_000) == "4:10"
    assert scenes_cmd.fmt_dur(59_000) == "0:59"
    assert scenes_cmd.fmt_dur(3_723_000) == "1:02:03"


# --- scene ------------------------------------------------------------------------------------


def test_scene_detail(home: Path) -> None:
    job = make_job(home)
    payload = call(scene_cmd, JOB_ID, "1")
    data = payload.data
    assert data["scene"] == 1
    assert (data["start"], data["end"], data["dur"]) == ("0:01:00", "0:02:30", "1:30")
    assert data["kind"] == "slide"
    assert data["title"] == "Workshop goals and agenda"
    frame_rows = cast(list[dict[str, Any]], data["frames"])
    assert [r["t"] for r in frame_rows] == ["0:01:00", "0:01:30", "0:02:00"]  # duplicate left out
    assert list(frame_rows[2]) == ["t", "kind", "title", "motion", "path"]
    assert frame_rows[2]["motion"] == "typing a function body"
    for r in frame_rows:
        path = Path(r["path"])
        assert path.is_absolute() and path.exists() and path.is_relative_to(job.dir)
    # segments of scene 1 (60000..150000) start at 60k and 105k; the next one starts at 150k
    assert data["transcript"] == "Welcome to the workshop. Today we build a small parser."
    assert data["sounds"] == []
    assert payload.help == []  # nothing truncated: no hint


def test_scene_sounds_only_in_scene(home: Path) -> None:
    make_job(home)
    assert call(scene_cmd, JOB_ID, "1").data["sounds"] == []
    second = cast(list[dict[str, Any]], call(scene_cmd, JOB_ID, "2").data["sounds"])
    assert [s["label"] for s in second] == ["Applause", "Music"]
    assert second[1] == {"start": "0:06:40", "end": "0:06:50", "label": "Music", "score": 0.41}
    assert call(scene_cmd, JOB_ID, "3").data["sounds"] == []


def _long_transcript(job: Job, chars: int) -> None:
    segment: Segment = {"start_ms": 61_000, "end_ms": 140_000, "text": "w" * chars}
    doc: Transcript = {"segments": [segment]}
    job.save("transcript", doc)


def test_scene_long_transcript_truncated(home: Path) -> None:
    job = make_job(home)
    _long_transcript(job, 5210)
    payload = call(scene_cmd, JOB_ID, "1")
    text = cast(str, payload.data["transcript"])
    assert text == "w" * DETAIL_TEXT_LIMIT + "... (truncated, 5210 chars total)"
    assert any(f"scene {JOB_ID} 1 --full" in h for h in payload.help)


def test_scene_full_lifts_truncation(home: Path) -> None:
    job = make_job(home)
    _long_transcript(job, 5210)
    payload = call(scene_cmd, JOB_ID, "1", "--full")
    assert payload.data["transcript"] == "w" * 5210
    assert payload.help == []


def test_scene_number_out_of_range(home: Path) -> None:
    make_job(home)
    for n in ("99", "0"):
        with pytest.raises(CliError) as exc:
            call(scene_cmd, JOB_ID, n)
        assert exc.value.code == 1
        assert "valid scenes are 1 to 3" in exc.value.message
        assert f"scenes {JOB_ID}" in exc.value.help[0]


def test_scene_without_speech_or_transcript(home: Path) -> None:
    job = make_job(home)
    doc: Transcript = {"segments": []}
    job.save("transcript", doc)
    assert call(scene_cmd, JOB_ID, "2").data["transcript"] == "(no speech in this scene)"
    job.path("transcript").unlink()
    text = cast(str, call(scene_cmd, JOB_ID, "2").data["transcript"])
    assert text.startswith("(not available: transcript.json is not available")


def test_scene_not_built_yet(home: Path) -> None:
    make_job(home, status="running")
    with pytest.raises(CliError) as exc:
        call(scene_cmd, JOB_ID, "1")
    assert "stage scenes is pending" in exc.value.message


# --- frames -----------------------------------------------------------------------------------


def test_frames_default_lists_unique_frames(home: Path) -> None:
    make_job(home)
    payload = call(frames_cmd, JOB_ID)
    assert payload.rows_key == "frames"
    assert payload.total == 8  # the duplicate at 105000 is not listed
    got = rows(payload, "frames")
    assert list(got[0]) == ["t", "kind", "description", "path"]
    assert got[2]["description"] == "A code showing parser module."
    assert "0:01:45" not in [r["t"] for r in got]


def test_frames_of_scene_paths_exist(home: Path) -> None:
    job = make_job(home)
    payload = call(frames_cmd, JOB_ID, "--scene", "2")
    got = rows(payload, "frames")
    assert [r["t"] for r in got] == ["0:02:30", "0:04:00", "0:05:30"]
    for r in got:
        path = Path(r["path"])
        assert path.is_absolute() and path.suffix == ".jpg" and path.exists()
        assert path.is_relative_to(job.dir)
        assert path.read_bytes()[:2] == b"\xff\xd8"  # a JPEG, never image data in the output
    assert payload.total == 3


def test_frames_scene_out_of_range(home: Path) -> None:
    make_job(home)
    with pytest.raises(CliError) as exc:
        call(frames_cmd, JOB_ID, "--scene", "9")
    assert exc.value.code == 1
    assert "valid scenes are 1 to 3" in exc.value.message


def test_frames_scene_and_window_is_usage_error(home: Path) -> None:
    make_job(home)
    for flag in ("--from", "--to"):
        with pytest.raises(CliError) as exc:
            call(frames_cmd, JOB_ID, "--scene", "1", flag, "1:00")
        assert exc.value.code == 2


def test_frames_on_screen_text_of_one_frame(home: Path) -> None:
    job = make_job(home)
    doc = job.load_frames()
    long_text = "line of code\n" * 60
    for f in doc["frames"]:
        if f["ms"] == 120_000:
            f["text"] = long_text
    job.save("frames", doc)
    # the frame at 120000 is on screen from 2:00 to 2:30; a one second window inside hits only it
    payload = call(
        frames_cmd, JOB_ID, "--from", "2:03", "--to", "2:04", "--fields", "text", "--full"
    )
    got = rows(payload, "frames")
    assert [r["t"] for r in got] == ["0:02:00"]
    assert got[0]["text"] == long_text
    assert list(got[0]) == ["t", "kind", "description", "path", "text"]
    assert not any("untruncated" in h for h in payload.help)


def test_frames_text_truncated_with_hint(home: Path) -> None:
    job = make_job(home)
    doc = job.load_frames()
    for f in doc["frames"]:
        if f["ms"] == 120_000:
            f["text"] = "t" * 700
    job.save("frames", doc)
    payload = call(frames_cmd, JOB_ID, "--from", "2:03", "--to", "2:04", "--fields", "text")
    text = rows(payload, "frames")[0]["text"]
    assert text.endswith("... (truncated, 700 chars total)")
    assert any("--full" in h and "--fields text" in h and "--from 2:03" in h for h in payload.help)


def test_frames_optional_fields_order(home: Path) -> None:
    make_job(home)
    payload = call(frames_cmd, JOB_ID, "--fields", "status,motion,title", "--limit", "1")
    row = rows(payload, "frames")[0]
    assert list(row) == ["t", "kind", "description", "path", "status", "motion", "title"]
    assert row["status"] == "ok"
    assert row["title"] == "Workshop goals and agenda"


def test_frames_unknown_field(home: Path) -> None:
    make_job(home)
    with pytest.raises(CliError) as exc:
        call(frames_cmd, JOB_ID, "--fields", "text,raw")
    assert exc.value.code == 2
    assert "text, motion, title, status" in exc.value.help[0]


def test_frames_paging_default_limit_and_hint(home: Path) -> None:
    make_job(home)
    payload = call(frames_cmd, JOB_ID, "--limit", "3")
    assert len(rows(payload, "frames")) == 3
    assert payload.total == 8
    assert any(
        "frames " + JOB_ID + " --limit 3 --offset 3" in h and "next 3 frames" in h
        for h in payload.help
    )
    last = call(frames_cmd, JOB_ID, "--limit", "3", "--offset", "6")
    assert len(rows(last, "frames")) == 2
    assert not any("--offset" in h for h in last.help)


def test_frames_empty_selection_is_definitive(home: Path) -> None:
    make_job(home)
    payload = call(frames_cmd, JOB_ID, "--from", "9:59", "--to", "10:00")
    # the last frame (510000) stays on screen until the end, so use a window after the video end
    assert rows(payload, "frames")[0]["t"] == "0:08:30"
    past = call(frames_cmd, JOB_ID, "--from", "11:00")
    assert rows(past, "frames") == []
    assert past.data["result"] == "0 frames match the selection"
    assert past.total == 0


def test_frames_running_job_shows_pending_status(home: Path) -> None:
    make_job(home, status="running")
    payload = call(frames_cmd, JOB_ID, "--fields", "status", "--limit", "8")
    statuses = [r["status"] for r in rows(payload, "frames")]
    assert statuses == ["ok"] * 3 + ["pending"] * 5


def test_frames_invalid_time(home: Path) -> None:
    make_job(home)
    with pytest.raises(CliError) as exc:
        call(frames_cmd, JOB_ID, "--to", "soon")
    assert exc.value.code == 2
