import json
from pathlib import Path

import pytest

from analyze_video_axi import contracts
from analyze_video_axi.contracts import (
    CliError,
    Job,
    est_tokens,
    fmt_time,
    overlaps,
    parse_time,
    read_json,
    truncate,
    write_json,
)
from helpers import DEAD_END_MS, JOB_ID, SOUND_EVENTS, TRANSCRIPT_TEXTS, make_job

# --- time -----------------------------------------------------------------------------------------


def test_fmt_time() -> None:
    assert fmt_time(3_723_000) == "1:02:03"
    assert fmt_time(0) == "0:00:00"
    assert fmt_time(921_999) == "0:15:21"  # whole seconds, rounded down
    assert fmt_time(-5) == "0:00:00"


@pytest.mark.parametrize("text", ["1:02:03", "62:03", "3723", "3723s", " 3723S "])
def test_parse_time_equivalent_inputs(text: str) -> None:
    assert parse_time(text) == 3_723_000


def test_parse_time_decimals() -> None:
    assert parse_time("0:41:03.250") == 2_463_250
    assert parse_time("1.5s") == 1500


@pytest.mark.parametrize("text", ["", "abc", "1:2:3:4", "-5", "1.5:00", "1::2", ":30", "12x"])
def test_parse_time_invalid_is_usage_error(text: str) -> None:
    with pytest.raises(CliError) as info:
        parse_time(text)
    assert info.value.code == 2
    assert info.value.help


# --- text helpers ---------------------------------------------------------------------------------


def test_truncate() -> None:
    assert truncate("short", 300) == "short"
    assert truncate("x" * 10, None) == "x" * 10
    assert truncate("x" * 10, 10) == "x" * 10
    assert truncate("x" * 12, 5) == "xxxxx... (truncated, 12 chars total)"


def test_est_tokens() -> None:
    assert est_tokens("") == 0
    assert est_tokens("abcd") == 1
    assert est_tokens("abcde") == 2


def test_overlaps() -> None:
    assert overlaps(0, 100, None, None)
    assert overlaps(0, 100, 50, 60)
    assert overlaps(0, 100, 99, None)
    assert not overlaps(0, 100, 100, None)  # half-open: touching is not overlapping
    assert not overlaps(50, 100, None, 50)
    assert overlaps(50, 100, None, 51)


# --- json -----------------------------------------------------------------------------------------


def test_write_json_roundtrip_format(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "a.json"
    write_json(path, {"text": "héllo", "n": [1, 2]})
    assert read_json(path) == {"text": "héllo", "n": [1, 2]}
    raw = path.read_text(encoding="utf-8")
    assert "héllo" in raw  # not ASCII-escaped
    assert raw.startswith('{\n "text"')  # indent 1
    assert [p.name for p in path.parent.iterdir()] == ["a.json"]  # no temp file left


def test_write_json_failed_serialise_keeps_old_file(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    write_json(path, {"v": 1})
    with pytest.raises(TypeError):
        write_json(path, {"v": object()})
    assert json.loads(path.read_text(encoding="utf-8")) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_write_json_failed_replace_keeps_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted write: the old version stays and no half-written file or temp file remains."""
    path = tmp_path / "a.json"
    write_json(path, {"v": 1})

    def boom(self: Path, target: Path) -> Path:
        raise OSError("disk gone")

    monkeypatch.setattr(Path, "replace", boom)
    with pytest.raises(OSError, match="disk gone"):
        write_json(path, {"v": 2})
    monkeypatch.undo()
    assert json.loads(path.read_text(encoding="utf-8")) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


# --- Job ------------------------------------------------------------------------------------------


def test_job_paths(tmp_path: Path) -> None:
    job = Job(tmp_path / "jobs" / "abcd")
    assert job.id == "abcd"
    assert job.path("transcript") == job.dir / "transcript.json"
    assert job.frame_path(2_463_250) == job.dir / "frames" / "t02463250.jpg"
    assert job.strip_path(2000) == job.dir / "work" / "strip" / "s00002000.jpg"


def test_make_job_loads_through_every_loader(home: Path) -> None:
    job = make_job(home)
    assert job.id == JOB_ID
    manifest = job.manifest()
    assert manifest["schema"] == contracts.SCHEMA
    assert manifest["status"] == "indexed"
    assert set(manifest["stages"]) == set(contracts.STAGE_NAMES)
    assert job.load_deadair()["dead"][0]["end_ms"] == DEAD_END_MS
    audio = job.load_audio()
    assert (job.dir / audio["wavs"][0]["file"]).is_file()
    segments = job.load_transcript()["segments"]
    assert [s["text"] for s in segments] == TRANSCRIPT_TEXTS
    assert len(job.load_sounds()["events"]) == len(SOUND_EVENTS) == 2
    frames = job.load_frames()["frames"]
    assert len(frames) == 9
    assert sum(1 for f in frames if f["duplicate_of"] is None) == 8
    assert all(job.frame_path(f["ms"]).is_file() for f in frames)
    assert all(f["file"] == f"frames/t{f['ms']:08d}.jpg" for f in frames)
    scenes = job.load_scenes()["scenes"]
    assert [s["n"] for s in scenes] == [1, 2, 3]
    assert job.strip_path(120_000).is_file()


@pytest.mark.parametrize("n_scenes", [1, 3, 8])
def test_make_job_scene_counts(home: Path, n_scenes: int) -> None:
    scenes = make_job(home, n_scenes=n_scenes).load_scenes()["scenes"]
    assert len(scenes) == n_scenes
    assert scenes[0]["start_ms"] == 60_000
    assert scenes[-1]["end_ms"] == 600_000
    covered = [ms for s in scenes for ms in s["frames"]]
    assert covered == sorted({f["ms"] for f in make_job(home).load_frames()["frames"]})


def test_load_missing_artifact_names_stage_status(home: Path) -> None:
    job = make_job(home, status="running")
    with pytest.raises(CliError) as info:
        job.load_scenes()
    assert "stage scenes is pending" in info.value.message
    assert f"analyze-video-axi show {JOB_ID}" in info.value.help[0]
    assert job.load_frames()["frames"][0]["status"] == "ok"  # present artifacts still load


def test_load_transcript_error_names_transcribe_stage(home: Path) -> None:
    job = make_job(home)
    job.path("transcript").unlink()
    with pytest.raises(CliError, match="stage transcribe is done"):
        job.load_transcript()


def test_load_without_manifest_says_unknown(tmp_path: Path) -> None:
    with pytest.raises(CliError, match="stage frames is unknown"):
        Job(tmp_path / "x").load_frames()


@pytest.mark.parametrize("status", ["indexed", "partial", "running", "failed"])
def test_make_job_states(home: Path, status: str) -> None:
    job = make_job(home, status=status)
    manifest = job.manifest()
    assert manifest["status"] == status
    frames = job.load_frames()["frames"]
    unique = [f for f in frames if f["duplicate_of"] is None]
    if status in ("running", "failed"):
        assert [f["status"] for f in unique].count("ok") == 3
        assert not job.path("scenes").exists()
        assert manifest["stages"]["describe"]["items"] == 3
    if status == "partial":
        assert [f["status"] for f in unique].count("failed") == 1
        assert manifest["stages"]["describe"]["failed"] == 1
    if status == "failed":
        assert manifest["stages"]["describe"]["error"] == "out of memory"


def test_save_manifest_stamps_updated_at(home: Path) -> None:
    job = make_job(home)
    manifest = job.manifest()
    job.save_manifest(manifest)
    assert job.manifest()["updated_at"] != "2026-12-01T10:30:00+00:00"
    assert job.manifest()["id"] == JOB_ID
