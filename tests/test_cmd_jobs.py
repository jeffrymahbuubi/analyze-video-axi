"""Tests for the job commands: home, jobs, show and rm (spec job-store and cli-conventions)."""

import argparse
import os
from pathlib import Path
from typing import Any

import pytest

from analyze_video_axi import pipeline
from analyze_video_axi.commands import home as home_cmd
from analyze_video_axi.commands import index as index_cmd
from analyze_video_axi.commands import jobs, rm, show
from analyze_video_axi.contracts import CliError, IndexOptions, Payload
from analyze_video_axi.store import job_lock
from helpers import JOB_ID, make_job

IDS = ["aaaa000000000001", "bbbb000000000002", "cccc000000000003"]
CREATED = ["2026-12-01T10:00:00+00:00", "2026-12-02T10:00:00+00:00", "2026-12-03T10:00:00+00:00"]


def make_three(home_dir: Path) -> None:
    for job_id, created in zip(IDS, CREATED, strict=True):
        make_job(home_dir, job_id=job_id, created_at=created)


def parse(module: Any, argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    module.configure(parser)
    return parser.parse_args(argv)


def call(module: Any, *argv: str) -> Payload:
    return module.run(parse(module, list(argv)))


def test_every_module_has_summary() -> None:
    for module in (home_cmd, jobs, show, rm):
        assert isinstance(module.SUMMARY, str) and module.SUMMARY


# --- home ----------------------------------------------------------------------------------------


def test_home_with_jobs(home: Path) -> None:
    make_three(home)
    payload = call(home_cmd)
    assert list(payload.data) == ["bin", "description", "store", "jobs"]
    assert payload.rows_key == "jobs"
    assert payload.total == 3
    rows = payload.data["jobs"]
    assert [r["id"] for r in rows] == IDS[::-1]  # newest first
    assert rows[0] == {
        "id": IDS[2],
        "file": "workshop.mp4",
        "duration": "0:10:00",
        "status": "indexed",
    }
    assert payload.data["store"].endswith(home.name) or "~" in payload.data["store"]
    assert any("scenes " + IDS[2] in line for line in payload.help)


def test_home_collapses_user_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_home = tmp_path / "user"
    fake_home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("ANALYZE_VIDEO_AXI_HOME", str(fake_home / "store"))
    payload = call(home_cmd)
    assert payload.data["store"] == str(Path("~") / "store")


def test_home_without_jobs(home: Path) -> None:
    payload = call(home_cmd)
    assert payload.data["message"] == "0 videos indexed"
    assert payload.data["jobs"] == []
    assert payload.total == 0
    assert any("analyze-video-axi index <video>" in line for line in payload.help)
    assert payload.exit_code == 0


def test_home_shows_at_most_20_jobs(home: Path) -> None:
    for i in range(23):
        make_job(home, job_id=f"{i:016x}", created_at=f"2026-11-{i + 1:02d}T00:00:00+00:00")
    payload = call(home_cmd)
    assert len(payload.data["jobs"]) == 20
    assert payload.total == 23


def test_home_hook_mode_here(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_three(home)  # sources are <home>/workshop.mp4
    monkeypatch.chdir(home)
    payload = call(home_cmd, "--here", "--quiet-empty")
    assert payload.total == 3
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    quiet = call(home_cmd, "--here", "--quiet-empty")
    assert quiet.data == {}
    assert quiet.help == []
    assert quiet.exit_code == 0
    loud = call(home_cmd, "--here")
    assert loud.data["message"] == "0 videos indexed here"


def test_home_quiet_empty_without_here_still_prints_when_jobs(home: Path) -> None:
    make_job(home)
    assert call(home_cmd, "--quiet-empty").data["jobs"]
    assert call(home_cmd).total == 1


# --- jobs ----------------------------------------------------------------------------------------


def test_jobs_empty_store(home: Path) -> None:
    payload = call(jobs)
    assert payload.data["message"] == "0 videos indexed"
    assert payload.data["jobs"] == []
    assert payload.total == 0
    assert payload.exit_code == 0


def test_jobs_newest_first_with_paging(home: Path) -> None:
    make_three(home)
    payload = call(jobs, "--limit", "2", "--offset", "1")
    assert [r["id"] for r in payload.data["jobs"]] == [IDS[1], IDS[0]]
    assert payload.total == 3
    assert payload.offset == 1
    assert payload.rows_key == "jobs"
    assert set(payload.data["jobs"][0]) == {"id", "file", "duration", "status"}


def test_jobs_fields(home: Path) -> None:
    make_job(home)
    payload = call(jobs, "--fields", "id,created")
    assert payload.data["jobs"] == [{"id": JOB_ID, "created": "2026-12-01T10:00:00+00:00"}]
    with pytest.raises(CliError) as err:
        call(jobs, "--fields", "id,nope")
    assert err.value.code == 2


def test_jobs_rejects_bad_paging(home: Path) -> None:
    for argv in (["--limit", "0"], ["--offset", "-1"]):
        with pytest.raises(CliError) as err:
            call(jobs, *argv)
        assert err.value.code == 2


def test_jobs_skips_unreadable_manifest(home: Path) -> None:
    make_job(home)
    bad = home / "jobs" / "dddd000000000004"
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text("{not json", encoding="utf-8")
    payload = call(jobs)
    assert [r["id"] for r in payload.data["jobs"]] == [JOB_ID]


# --- show ----------------------------------------------------------------------------------------


def test_show_indexed_job(home: Path) -> None:
    job = make_job(home)
    payload = call(show, JOB_ID[:6])
    data = payload.data
    assert list(data) == ["job", "stages", "dead_air", "disk"]
    block = data["job"]
    assert block["id"] == JOB_ID
    assert block["file"] == "workshop.mp4"
    assert block["duration"] == "0:10:00"
    assert block["status"] == "indexed"
    assert block["scenes"] == 3
    assert block["frames"] == 8
    assert block["failed_frames"] == 0
    assert block["transcript"] == 12
    assert block["sounds"] == 2
    assert [s["name"] for s in data["stages"]] == [
        "probe",
        "deadair",
        "audio",
        "transcribe",
        "sounds",
        "frames",
        "describe",
        "scenes",
    ]
    assert all(s["status"] == "done" for s in data["stages"])
    assert data["dead_air"] == [{"start": "0:00:00", "end": "0:01:00", "reason": "silence"}]
    assert data["disk"].endswith(("B", "KB", "MB"))
    assert job.dir.exists()
    assert any("scenes " + JOB_ID in line for line in payload.help)


def test_show_prints_model_after_status(home: Path) -> None:
    make_job(home)  # a manifest without the model field: an older job
    block = call(show, JOB_ID).data["job"]
    assert block["model"] == "4b"
    keys = list(block)
    assert keys[keys.index("status") + 1] == "model"


def test_show_prints_the_stored_model(home: Path) -> None:
    job = make_job(home)
    manifest = job.manifest()
    manifest["options"] = {**manifest["options"], "model": "8b-4bit"}
    job.save_manifest(manifest)
    assert call(show, JOB_ID).data["job"]["model"] == "8b-4bit"


def test_show_job_still_indexing(home: Path) -> None:
    make_job(home, status="running")
    data = call(show, JOB_ID).data
    assert data["job"]["status"] == "running"
    stages = {s["name"]: s for s in data["stages"]}
    for name in ("probe", "deadair", "audio", "transcribe", "sounds", "frames"):
        assert stages[name]["status"] == "done"
    assert (stages["describe"]["status"], stages["describe"]["items"]) == ("running", 3)
    assert stages["describe"]["total"] == 8
    assert stages["scenes"]["status"] == "pending"
    assert data["job"]["scenes"] == 0  # scenes.json not written yet
    assert data["job"]["frames"] == 3


def test_show_running_when_locked(home: Path) -> None:
    job = make_job(home)
    with job_lock(job):
        assert call(show, JOB_ID).data["job"]["status"] == "running"
        assert call(jobs).data["jobs"][0]["status"] == "running"
    assert call(show, JOB_ID).data["job"]["status"] == "indexed"


def test_show_partial_job_counts_failed_frame(home: Path) -> None:
    make_job(home, status="partial")
    block = call(show, JOB_ID).data["job"]
    assert block["failed_frames"] == 1
    assert block["frames"] == 7


def test_show_failed_job_lists_reason(home: Path) -> None:
    make_job(home, status="failed")
    data = call(show, JOB_ID).data
    assert data["job"]["status"] == "failed"
    assert data["errors"] == [{"stage": "describe", "error": "out of memory"}]


def test_show_unknown_job(home: Path) -> None:
    make_job(home)
    with pytest.raises(CliError) as err:
        call(show, "deadbeef")
    assert any("analyze-video-axi jobs" in line for line in err.value.help)


def test_fmt_bytes() -> None:
    assert show.fmt_bytes(0) == "0 B"
    assert show.fmt_bytes(1023) == "1023 B"
    assert show.fmt_bytes(1536) == "1.5 KB"
    assert show.fmt_bytes(5 * 1024**2) == "5.0 MB"
    assert show.fmt_bytes(3 * 1024**3) == "3.0 GB"


# --- rm ------------------------------------------------------------------------------------------


def test_rm_job_twice(home: Path) -> None:
    job = make_job(home)
    first = call(rm, JOB_ID)
    assert first.data["removed"] == "job"
    assert first.data["freed_bytes"] > 0
    assert not job.dir.exists()
    second = call(rm, JOB_ID)
    assert second.exit_code == 0
    assert second.data["removed"] == "nothing"
    assert "nothing to remove" in second.data["note"]


def test_rm_work_keeps_index(home: Path) -> None:
    job = make_job(home)
    work = job.dir / "work"
    expected = sum(p.stat().st_size for p in work.rglob("*") if p.is_file())
    assert expected > 0
    payload = call(rm, JOB_ID, "--work")
    assert not work.exists()
    assert payload.data["removed"] == "work files"
    assert payload.data["freed_bytes"] == expected
    assert payload.data["freed"]
    # lookups still succeed
    assert len(job.load_scenes()["scenes"]) == 3
    assert call(show, JOB_ID).data["job"]["scenes"] == 3
    again = call(rm, JOB_ID, "--work")
    assert again.exit_code == 0 and again.data["removed"] == "nothing"


def test_rm_refuses_locked_job(home: Path) -> None:
    job = make_job(home)
    with job_lock(job), pytest.raises(CliError) as err:
        call(rm, JOB_ID)
    assert any("show " + JOB_ID in line for line in err.value.help)
    assert job.dir.exists()


def test_rm_by_prefix_and_unknown_prefix(home: Path) -> None:
    job = make_job(home)
    with pytest.raises(CliError):
        call(rm, "deadbeef")
    assert job.dir.exists()
    assert call(rm, JOB_ID[:6]).data["removed"] == "job"
    assert not job.dir.exists()


def test_rm_job_folder_without_manifest(home: Path) -> None:
    folder = home / "jobs" / "eeee000000000005"
    (folder / "frames").mkdir(parents=True)
    assert call(rm, "eeee000000000005").data["removed"] == "job"
    assert not folder.exists()


@pytest.mark.skipif(os.name != "nt", reason="read-only files block deletion on Windows only")
def test_rm_removes_read_only_files(home: Path) -> None:
    job = make_job(home)
    for path in (job.dir / "work").rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    call(rm, JOB_ID, "--work")
    assert not (job.dir / "work").exists()


# --- index --model -------------------------------------------------------------------------------


def test_index_passes_the_model_only_when_given(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[IndexOptions] = []

    def fake_run(
        video: Path, options: IndexOptions, *, force: bool, from_stage: str | None
    ) -> Payload:
        captured.append(options)
        return Payload(data={"job": {}})

    monkeypatch.setattr(pipeline, "run_index", fake_run)
    call(index_cmd, "talk.mp4")
    call(index_cmd, "talk.mp4", "--model", "8b-4bit")
    assert "model" not in captured[0]
    assert captured[1].get("model") == "8b-4bit"


def test_index_rejects_an_unknown_model_before_the_pipeline(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> Payload:
        raise AssertionError("the pipeline must not run")

    monkeypatch.setattr(pipeline, "run_index", forbidden)
    with pytest.raises(CliError) as caught:
        call(index_cmd, "talk.mp4", "--model", "16b")
    assert caught.value.code == 2 and caught.value.help
    assert "4b" in caught.value.message and "8b-4bit" in caught.value.message
    assert not (home / "jobs").exists()


def test_index_help_names_both_models() -> None:
    parser = argparse.ArgumentParser()
    index_cmd.configure(parser)
    text = parser.format_help()
    assert "--model NAME" in text and "4b" in text and "8b-4bit" in text
