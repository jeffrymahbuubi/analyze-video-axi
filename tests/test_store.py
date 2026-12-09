import hashlib
import os
import shutil
import time
from pathlib import Path

import pytest

from analyze_video_axi import store
from analyze_video_axi.contracts import STAGE_NAMES, CliError, IndexOptions
from analyze_video_axi.models import MODELS, OPTIONAL_MODELS
from helpers import JOB_ID, make_job

OPTIONS: IndexOptions = {
    "skip_dead_air": True,
    "max_frames": 900,
    "scene_threshold": 0.10,
    "device": "auto",
}


def _video(path: Path, content: bytes = b"video bytes") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


# --- locations ------------------------------------------------------------------------------------


def test_home_override(home: Path, tmp_path: Path) -> None:
    """Home override: the job folder is created under the override and nowhere else."""
    video = _video(tmp_path / "talk.mp4")
    job = store.create_job(video, store.job_id_for(video), OPTIONS)
    assert store.home_dir() == home
    assert store.jobs_root() == home / "jobs"
    assert job.dir.parent == home / "jobs"
    assert [p.name for p in tmp_path.iterdir() if p.name != "home"] == ["talk.mp4"]


def test_default_store_in_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.delenv("ANALYZE_VIDEO_AXI_HOME", raising=False)
    video = _video(tmp_path / "talk.mp4")
    job = store.create_job(video, store.job_id_for(video), OPTIONS)
    assert job.dir.parent == project.absolute() / ".analyze-video" / "jobs"
    assert (job.dir / "manifest.json").is_file()


def test_empty_home_variable_means_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANALYZE_VIDEO_AXI_HOME", "")
    assert store.home_dir() == tmp_path.absolute() / ".analyze-video"


def test_models_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANALYZE_VIDEO_AXI_MODELS", str(tmp_path / "m"))
    assert store.models_root() == tmp_path.absolute() / "m"
    monkeypatch.delenv("ANALYZE_VIDEO_AXI_MODELS")
    assert store.models_root() == Path.home() / ".analyze-video-axi" / "models"


# --- identity -------------------------------------------------------------------------------------


def test_job_id_is_sha256_prefix(tmp_path: Path) -> None:
    video = _video(tmp_path / "a.mp4", b"x" * 3_000_000)  # more than one read chunk
    assert store.job_id_for(video) == hashlib.sha256(b"x" * 3_000_000).hexdigest()[:16]


def test_job_id_missing_file_is_cli_error(tmp_path: Path) -> None:
    with pytest.raises(CliError):
        store.job_id_for(tmp_path / "nope.mp4")


def test_same_content_at_another_path(home: Path, tmp_path: Path) -> None:
    """Same content at another path: both runs get the same id and the second finds the job."""
    first = _video(tmp_path / "one" / "talk.mp4")
    second = tmp_path / "two" / "copy.mp4"
    second.parent.mkdir()
    shutil.copy(first, second)
    id_a, id_b = store.job_id_for(first), store.job_id_for(second)
    assert id_a == id_b
    job_a = store.create_job(first, id_a, OPTIONS)
    marker = job_a.manifest()
    marker["status"] = "indexed"
    job_a.save_manifest(marker)
    job_b = store.create_job(second, id_b, OPTIONS)
    assert job_b == job_a
    assert job_b.manifest()["status"] == "indexed"  # existing job returned as is
    assert job_b.manifest()["source"]["filename"] == "talk.mp4"
    assert len(store.list_jobs()) == 1


def test_create_job_manifest(home: Path, tmp_path: Path) -> None:
    video = _video(tmp_path / "talk.mp4", b"abc")
    job_id = store.job_id_for(video)
    manifest = store.create_job(video, job_id, OPTIONS).manifest()
    assert manifest["id"] == job_id
    assert manifest["schema"] == "analyze-video-axi/job/v1"
    assert manifest["status"] == "running"
    assert manifest["media"] is None
    assert manifest["options"] == OPTIONS
    assert manifest["source"] == {
        "path": str(video.absolute()),
        "filename": "talk.mp4",
        "size_bytes": 3,
        "sha256": hashlib.sha256(b"abc").hexdigest(),
    }
    assert list(manifest["stages"]) == list(STAGE_NAMES)
    assert all(s["status"] == "pending" for s in manifest["stages"].values())
    assert manifest["models"]["vlm"]["sha"] == "ebb281ec70b05090aa6165b016eac8ec08e71b17"
    assert manifest["models"]["asr"]["repo"] == "distil-whisper/distil-large-v3.5"
    assert (home / "jobs" / job_id / "frames").is_dir()
    assert (home / "jobs" / job_id / "work").is_dir()


# --- open / list ----------------------------------------------------------------------------------


def test_open_job_by_prefix_and_full_id(home: Path) -> None:
    job = make_job(home)
    assert store.open_job(JOB_ID) == job
    assert store.open_job(JOB_ID[:4]) == job
    assert store.open_job(JOB_ID[:6].upper()) == job


def test_open_job_unknown(home: Path) -> None:
    make_job(home)
    with pytest.raises(CliError) as info:
        store.open_job("deadbeef")
    assert info.value.code == 1
    assert "analyze-video-axi jobs" in info.value.help[0]


def test_open_job_unknown_with_no_store_at_all(home: Path) -> None:
    with pytest.raises(CliError) as info:
        store.open_job("deadbeef")
    assert info.value.code == 1


def test_open_job_prefix_too_short(home: Path) -> None:
    make_job(home)
    with pytest.raises(CliError) as info:
        store.open_job("3fa")
    assert info.value.code == 2


def test_ambiguous_prefix_lists_matching_ids(home: Path) -> None:
    """Ambiguous prefix: exit code 1 and the matching ids are listed."""
    make_job(home, job_id="3fa9c1d2e4b5a6f7")
    make_job(home, job_id="3fa9ffffffffffff")
    with pytest.raises(CliError) as info:
        store.open_job("3fa9")
    assert info.value.code == 1
    assert "3fa9c1d2e4b5a6f7" in info.value.message
    assert "3fa9ffffffffffff" in info.value.message
    assert store.open_job("3fa9c").id == "3fa9c1d2e4b5a6f7"


def test_list_jobs_newest_first(home: Path) -> None:
    assert store.list_jobs() == []
    old = make_job(home, job_id="aaaa000000000000", created_at="2026-12-01T10:00:00+00:00")
    new = make_job(home, job_id="bbbb000000000000", created_at="2026-12-02T10:00:00+00:00")
    mid = make_job(home, job_id="cccc000000000000", created_at="2026-12-01T20:00:00+00:00")
    (home / "jobs" / "junk").mkdir()  # no manifest: ignored
    assert store.list_jobs() == [new, mid, old]


# --- lock -----------------------------------------------------------------------------------------


def test_concurrent_index_is_refused(home: Path) -> None:
    """Concurrent index: the second holder fails at once and the help line points to `show`."""
    job = make_job(home)
    with store.job_lock(job):
        assert store.is_locked(job)
        with pytest.raises(CliError) as info, store.job_lock(job):
            pytest.fail("second lock must not be granted")
        assert info.value.code == 1
        assert "being indexed" in info.value.message
        assert f"analyze-video-axi show {JOB_ID}" in info.value.help[0]
    assert not store.is_locked(job)
    assert not (job.dir / "job.lock").exists()


def test_lock_released_after_error(home: Path) -> None:
    job = make_job(home)
    with pytest.raises(RuntimeError), store.job_lock(job):
        raise RuntimeError("stage crashed")
    assert not store.is_locked(job)
    with store.job_lock(job):
        pass


def _age(lock: Path, seconds: float) -> None:
    then = time.time() - seconds
    os.utime(lock, (then, then))


def test_stale_lock_is_taken_over(home: Path) -> None:
    """Stale lock: a lock untouched for 15 minutes is taken over."""
    job = make_job(home)
    lock = job.dir / "job.lock"
    lock.write_text("pid 1\n", encoding="utf-8")
    _age(lock, 15 * 60)
    assert not store.is_locked(job)
    with store.job_lock(job):
        assert store.is_locked(job)
    assert not lock.exists()


def test_lock_just_under_ten_minutes_still_holds(home: Path) -> None:
    job = make_job(home)
    lock = job.dir / "job.lock"
    lock.write_text("pid 1\n", encoding="utf-8")
    _age(lock, 540)
    assert store.is_locked(job)
    with pytest.raises(CliError), store.job_lock(job):
        pass


def test_beat_refreshes_the_lock(home: Path) -> None:
    job = make_job(home)
    with store.job_lock(job) as beat:
        lock = job.dir / "job.lock"
        _age(lock, 580)
        beat()
        assert time.time() - lock.stat().st_mtime < 5
        _age(lock, 580)
        assert store.is_locked(job)


# --- dir_size -------------------------------------------------------------------------------------


def test_dir_size(tmp_path: Path) -> None:
    assert store.dir_size(tmp_path / "missing") == 0
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"1234")
    (tmp_path / "y.bin").write_bytes(b"12")
    assert store.dir_size(tmp_path) == 6
    assert store.dir_size(tmp_path / "y.bin") == 2


# --- description model in the manifest ------------------------------------------------------------


def test_create_job_without_model_records_the_4b_pin(home: Path, tmp_path: Path) -> None:
    video = _video(tmp_path / "talk.mp4")
    manifest = store.create_job(video, store.job_id_for(video), OPTIONS).manifest()
    assert manifest["models"]["vlm"] == {
        "repo": MODELS["vlm"].repo,
        "sha": MODELS["vlm"].sha,
        "quant": None,
    }
    assert "model" not in manifest["options"]


def test_create_job_with_8b_records_the_8b_pin(home: Path, tmp_path: Path) -> None:
    video = _video(tmp_path / "talk.mp4")
    options: IndexOptions = {**OPTIONS, "model": "8b-4bit"}
    manifest = store.create_job(video, store.job_id_for(video), options).manifest()
    assert manifest["models"]["vlm"] == {
        "repo": OPTIONAL_MODELS["vlm-8b"].repo,
        "sha": OPTIONAL_MODELS["vlm-8b"].sha,
        "quant": "nf4",
    }
    assert manifest["options"].get("model") == "8b-4bit"
    assert manifest["models"]["asr"]["repo"] == MODELS["asr"].repo


def test_job_id_does_not_depend_on_the_model(tmp_path: Path) -> None:
    video = _video(tmp_path / "talk.mp4")
    assert store.job_id_for(video) == hashlib.sha256(b"video bytes").hexdigest()[:16]
