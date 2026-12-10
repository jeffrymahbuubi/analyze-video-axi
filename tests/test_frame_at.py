"""`frame --at`: a whole second means the stored keyframe, which is seeked 1 ms early."""

import argparse
from pathlib import Path

import pytest
from PIL import Image

from analyze_video_axi.commands import frame as frame_command
from analyze_video_axi.contracts import CliError, Frame, Job
from helpers import make_job


def _frame(ms: int, duplicate_of: int | None = None) -> Frame:
    return {
        "ms": ms,
        "file": f"frames/t{ms:08d}.jpg",
        "duplicate_of": duplicate_of,
        "end_ms": ms + 1000,
        "activity": 0.0,
        "status": "pending",
        "kind": "",
        "title": "",
        "description": "",
        "text": "",
        "motion": "",
        "raw": "",
        "seconds": 0.0,
    }


# --- keyframe_in_second --------------------------------------------------------------------------


_CASES: list[tuple[list[Frame], tuple[int | None, list[int]]]] = [
    ([_frame(90033)], (90033, [])),
    ([_frame(90033), _frame(90500)], (90033, [90500])),
    ([_frame(90010, 80000), _frame(90400)], (90400, [])),
    ([_frame(90010, 80000)], (90010, [])),
    ([_frame(89999), _frame(91000)], (None, [])),
    ([], (None, [])),
]


@pytest.mark.parametrize(("frames", "expected"), _CASES)
def test_keyframe_in_second(frames: list[Frame], expected: tuple[int | None, list[int]]) -> None:
    assert frame_command.keyframe_in_second(90000, frames) == expected


# --- run -----------------------------------------------------------------------------------------


def _args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    frame_command.configure(parser)
    return parser.parse_args(list(argv))


@pytest.fixture
def seeks(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace `extract_exact_frame` by a fake that records its `ms` and writes a small JPEG."""
    calls: list[int] = []

    def fake(_source: Path, ms: int, out: Path, crop: tuple[int, int, int, int] | None) -> None:
        calls.append(ms)
        out.parent.mkdir(parents=True, exist_ok=True)
        size = (crop[2], crop[3]) if crop else (320, 180)
        Image.new("RGB", size, (200, 10, 10)).save(out, "JPEG")

    monkeypatch.setattr(frame_command, "extract_exact_frame", fake)
    return calls


def _job(home: Path, *keyframes: Frame) -> Job:
    """The synthetic job with `frames.json` replaced by `keyframes` and a source file present."""
    job = make_job(home)
    (home / "workshop.mp4").write_bytes(b"x")
    frames = job.load_frames()
    frames["frames"] = list(keyframes)
    job.save("frames", frames)
    return job


def test_whole_second_gives_the_stored_keyframe(home: Path, seeks: list[int]) -> None:
    job = _job(home, _frame(90033))
    payload = frame_command.run(_args(job.id, "--at", "0:01:30"))
    assert seeks == [90032]
    assert Path(str(payload.data["path"])).name == "t00090033.jpg"
    assert payload.data["at"] == "0:01:30"
    assert payload.data["seconds"] == 90.033
    assert "90.033" in payload.help[0]
    assert f"frame {job.id} --at 90.0" in payload.help[0]
    assert "crop" in payload.help[-1]


def test_decimals_are_used_as_given(home: Path, seeks: list[int]) -> None:
    job = _job(home, _frame(90033))
    payload = frame_command.run(_args(job.id, "--at", "90.0"))
    assert seeks == [90000]
    assert Path(str(payload.data["path"])).name == "t00090000.jpg"
    assert payload.data["seconds"] == 90.0
    assert not any("keyframe stored" in line for line in payload.help)


def test_exact_keyframe_time_seeks_one_ms_early_and_is_reused(home: Path, seeks: list[int]) -> None:
    job = _job(home, _frame(90033))
    frame_command.run(_args(job.id, "--at", "0:01:30"))
    assert seeks == [90032]
    again = frame_command.run(_args(job.id, "--at", "90.033"))
    assert seeks == [90032]  # same file, no new extraction
    assert Path(str(again.data["path"])).name == "t00090033.jpg"
    assert not any("keyframe stored" in line for line in again.help)


def test_exact_keyframe_time_alone(home: Path, seeks: list[int]) -> None:
    job = _job(home, _frame(90033))
    frame_command.run(_args(job.id, "--at", "90.033"))
    assert seeks == [90032]


def test_other_keyframes_of_the_second_are_named(home: Path, seeks: list[int]) -> None:
    job = _job(home, _frame(90033), _frame(90500))
    payload = frame_command.run(_args(job.id, "--at", "0:01:30"))
    assert seeks == [90032]
    assert any("Other keyframes in this second" in h and "--at 90.500" in h for h in payload.help)


def test_crop_with_keyframe(home: Path, seeks: list[int]) -> None:
    job = _job(home, _frame(90033))
    payload = frame_command.run(_args(job.id, "--at", "0:01:30", "--crop", "0,0,10,10"))
    assert seeks == [90032]
    assert Path(str(payload.data["path"])).name == "t00090033-0-0-10-10.jpg"
    assert not any("Zoom" in line for line in payload.help)


def test_keyframe_at_zero_does_not_seek_below_zero(home: Path, seeks: list[int]) -> None:
    job = _job(home, _frame(0))
    frame_command.run(_args(job.id, "--at", "0"))
    assert seeks == [0]


def test_second_without_keyframe_behaves_as_before(home: Path, seeks: list[int]) -> None:
    job = _job(home, _frame(91000))
    payload = frame_command.run(_args(job.id, "--at", "0:01:30"))
    assert seeks == [90000]
    assert Path(str(payload.data["path"])).name == "t00090000.jpg"
    assert payload.data["seconds"] == 90.0
    assert not any("keyframe stored" in line for line in payload.help)


def test_job_without_frames_json(home: Path, seeks: list[int]) -> None:
    job = _job(home, _frame(90033))
    job.path("frames").unlink()
    payload = frame_command.run(_args(job.id, "--at", "0:01:30"))
    assert seeks == [90000]
    assert Path(str(payload.data["path"])).name == "t00090000.jpg"


def test_time_past_the_end_still_fails(home: Path, seeks: list[int]) -> None:
    job = _job(home, _frame(90033))
    with pytest.raises(CliError) as err:
        frame_command.run(_args(job.id, "--at", "0:11:00"))
    assert err.value.code == 2
    assert seeks == []
