"""Tests for the batch order by keyframe size, the long-block trim rule and `answer_complete`."""

import json
from pathlib import Path

import pytest

from analyze_video_axi import backends
from analyze_video_axi.contracts import (
    Frame,
    Frames,
    IndexOptions,
    Job,
    StageContext,
    StageResult,
)
from analyze_video_axi.stages import describe
from helpers import FakeVlm, make_job

OPTIONS: IndexOptions = {
    "skip_dead_air": True,
    "max_frames": 900,
    "scene_threshold": 0.10,
    "device": "auto",
}
GOOD = json.dumps(
    {"kind": "code", "title": "A code", "description": "Shows code.", "text": "x", "motion": ""}
)
HEAD = '{"kind": "code", "title": "T", "description": "D.", "motion": "", "text": "head '
MARK = describe.TEXT_CUT_MARK


@pytest.fixture(autouse=True)
def clean_batch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(describe.BATCH_ENV, raising=False)


def row(ms: int, status: str = "pending") -> Frame:
    return {
        "ms": ms,
        "file": f"frames/t{ms:08d}.jpg",
        "duplicate_of": None,
        "end_ms": ms + 1000,
        "activity": 0.0,
        "status": status,
        "kind": "code" if status == "ok" else "",
        "title": "",
        "description": "",
        "text": "",
        "motion": "",
        "raw": "",
        "seconds": 0.0,
    }


def build(home: Path, sizes: dict[int, int], done: tuple[int, ...] = ()) -> Job:
    """A job with one unique frame per entry of `sizes` (ms -> file bytes; 0 = no file)."""
    job = make_job(home)
    rows = [row(ms, "ok" if ms in done else "pending") for ms in sorted(sizes)]
    doc: Frames = {"strip_step_ms": 2000, "cap_hit": False, "frames": rows}
    job.save("frames", doc)
    for ms, size in sizes.items():
        path = job.dir / f"frames/t{ms:08d}.jpg"
        path.unlink(missing_ok=True)
        if size:
            path.write_bytes(b"j" * size)
    return job


def ctx_for(job: Job, device: str = "auto") -> StageContext:
    return StageContext(
        job=job,
        video=Path("workshop.mp4"),
        options={**OPTIONS, "device": device},
        progress=lambda done, total: None,
    )


def run(
    monkeypatch: pytest.MonkeyPatch, job: Job, device: str = "auto"
) -> tuple[FakeVlm, StageResult]:
    vlm = FakeVlm([GOOD])

    def fake_get_vlm(device: str, model: str = "4b") -> FakeVlm:
        return vlm

    monkeypatch.setattr(backends, "get_vlm", fake_get_vlm)
    return vlm, describe.run(ctx_for(job, device))


def called(vlm: FakeVlm) -> list[int]:
    """The ms of the frames in the order the model was asked (the keyframe is the first image)."""
    return [int(i[0].name[1:9]) for i in vlm.images]


# ---- batch order ----------------------------------------------------------------------------


def test_batch_order_sorts_by_size_then_time(tmp_path: Path) -> None:
    (tmp_path / "frames").mkdir()
    frames = [row(3000), row(1000), row(2000), row(4000)]
    for ms, size in {1000: 5, 2000: 5, 3000: 1, 4000: 9}.items():
        (tmp_path / f"frames/t{ms:08d}.jpg").write_bytes(b"j" * size)

    ordered = describe.batch_order(tmp_path, frames)

    assert [f["ms"] for f in ordered] == [3000, 1000, 2000, 4000]
    assert ordered is not frames and ordered[0] is frames[0]  # a new list, the frames themselves
    assert [f["ms"] for f in frames] == [3000, 1000, 2000, 4000]


def test_batch_order_counts_a_missing_file_as_size_zero(tmp_path: Path) -> None:
    (tmp_path / "frames").mkdir()
    (tmp_path / "frames/t00001000.jpg").write_bytes(b"j")
    ordered = describe.batch_order(tmp_path, [row(1000), row(2000)])
    assert [f["ms"] for f in ordered] == [2000, 1000]


def test_sixteen_frames_form_two_calls_split_by_size(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the eight smallest files are at the even positions: spread over the whole video
    sizes = {1000 * i: (100 + i if i % 2 == 0 else 5000 + i) for i in range(16)}
    job = build(home, sizes)

    vlm, result = run(monkeypatch, job)

    assert vlm.batches == [8, 8] and result.failed == 0
    assert sorted(called(vlm)[:8]) == [1000 * i for i in range(0, 16, 2)]
    assert sorted(called(vlm)[8:]) == [1000 * i for i in range(1, 16, 2)]
    assert called(vlm)[:8] == [1000 * i for i in range(0, 16, 2)]  # smallest first


def test_equal_sizes_keep_time_order(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = build(home, {1000 * i: 100 for i in range(10)})
    vlm, _ = run(monkeypatch, job)
    assert called(vlm) == [1000 * i for i in range(10)]


def test_missing_file_sorts_first_and_is_stored_as_failed(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, {1000: 50, 2000: 0, 3000: 10})

    vlm, result = run(monkeypatch, job)

    assert called(vlm) == [3000, 1000]  # no request for the missing file
    missing = next(f for f in job.load_frames()["frames"] if f["ms"] == 2000)
    assert missing["status"] == "failed" and "frame file missing" in missing["raw"]
    assert (result.items, result.failed) == (2, 1)


def test_resumed_job_orders_only_the_frames_not_ok(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, {1000: 1, 2000: 90, 3000: 80, 4000: 70}, done=(1000, 4000))

    vlm, result = run(monkeypatch, job)

    assert called(vlm) == [3000, 2000]  # 1000 and 4000 are finished and not asked again
    assert result.items == 4


def test_frames_json_stays_in_time_order_with_the_same_fields(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, {1000: 90, 2000: 10, 3000: 50, 4000: 30})
    before = job.load_frames()["frames"]

    run(monkeypatch, job)

    after = job.load_frames()["frames"]
    assert [f["ms"] for f in after] == [1000, 2000, 3000, 4000]
    for old, new in zip(before, after, strict=True):
        assert new.keys() == old.keys()
        for key in ("ms", "file", "duplicate_of", "end_ms", "activity"):
            assert new[key] == old[key]
        assert new["status"] == "ok" and new["raw"] == GOOD and new["kind"] == "code"


def test_batch_one_describes_every_frame_once(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = build(home, {1000: 90, 2000: 10, 3000: 50, 4000: 30})

    vlm, _ = run(monkeypatch, job, device="cpu")

    assert vlm.batches == [1, 1, 1, 1]
    assert sorted(called(vlm)) == [1000, 2000, 3000, 4000]


# ---- trim rule for a block written twice ----------------------------------------------------

WORDS = " ".join(f"w{n}" for n in range(1, 100))
BLOCK = WORDS[:290] + " ENDMARK. "  # 300 characters, ends with a space; no shorter repeat inside
assert len(BLOCK) == 300


def cut_text(text: str) -> str:
    fields = describe.parse_description(HEAD + text)
    assert fields is not None
    return fields["text"]


def test_block_written_twice_and_started_a_third_time_keeps_one_copy() -> None:
    text = cut_text(BLOCK * 2 + BLOCK[:30])
    assert text.startswith("head w1 w2") and text.endswith(MARK)
    assert text.count("ENDMARK") == 1


def test_block_written_twice_and_ten_characters_more_is_kept_whole() -> None:
    text = cut_text(BLOCK * 2 + BLOCK[:10])
    assert text.count("ENDMARK") == 2 and text.endswith(BLOCK[:10].rstrip() + "\n" + MARK)


def test_short_line_repeated_two_and_a_half_times_is_kept_whole() -> None:
    line = "error: cannot connect to host 10.0.0.77\\n"  # 40 characters once decoded
    assert len(json.loads(f'"{line}"')) == 40
    text = cut_text(line * 2 + line[:20])
    assert text.count("error:") == 3


def test_complete_answer_with_the_block_twice_is_unchanged() -> None:
    raw = json.dumps(
        {"kind": "code", "title": "T", "description": "D.", "motion": "", "text": BLOCK * 2}
    )
    fields = describe.parse_description(raw)
    assert fields is not None
    assert fields["text"] == (BLOCK * 2).strip() and MARK not in fields["text"]


# ---- answer_complete ------------------------------------------------------------------------


def test_answer_complete_whole_object() -> None:
    assert describe.answer_complete(GOOD)


def test_answer_complete_object_with_stray_text_after_it() -> None:
    assert describe.answer_complete(GOOD + "\nHope this helps!")
    assert describe.answer_complete("```json\n" + GOOD + "\n```")


def test_answer_complete_with_invalid_backslash_escapes() -> None:
    raw = '{"kind": "code", "title": "T", "description": "D.", "motion": "", "text": "C:\\php\\x"}'
    with pytest.raises(ValueError):
        json.loads(raw)
    assert describe.answer_complete(raw)


def test_answer_complete_is_false_for_a_text_cut_off() -> None:
    assert not describe.answer_complete(HEAD + "cut in the mid")
    assert not describe.answer_complete(GOOD[:-2])


def test_answer_complete_is_false_without_an_object() -> None:
    assert not describe.answer_complete("")
    assert not describe.answer_complete("no object here")
