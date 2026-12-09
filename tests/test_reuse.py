"""Tests for `stages/reuse.py` and its use in the describe stage (fake VLM, jobs in tmp_path)."""

import json
from pathlib import Path

import pytest

from analyze_video_axi import backends, pipeline
from analyze_video_axi.bench import reparse
from analyze_video_axi.contracts import (
    STAGE_NAMES,
    CliError,
    Frame,
    Frames,
    IndexOptions,
    Job,
    StageContext,
    StageResult,
)
from analyze_video_axi.stages import describe, reuse
from helpers import FakeVlm, make_job

OPTIONS: IndexOptions = {
    "skip_dead_air": True,
    "max_frames": 900,
    "scene_threshold": 0.10,
    "device": "auto",
}
GOOD = json.dumps(
    {
        "kind": "slide",
        "title": "A slide",
        "description": "Shows a slide.",
        "text": "hello",
        "motion": "",
    }
)
BAD = "not json at all"


@pytest.fixture(autouse=True)
def clean_batch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(describe.BATCH_ENV, raising=False)


def row(ms: int, status: str = "pending", same_as: int | None = None) -> Frame:
    frame: Frame = {
        "ms": ms,
        "file": f"frames/t{ms:08d}.jpg",
        "duplicate_of": None,
        "end_ms": ms + 1000,
        "activity": 0.0,
        "status": status,
        "kind": "code" if status == "ok" else "",
        "title": f"title {ms}" if status == "ok" else "",
        "description": f"desc {ms}" if status == "ok" else "",
        "text": f"text {ms}" if status == "ok" else "",
        "motion": f"motion {ms}" if status == "ok" else "",
        "raw": f"raw {ms}" if status == "ok" else "",
        "seconds": 2.5 if status == "ok" else 0.0,
    }
    if same_as is not None:
        frame["same_as"] = same_as
    return frame


def build(home: Path, rows: list[Frame], *, duplicate: tuple[int, int] | None = None) -> Job:
    """A job whose frames.json holds `rows` (plus one duplicate row) and a JPEG file per row."""
    job = make_job(home)
    frames = list(rows)
    if duplicate is not None:
        dup = row(duplicate[0])
        dup["duplicate_of"] = duplicate[1]
        frames.append(dup)
    frames.sort(key=lambda f: f["ms"])
    doc: Frames = {"strip_step_ms": 2000, "cap_hit": False, "frames": frames}
    job.save("frames", doc)
    for frame in frames:
        path = job.dir / frame["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"j" * (frame["ms"] // 10 + 1))
    return job


def ctx_for(job: Job, progress: list[tuple[int, int]] | None = None) -> StageContext:
    sink = progress if progress is not None else []
    return StageContext(
        job=job,
        video=Path("workshop.mp4"),
        options=OPTIONS,
        progress=lambda done, total: sink.append((done, total)),
    )


def run(
    monkeypatch: pytest.MonkeyPatch,
    job: Job,
    vlm: FakeVlm,
    progress: list[tuple[int, int]] | None = None,
) -> StageResult:
    def fake_get_vlm(device: str, model: str = "4b") -> FakeVlm:
        return vlm

    monkeypatch.setattr(backends, "get_vlm", fake_get_vlm)
    return describe.run(ctx_for(job, progress))


def called(vlm: FakeVlm) -> list[int]:
    return [int(i[0].name[1:9]) for i in vlm.images]


def by_ms(job: Job) -> dict[int, Frame]:
    return {f["ms"]: f for f in job.load_frames()["frames"]}


def never_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(device: str, model: str = "4b") -> FakeVlm:
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(backends, "get_vlm", fail)


# ---- reuse.py functions --------------------------------------------------------------------


def test_first_pass_leaves_out_frames_that_wait_for_a_source() -> None:
    frames = [
        row(1000),  # no same_as
        row(2000, same_as=1000),  # waits for 1000
        row(3000, "failed"),  # failed, no same_as: asked again
        row(4000, "ok", same_as=1000),  # already ok: not asked
        row(5000, same_as=999),  # source is not a unique frame: asked itself
    ]
    assert [f["ms"] for f in reuse.first_pass(frames)] == [1000, 3000, 5000]


def test_first_pass_keeps_input_order() -> None:
    frames = [row(3000), row(1000), row(2000)]
    assert [f["ms"] for f in reuse.first_pass(frames)] == [3000, 1000, 2000]


def test_copy_answers_copies_the_four_fields_and_resets_the_rest() -> None:
    source = row(1000, "ok")
    copy = row(2000, same_as=1000)
    copy["raw"] = "stale"
    copy["seconds"] = 9.0
    copy["motion"] = "stale motion"

    again = reuse.copy_answers([source, copy])

    assert again == []
    assert copy["status"] == "ok"
    assert (copy["kind"], copy["title"], copy["description"], copy["text"]) == (
        "code",
        "title 1000",
        "desc 1000",
        "text 1000",
    )
    assert copy["motion"] == "" and copy["raw"] == "" and copy["seconds"] == 0.0
    assert copy.get("same_as") == 1000
    assert source["motion"] == "motion 1000" and source["raw"] == "raw 1000"  # source untouched


def test_copy_answers_returns_frames_whose_source_failed_or_waits() -> None:
    failed = row(1000, "failed")
    pending = row(2000)
    waits_failed = row(3000, same_as=1000)
    waits_pending = row(4000, same_as=2000)

    again = reuse.copy_answers([failed, pending, waits_failed, waits_pending])

    assert [f["ms"] for f in again] == [3000, 4000]
    assert waits_failed["status"] == "pending" and waits_pending["status"] == "pending"


def test_copy_answers_does_not_touch_ok_frames_or_frames_without_source() -> None:
    source = row(1000, "ok")
    own = row(2000, "ok", same_as=1000)  # described by the model itself in a second round
    alone = row(3000)
    orphan = row(4000, same_as=77)

    again = reuse.copy_answers([source, own, alone, orphan])

    assert again == []  # neither is a frame waiting for a source in `unique`
    assert own["raw"] == "raw 2000" and own["seconds"] == 2.5 and own["text"] == "text 2000"
    assert alone["status"] == "pending" and orphan["status"] == "pending"


def test_is_copy_needs_same_as_ok_and_empty_raw() -> None:
    copy = row(2000, "ok", same_as=1000)
    copy["raw"] = ""
    assert reuse.is_copy(copy)
    assert not reuse.is_copy(row(2000, "ok", same_as=1000))  # has its own raw answer
    assert not reuse.is_copy(row(2000, "ok"))  # no same_as
    pending = row(2000, same_as=1000)
    assert not reuse.is_copy(pending)
    failed = row(2000, "failed", same_as=1000)
    assert not reuse.is_copy(failed)


def test_note_of_counts_copies() -> None:
    copy = row(2000, "ok", same_as=1000)
    copy["raw"] = ""
    assert reuse.note_of([row(1000, "ok"), copy]) == "1 frames reuse an earlier answer"
    assert reuse.note_of([row(1000, "ok")]) == ""


# ---- describe stage ------------------------------------------------------------------------


def test_stage_describes_sources_once_and_copies_to_the_rest(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000), row(2000), row(3000, same_as=1000), row(4000, same_as=1000)])
    vlm = FakeVlm([GOOD])

    result = run(monkeypatch, job, vlm)

    assert sorted(called(vlm)) == [1000, 2000]  # the model is asked only for the sources
    frames = by_ms(job)
    assert all(f["status"] == "ok" for f in frames.values())
    for ms in (3000, 4000):
        assert frames[ms]["raw"] == "" and frames[ms]["seconds"] == 0.0
        assert frames[ms]["title"] == "A slide" and frames[ms]["motion"] == ""
        assert frames[ms]["duplicate_of"] is None and frames[ms].get("same_as") == 1000
    assert frames[1000]["raw"] == GOOD and "same_as" not in frames[1000]
    assert (result.items, result.failed) == (4, 0)
    assert result.note == "2 frames reuse an earlier answer"


def test_stage_copies_the_answer_of_the_source_not_of_the_frame(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000), row(2000), row(3000, same_as=2000)])

    def respond(prompt: str, images: object) -> str:
        return GOOD.replace("A slide", f"slide {len(vlm.prompts)}")

    vlm = FakeVlm(respond)
    run(monkeypatch, job, vlm)

    frames = by_ms(job)
    assert frames[3000]["title"] == frames[2000]["title"] != frames[1000]["title"]


def test_stage_leaves_the_duplicate_rows_alone(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = build(home, [row(1000), row(3000, same_as=1000)], duplicate=(2000, 1000))

    result = run(monkeypatch, job, FakeVlm([GOOD]))

    frames = by_ms(job)
    assert frames[2000]["duplicate_of"] == 1000 and frames[2000]["status"] == "pending"
    assert (result.items, result.failed) == (2, 0)


def test_stage_describes_a_frame_itself_when_its_source_failed(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000), row(2000), row(3000, same_as=1000), row(4000, same_as=2000)])

    def respond(prompt: str, images: object) -> str:
        return BAD if len(vlm.images) and vlm.images[-1][0].name == "t00001000.jpg" else GOOD

    vlm = FakeVlm(respond)
    result = run(monkeypatch, job, vlm)

    frames = by_ms(job)
    assert frames[1000]["status"] == "failed"
    assert frames[3000]["status"] == "ok" and frames[3000]["raw"] == GOOD  # its own answer
    assert frames[4000]["raw"] == "" and frames[4000]["title"] == "A slide"  # copy of 2000
    assert called(vlm).count(3000) == 1 and 4000 not in called(vlm)
    assert (result.items, result.failed) == (3, 1)
    assert result.note == "1 frames reuse an earlier answer"


def test_second_round_frames_are_described_in_one_batch_ordered_by_size(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [row(1000), row(2000, same_as=1000), row(3000, same_as=1000)]
    job = build(home, rows)
    (job.dir / "frames/t00003000.jpg").write_bytes(b"j")  # smaller than 2000
    vlm = FakeVlm(lambda prompt, images: BAD if images[0].name == "t00001000.jpg" else GOOD)

    run(monkeypatch, job, vlm)

    assert vlm.batches == [1, 1, 2]  # the source, its retry, then both waiting frames together
    assert called(vlm) == [1000, 1000, 3000, 2000]  # smallest file first in the second round


def test_a_failed_source_with_a_failed_second_round_leaves_the_frame_failed(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000), row(2000, same_as=1000)])

    result = run(monkeypatch, job, FakeVlm([BAD]))

    frames = by_ms(job)
    assert frames[1000]["status"] == "failed" and frames[2000]["status"] == "failed"
    assert (result.items, result.failed) == (0, 2)
    assert result.note == ""


def test_resume_after_a_kill_before_the_copies_loads_no_model(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000, "ok"), row(2000, same_as=1000), row(3000, "ok")])
    never_loaded(monkeypatch)

    result = describe.run(ctx_for(job))

    frames = by_ms(job)
    assert frames[2000]["status"] == "ok" and frames[2000]["raw"] == ""
    assert frames[2000]["title"] == "title 1000"
    assert result.note == "all frames already described" and result.items == 3
    stored = job.path("frames").read_bytes()  # the copies were saved: a second run changes nothing
    describe.run(ctx_for(job))
    assert job.path("frames").read_bytes() == stored


def test_stage_without_work_does_not_save(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy = row(2000, "ok", same_as=1000)
    copy["raw"] = ""
    job = build(home, [row(1000, "ok"), copy])
    never_loaded(monkeypatch)
    stored = job.path("frames").read_bytes()
    original = job.path("frames").stat().st_mtime_ns

    result = describe.run(ctx_for(job))

    assert job.path("frames").read_bytes() == stored
    assert job.path("frames").stat().st_mtime_ns == original
    assert result.note == "all frames already described"


def test_resume_describes_a_frame_whose_failed_source_is_ok_now_by_copy(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # source failed last run (asked again), the frame waits for it
    job = build(home, [row(1000, "failed"), row(2000, same_as=1000)])
    vlm = FakeVlm([GOOD])

    run(monkeypatch, job, vlm)

    assert called(vlm) == [1000]
    assert by_ms(job)[2000]["raw"] == ""


def test_resume_with_only_waiting_frames_of_a_failed_source_describes_them(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a frame whose source is `failed` and the source is itself in first_pass: both asked
    job = build(home, [row(1000, "failed"), row(2000, same_as=1000), row(3000, "ok")])
    vlm = FakeVlm([BAD])

    result = run(monkeypatch, job, vlm)

    assert sorted(set(called(vlm))) == [1000, 2000]
    assert result.failed == 2


def test_a_source_that_is_not_a_unique_frame_is_described_by_the_model(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000, same_as=555)])
    vlm = FakeVlm([GOOD])

    result = run(monkeypatch, job, vlm)

    assert called(vlm) == [1000]
    assert by_ms(job)[1000]["raw"] == GOOD and result.note == ""


def test_progress_counts_frames_with_a_final_status(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000), row(2000), row(3000, same_as=1000), row(4000, same_as=2000)])
    progress: list[tuple[int, int]] = []

    run(monkeypatch, job, FakeVlm([GOOD]), progress)

    assert progress[0] == (0, 4)  # copies wait for their sources
    assert progress[-1] == (4, 4)
    assert all(total == 4 for _, total in progress)
    assert [d for d, _ in progress] == sorted(d for d, _ in progress)


def test_progress_reaches_the_total_when_a_source_failed(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000), row(2000, same_as=1000)])
    progress: list[tuple[int, int]] = []

    run(monkeypatch, job, FakeVlm([BAD]), progress)

    assert progress[-1] == (2, 2)


def test_a_bad_batch_override_stops_before_the_model_loads(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000)])
    never_loaded(monkeypatch)
    monkeypatch.setenv(describe.BATCH_ENV, "0")

    with pytest.raises(CliError):
        describe.run(ctx_for(job))


def test_model_failure_keeps_the_finished_frames_and_closes_the_model(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000), row(2000, same_as=1000)])
    vlm = FakeVlm(error=RuntimeError("boom"))

    with pytest.raises(RuntimeError):
        run(monkeypatch, job, vlm)

    assert vlm.close_calls == 1
    assert by_ms(job)[2000]["status"] == "pending"  # the copy waits for the next run


def test_rerun_from_describe_describes_the_sources_again_and_refills_the_copies(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000), row(2000), row(3000, same_as=1000), row(4000, same_as=2000)])
    run(monkeypatch, job, FakeVlm([GOOD]))
    names: list[str] = list(STAGE_NAMES)

    # what `index --from-stage describe` does before the stage runs
    pipeline._clear_descriptions(job, names, names.index("describe"))  # pyright: ignore[reportPrivateUsage]
    cleared = by_ms(job)
    assert all(f["status"] == "pending" and f["raw"] == "" for f in cleared.values())
    assert cleared[3000].get("same_as") == 1000  # the marks survive the reset

    vlm = FakeVlm([GOOD.replace("A slide", "A new slide")])
    result = run(monkeypatch, job, vlm)

    assert sorted(called(vlm)) == [1000, 2000]  # the sources are described again
    frames = by_ms(job)
    for ms in (3000, 4000):
        assert frames[ms]["status"] == "ok" and frames[ms]["raw"] == ""
        assert frames[ms]["title"] == "A new slide"
    assert result.note == "2 frames reuse an earlier answer"


def test_frames_without_any_same_as_key_are_described_one_by_one(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build(home, [row(1000), row(2000), row(3000)])
    assert all("same_as" not in f for f in by_ms(job).values())
    vlm = FakeVlm([GOOD])

    result = run(monkeypatch, job, vlm)

    assert sorted(called(vlm)) == [1000, 2000, 3000]
    frames = by_ms(job)
    assert all(f["status"] == "ok" and f["raw"] == GOOD for f in frames.values())
    assert all("same_as" not in f for f in frames.values())
    assert (result.items, result.failed, result.note) == (3, 0, "")


# ---- bench.reparse -------------------------------------------------------------------------


def test_reparse_skips_copied_answers() -> None:
    source = row(1000, "ok")
    copy = row(2000, "ok", same_as=1000)
    copy["raw"] = ""
    doc: Frames = {"strip_step_ms": 2000, "cap_hit": False, "frames": [source, copy]}

    def parse(raw: str) -> dict[str, str] | None:
        return None  # nothing parses: every frame with a raw answer would be "changed"

    result = reparse.count_salvage(doc, parse)

    assert result["changed_ok"] == [1000]  # the copy has no raw to compare
    assert result["unique"] == 2 and result["failed_before"] == 0
