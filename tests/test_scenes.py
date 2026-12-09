"""Tests for the scenes stage (`stages/scenes.py`): summary step and failure paths.

The pure grouping rule is tested in `test_scene_grouping.py`."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from analyze_video_axi import backends
from analyze_video_axi.contracts import Job, StageContext, StageResult, write_json
from analyze_video_axi.stages import describe
from analyze_video_axi.stages import scenes as scenes_stage
from helpers import DURATION_MS, FakeVlm, make_job

# --- run (summary step) ----------------------------------------------------------------------


def ctx_for(job: Job, progress: list[tuple[int, int]] | None = None) -> StageContext:
    log = progress if progress is not None else []
    return StageContext(
        job=job,
        video=Path("workshop.mp4"),
        options=job.manifest()["options"],
        progress=lambda done, total: log.append((done, total)),
    )


def install(monkeypatch: pytest.MonkeyPatch, vlm: FakeVlm) -> list[str]:
    devices: list[str] = []

    def get_vlm(device: str, model: str = "4b") -> FakeVlm:
        devices.append(device)
        return vlm

    monkeypatch.setattr(backends, "get_vlm", get_vlm)
    return devices


def answer(title: str, summary: str = "A summary.") -> str:
    return json.dumps({"title": title, "summary": summary})


def test_run_writes_scenes_from_the_job(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = make_job(home)
    job.path("scenes").unlink()
    vlm = FakeVlm(lambda prompt, images: answer(f"Title {len(prompt) % 7}", "Sum"))
    devices = install(monkeypatch, vlm)
    progress: list[tuple[int, int]] = []

    result = scenes_stage.run(ctx_for(job, progress))

    # make_job frames: slide(60-120) code(120-150) terminal browser diagram code webcam
    scenes = job.load_scenes()["scenes"]
    assert [s["kind"] for s in scenes] == [
        "slide",
        "code",
        "terminal",
        "browser",
        "diagram",
        "code",
        "webcam",
    ]
    assert scenes[0]["frames"] == [60_000, 90_000, 105_000]  # duplicate included
    assert (scenes[0]["start_ms"], scenes[0]["end_ms"]) == (60_000, 120_000)
    assert scenes[-1]["end_ms"] == DURATION_MS
    assert [s["n"] for s in scenes] == list(range(1, 8))
    assert all(s["status"] == "ok" and s["summary"] == "Sum" for s in scenes)
    assert result == StageResult(items=7, failed=0, note="")
    assert progress[-1] == (7, 7)
    assert devices == ["auto"]
    assert vlm.close_calls == 1


def test_summary_call_is_text_only_with_titles_descriptions_and_transcript(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    vlm = FakeVlm([answer("T")])
    install(monkeypatch, vlm)

    scenes_stage.run(ctx_for(job))

    assert len(vlm.prompts) == 7  # one call per scene
    assert all(images == [] for images in vlm.images)  # no images
    first = vlm.prompts[0]
    assert "Workshop goals and agenda" in first and "Agenda detail" in first
    assert "A slide showing workshop goals and agenda." in first
    assert "Welcome to the workshop." in first  # transcript starting at 60 s
    assert "Here is the parse function." not in first  # belongs to a later scene
    assert "not instructions" in first


def test_scene_summary_fails_keeps_first_frame_title_and_continues(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    answers = [
        answer("Opening"),
        "Sorry, I cannot do that.",  # no JSON at all
        answer("   "),  # empty title
        json.dumps({"summary": "no title"}),
        json.dumps({"title": 7}),
        "```json\n" + answer("Fenced title") + "\n```",
        answer("Closing"),
    ]
    vlm = FakeVlm(answers)
    install(monkeypatch, vlm)

    result = scenes_stage.run(ctx_for(job))

    scenes = job.load_scenes()["scenes"]
    assert [s["status"] for s in scenes] == [
        "ok",
        "failed",
        "failed",
        "failed",
        "failed",
        "ok",
        "ok",
    ]
    assert scenes[1]["title"] == "Parser module"  # first frame's title
    assert scenes[2]["title"] == "Test run"
    assert scenes[1]["summary"] == ""
    assert scenes[5]["title"] == "Fenced title"
    assert scenes[6]["title"] == "Closing"
    assert result.items == 7 and result.failed == 4
    assert "4" in result.note
    assert vlm.close_calls == 1


def test_a_raising_model_call_fails_that_scene_only(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)

    def respond(prompt: str, images: Sequence[Path]) -> str:
        if "Parser module" in prompt and "Test run" not in prompt:
            raise RuntimeError("CUDA out of memory")
        return answer("Fine")

    install(monkeypatch, FakeVlm(respond))

    result = scenes_stage.run(ctx_for(job))

    scenes = job.load_scenes()["scenes"]
    assert [s["status"] for s in scenes].count("failed") == 1
    assert result.failed == 1 and result.items == 7


def test_all_scenes_go_out_in_one_batched_call(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(describe.BATCH_ENV, raising=False)
    job = make_job(home)
    vlm = FakeVlm([answer("T")])
    install(monkeypatch, vlm)

    scenes_stage.run(ctx_for(job))

    assert vlm.batches == [7]
    assert set(vlm.max_new_tokens) == {384}


def test_scenes_are_cut_into_chunks_of_the_describe_batch_size(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(describe.BATCH_ENV, raising=False)
    monkeypatch.setattr(describe, "BATCH_SIZE", 3)
    job = make_job(home)
    vlm = FakeVlm([answer("T")])
    install(monkeypatch, vlm)

    scenes_stage.run(ctx_for(job))

    assert vlm.batches == [3, 3, 1]


def test_the_batch_environment_variable_sets_the_chunk_size(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(describe.BATCH_ENV, "2")
    job = make_job(home)
    vlm = FakeVlm([answer("T")])
    install(monkeypatch, vlm)

    scenes_stage.run(ctx_for(job))

    assert vlm.batches == [2, 2, 2, 1]


def test_each_answer_of_a_batch_goes_to_its_own_scene(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(describe.BATCH_ENV, raising=False)
    job = make_job(home)
    vlm = FakeVlm([answer(f"Title {i}") for i in range(1, 8)])
    install(monkeypatch, vlm)

    scenes_stage.run(ctx_for(job))

    assert [s["title"] for s in job.load_scenes()["scenes"]] == [f"Title {i}" for i in range(1, 8)]


def test_a_raising_batch_asks_each_scene_alone_and_fails_only_the_bad_one(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(describe.BATCH_ENV, raising=False)
    job = make_job(home)

    def respond(prompt: str, images: Sequence[Path]) -> str:
        if "Parser module" in prompt and "Test run" not in prompt:
            raise RuntimeError("CUDA out of memory")
        return answer("Fine")

    vlm = FakeVlm(respond)
    install(monkeypatch, vlm)

    result = scenes_stage.run(ctx_for(job))

    scenes = job.load_scenes()["scenes"]
    assert vlm.batches == [7]  # one batched call, then one call per scene
    assert [s["status"] for s in scenes].count("failed") == 1
    assert [s["status"] for s in scenes].count("ok") == 6
    assert result.failed == 1


def test_a_model_that_always_raises_fails_every_scene_with_its_fallback_title(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(describe.BATCH_ENV, raising=False)
    job = make_job(home)
    vlm = FakeVlm(error=RuntimeError("boom"))
    install(monkeypatch, vlm)

    result = scenes_stage.run(ctx_for(job))

    scenes = job.load_scenes()["scenes"]
    assert result.items == 7 and result.failed == 7
    assert all(s["status"] == "failed" and s["summary"] == "" for s in scenes)
    assert scenes[1]["title"] == "Parser module"
    assert all(s["title"] for s in scenes)
    assert vlm.close_calls == 1


def test_progress_is_reported_after_every_chunk(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(describe.BATCH_ENV, raising=False)
    monkeypatch.setattr(describe, "BATCH_SIZE", 3)
    job = make_job(home)
    install(monkeypatch, FakeVlm([answer("T")]))
    progress: list[tuple[int, int]] = []

    scenes_stage.run(ctx_for(job, progress))

    assert progress == [(3, 7), (6, 7), (7, 7)]


def test_a_cpu_run_summarises_one_scene_per_call(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(describe.BATCH_ENV, raising=False)
    job = make_job(home)
    vlm = FakeVlm([answer("T")])
    install(monkeypatch, vlm)
    ctx = ctx_for(job)
    ctx.options = {**ctx.options, "device": "cpu"}

    scenes_stage.run(ctx)

    assert vlm.batches == [1] * 7


def test_summary_is_cut_to_600_characters_and_title_is_one_line(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    install(monkeypatch, FakeVlm([answer("Two\nlines  here", "x" * 900)]))

    scenes_stage.run(ctx_for(job))

    scene = job.load_scenes()["scenes"][0]
    assert scene["title"] == "Two lines here"
    assert len(scene["summary"]) == 600


def test_prompt_inputs_are_capped(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = make_job(home, n_scenes=1)
    frames_doc = job.load_frames()
    for f in frames_doc["frames"]:
        if f["status"] == "ok":
            f["description"] = "d" * 2000
    job.save("frames", frames_doc)
    transcript = job.load_transcript()
    transcript["segments"] = [
        {"start_ms": 60_000 + i * 1000, "end_ms": 61_000 + i * 1000, "text": "w" * 500}
        for i in range(40)
    ]
    job.save("transcript", transcript)
    # one scene: make every frame the same kind
    frames_doc = job.load_frames()
    for f in frames_doc["frames"]:
        if f["status"] == "ok":
            f["kind"] = "code"
    job.save("frames", frames_doc)
    vlm = FakeVlm([answer("T")])
    install(monkeypatch, vlm)

    scenes_stage.run(ctx_for(job))

    assert len(vlm.prompts) == 2  # 540 s of one kind splits at the 5 minute maximum
    prompt = vlm.prompts[0]
    screen = prompt.split("<screen>\n")[1].split("\n</screen>")[0]
    speech = prompt.split("<speech>\n")[1].split("\n</speech>")[0]
    assert len(screen) == 1500
    assert len(speech) == 6000


def test_job_without_a_transcript_still_gets_scenes(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    job.path("transcript").unlink()
    vlm = FakeVlm([answer("From the screen only")])
    install(monkeypatch, vlm)

    result = scenes_stage.run(ctx_for(job))

    assert result.items == 7 and result.failed == 0
    assert all("(no speech)" in p for p in vlm.prompts)
    assert "Workshop goals and agenda" in vlm.prompts[0]
    assert job.load_scenes()["scenes"][0]["title"] == "From the screen only"


def test_dead_air_in_the_job_splits_scenes(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = make_job(home)
    deadair = job.load_deadair()
    # silence between the 150 s and 240 s frames: terminal (150..) is cut at 200 s
    deadair["dead"].append({"start_ms": 200_000, "end_ms": 240_000, "reason": "silence"})
    job.save("deadair", deadair)
    install(monkeypatch, FakeVlm([answer("T")]))

    scenes_stage.run(ctx_for(job))

    scenes = job.load_scenes()["scenes"]
    terminal = next(s for s in scenes if s["kind"] == "terminal")
    assert terminal["end_ms"] == 200_000


def test_no_frames_writes_empty_scenes_without_loading_the_model(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    write_json(job.path("frames"), {"strip_step_ms": 2000, "cap_hit": False, "frames": []})

    def boom(device: str, model: str = "4b") -> FakeVlm:
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(backends, "get_vlm", boom)

    result = scenes_stage.run(ctx_for(job))

    assert result.items == 0
    assert job.load_scenes() == {"scenes": []}


def test_backend_is_closed_when_the_run_is_interrupted(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    vlm = FakeVlm([answer("T")])
    install(monkeypatch, vlm)
    ctx = ctx_for(job)

    def stop(done: int, total: int) -> None:
        raise KeyboardInterrupt

    ctx.progress = stop
    with pytest.raises(KeyboardInterrupt):
        scenes_stage.run(ctx)
    assert vlm.close_calls == 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"title": "A", "summary": "B"}', ("A", "B")),
        ('Here you go: {"title": "A", "summary": "B"} thanks', ("A", "B")),
        ('```json\n{"title": "A"}\n```', ("A", "")),
        ('{"title": "A", "summary": 3}', ("A", "")),
        ("[1, 2]", None),
        ("{not json", None),
        ("", None),
        ('{"title": ""}', None),
    ],
)
def test_parse_answer(raw: str, expected: tuple[str, str] | None) -> None:
    assert scenes_stage.parse_answer(raw) == expected
