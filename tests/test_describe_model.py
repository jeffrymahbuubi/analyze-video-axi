"""The describe and scenes stages load the job's description model and pick its prompt."""

import json
from pathlib import Path

import pytest

from analyze_video_axi import backends, models
from analyze_video_axi.contracts import CliError, Frame, Frames, IndexOptions, Job, StageContext
from analyze_video_axi.stages import describe
from analyze_video_axi.stages import scenes as scenes_stage
from helpers import FakeVlm, make_job

OPTIONS: IndexOptions = {
    "skip_dead_air": True,
    "max_frames": 900,
    "scene_threshold": 0.10,
    "device": "auto",
}
OPTIONS_8B: IndexOptions = {**OPTIONS, "model": "8b-4bit"}


def answer(motion: str = "scrolls the page") -> str:
    return json.dumps(
        {
            "kind": "code",
            "title": "A code",
            "description": "Shows a code.",
            "motion": motion,
            "text": "x = 1",
        }
    )


def pending_job(home: Path) -> Job:
    """The synthetic job with every frame reset to `pending` (frame 120000 has strip frames)."""
    job = make_job(home)
    doc: Frames = job.load_frames()
    for frame in doc["frames"]:
        frame.update(
            status="pending", kind="", title="", description="", text="", motion="", raw=""
        )
    job.save("frames", doc)
    return job


def ctx_of(job: Job, options: IndexOptions) -> StageContext:
    return StageContext(
        job=job, video=Path("workshop.mp4"), options=options, progress=lambda done, total: None
    )


def install(monkeypatch: pytest.MonkeyPatch, vlm: FakeVlm) -> list[tuple[str, str]]:
    """Fake `get_vlm`; returns the recorded `(device, model)` calls."""
    calls: list[tuple[str, str]] = []

    def get_vlm(device: str, model: str = "") -> FakeVlm:
        calls.append((device, model))
        return vlm

    monkeypatch.setattr(backends, "get_vlm", get_vlm)
    return calls


def interval_prompts(vlm: FakeVlm) -> list[str]:
    return [p for p, images in zip(vlm.prompts, vlm.images, strict=True) if len(images) > 1]


def keyframe_prompts(vlm: FakeVlm) -> list[str]:
    return [p for p, images in zip(vlm.prompts, vlm.images, strict=True) if len(images) == 1]


# ---- describe.run ------------------------------------------------------------------------


def test_8b_options_load_the_8b_and_use_the_p3_prompt(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    vlm = FakeVlm(lambda prompt, images: answer())
    calls = install(monkeypatch, vlm)

    result = describe.run(ctx_of(job, OPTIONS_8B))

    assert calls == [("auto", "8b-4bit")]
    assert result.failed == 0
    intervals = interval_prompts(vlm)
    assert intervals and all("never empty" in p for p in intervals)
    assert intervals == [
        describe.prompt_for(len(images), "p3") for images in vlm.images if len(images) > 1
    ]
    # a frame without strips: the shared keyframe prompt, and an empty motion
    assert set(keyframe_prompts(vlm)) == {describe.prompt_for(1)}
    frames = job.load_frames()["frames"]
    sent = {int(images[0].name[1:9]): images for images in vlm.images}  # called in size order
    unique = [f for f in frames if f["duplicate_of"] is None]
    assert sorted(sent) == sorted(f["ms"] for f in unique)
    for frame in unique:
        assert (frame["motion"] == "") == (len(sent[frame["ms"]]) == 1)


def test_options_without_a_model_load_the_4b_and_use_the_p2c_prompt(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    vlm = FakeVlm(lambda prompt, images: answer())
    calls = install(monkeypatch, vlm)

    describe.run(ctx_of(job, OPTIONS))

    assert calls == [("auto", "4b")]
    intervals = interval_prompts(vlm)
    assert intervals and all("never empty" not in p for p in intervals)
    assert intervals == [
        describe.prompt_for(len(images), "p2c") for images in vlm.images if len(images) > 1
    ]
    assert set(keyframe_prompts(vlm)) == {describe.prompt_for(1)}
    frames = [f for f in job.load_frames()["frames"] if f["duplicate_of"] is None]
    assert [f["motion"] for f in frames if f["ms"] != 120_000] == [""] * 7


def test_8b_no_visible_change_is_stored_empty_by_the_stage(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    install(monkeypatch, FakeVlm(lambda prompt, images: answer("No visible change.")))

    describe.run(ctx_of(job, OPTIONS_8B))

    frames = [f for f in job.load_frames()["frames"] if f["duplicate_of"] is None]
    assert all(f["status"] == "ok" and f["motion"] == "" for f in frames)


# ---- scenes.run --------------------------------------------------------------------------


def scene_answer(prompt: str, images: object) -> str:
    return json.dumps({"title": "A title", "summary": "A summary."})


@pytest.mark.parametrize(("options", "model"), [(OPTIONS_8B, "8b-4bit"), (OPTIONS, "4b")])
def test_scenes_load_the_job_model(
    home: Path, monkeypatch: pytest.MonkeyPatch, options: IndexOptions, model: str
) -> None:
    job = make_job(home)
    job.path("scenes").unlink()
    calls = install(monkeypatch, FakeVlm(scene_answer))

    result = scenes_stage.run(ctx_of(job, options))

    assert calls == [("auto", model)]
    assert result.failed == 0


# ---- real model --------------------------------------------------------------------------


def step_frame(ms: int, path: Path) -> Frame:
    return {
        "ms": ms,
        "file": path.name,
        "duplicate_of": None,
        "end_ms": ms + 6000,
        "activity": 0.5,
        "status": "pending",
        "kind": "",
        "title": "",
        "description": "",
        "text": "",
        "motion": "",
        "raw": "",
        "seconds": 0.0,
    }


@pytest.mark.gpu
def test_real_8b_describes_an_interval_with_a_motion(tmp_path: Path) -> None:
    """Needs the 8B folder under `ANALYZE_VIDEO_AXI_MODELS`, bitsandbytes and a CUDA GPU."""
    import torch
    from PIL import Image, ImageDraw, ImageFont

    try:
        models.require_vlm("8b-4bit", "cuda")
    except CliError as exc:
        pytest.skip(exc.message)
    if not torch.cuda.is_available():
        pytest.skip("4-bit loading needs a CUDA GPU")
    images: list[Path] = []
    for step in (1, 2, 3):
        path = tmp_path / f"step{step}.png"
        picture = Image.new("RGB", (640, 360), "white")
        # Large text: with the 10 px default font the later frames look the same to the model.
        font = ImageFont.load_default(size=72)
        ImageDraw.Draw(picture).text((40, 140), f"STEP {step}", fill="black", font=font)
        picture.save(path)
        images.append(path)

    frame = step_frame(0, images[0])
    backend = backends.get_vlm("cuda", model="8b-4bit")
    try:
        describe.describe_items(backend, [(frame, images)], prompt="p3")
    finally:
        backend.close()

    assert frame["status"] == "ok"
    assert frame["motion"] != ""
