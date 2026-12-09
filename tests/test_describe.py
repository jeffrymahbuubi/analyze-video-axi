import json
import os
import shutil
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from analyze_video_axi import backends
from analyze_video_axi.contracts import (
    CliError,
    Frame,
    Frames,
    IndexOptions,
    Job,
    StageContext,
    read_json,
)
from analyze_video_axi.stages import describe
from helpers import FakeVlm, make_job

OPTIONS: IndexOptions = {
    "skip_dead_air": True,
    "max_frames": 900,
    "scene_threshold": 0.10,
    "device": "auto",
}


def answer(kind: str = "code", *, motion: str = "") -> str:
    return json.dumps(
        {
            "kind": kind,
            "title": f"A {kind}",
            "description": f"Shows a {kind}.",
            "text": "def parse(line):",
            "motion": motion,
        }
    )


def pending_job(home: Path) -> Job:
    """The synthetic job with every frame reset to `pending` (8 unique + 1 duplicate).

    All keyframe files get the same bytes: equal sizes keep the time order the tests below rely
    on (the batch order by file size has its own tests in `test_describe_order.py`).
    """
    job = make_job(home)
    doc: Frames = job.load_frames()
    for frame in doc["frames"]:
        frame.update(
            status="pending", kind="", title="", description="", text="", motion="", raw=""
        )
        frame["seconds"] = 0.0
    job.save("frames", doc)
    same = job.dir.joinpath(doc["frames"][0]["file"]).read_bytes()
    for frame in doc["frames"]:
        (job.dir / frame["file"]).write_bytes(same)
    return job


@pytest.fixture(autouse=True)
def clean_batch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(describe.BATCH_ENV, raising=False)


def make_ctx(
    job: Job, progress: list[tuple[int, int]] | None = None, *, device: str = "auto"
) -> StageContext:
    sink = progress if progress is not None else []
    return StageContext(
        job=job,
        video=Path("workshop.mp4"),
        options={**OPTIONS, "device": device},
        progress=lambda done, total: sink.append((done, total)),
    )


def use(monkeypatch: pytest.MonkeyPatch, vlm: FakeVlm) -> None:
    def fake_get_vlm(device: str, model: str = "4b") -> FakeVlm:
        return vlm

    monkeypatch.setattr(backends, "get_vlm", fake_get_vlm)


def unique(job: Job) -> list[Frame]:
    return [f for f in job.load_frames()["frames"] if f["duplicate_of"] is None]


# ---- parser -------------------------------------------------------------------------------


def test_parse_plain_json() -> None:
    fields = describe.parse_description(answer("terminal", motion="scrolling output"))
    assert fields == {
        "kind": "terminal",
        "title": "A terminal",
        "description": "Shows a terminal.",
        "text": "def parse(line):",
        "motion": "scrolling output",
    }


def test_parse_json_inside_markdown_fence_and_chatter() -> None:
    raw = f"Sure! Here it is:\n```json\n{answer('slide')}\n```\nHope that helps."
    fields = describe.parse_description(raw)
    assert fields is not None and fields["kind"] == "slide"


def test_parse_unknown_kind_becomes_other_and_kind_is_normalised() -> None:
    raw = json.dumps({"kind": "Spreadsheet", "title": "t", "description": "d"})
    fields = describe.parse_description(raw)
    assert fields is not None and fields["kind"] == "other"
    assert fields["text"] == "" and fields["motion"] == ""
    upper = describe.parse_description(
        json.dumps({"kind": " CODE ", "title": "t", "description": "d"})
    )
    assert upper is not None and upper["kind"] == "code"


def test_parse_title_is_cut_to_80_chars() -> None:
    raw = json.dumps({"kind": "code", "title": "x" * 200, "description": "d"})
    fields = describe.parse_description(raw)
    assert fields is not None and len(fields["title"]) == 80


def test_parse_text_list_is_joined() -> None:
    raw = json.dumps({"kind": "code", "title": "t", "description": "d", "text": ["a", "b"]})
    fields = describe.parse_description(raw)
    assert fields is not None and fields["text"] == "a\nb"


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "no json here",
        "{broken",
        "[1, 2]",
        "{}",
        '{"kind": "code", "title": "t"}',  # description missing
        '{"kind": 3, "title": "t", "description": "d"}',
        '{"kind": "code", "title": "t", "description": "d", "text": 5}',
        '{"kind": "code", "title": "t", "description": "d", "motion": {"a": 1}}',
    ],
)
def test_parse_rejects_invalid(raw: str) -> None:
    assert describe.parse_description(raw) is None


# Salvage: every raw answer is a raw string, so its backslashes are the ones the model wrote.
HEAD = '{"kind": "terminal", "title": "T", "description": "D.", "motion": "m", "text": "'
CUT_MARK_LINE = "\n" + describe.TEXT_CUT_MARK
LOOP_LINE = r"    ->where('category', $category)\n"


def salvaged(raw: str) -> dict[str, str]:
    fields = describe.parse_description(raw)
    assert fields is not None
    assert (fields["kind"], fields["title"], fields["description"], fields["motion"]) == (
        "terminal",
        "T",
        "D.",
        "m",
    )
    return fields


def test_parse_repairs_backslashes_json_does_not_allow() -> None:
    text = salvaged(
        HEAD + r'Line Http\Controllers\Export.php\n32 App\\Enums\\Category::value()."}'
    )["text"]
    assert text == "Line Http\\Controllers\\Export.php\n32 App\\Enums\\Category::value()."


def test_parse_real_phpstan_answer_with_invalid_escape() -> None:
    raw = (
        '{"kind": "terminal", "title": "PHPStan Analysis Error", "description": "A terminal '
        'shows PHPStan output.", "motion": "", "text": "Call to an undefined method '
        r'App\Enums\ExpenseCategory::value().\nmethod.notFound\n\n[ERROR] Found 1 error"}'
    )
    fields = describe.parse_description(raw)
    assert fields is not None and fields["kind"] == "terminal"
    assert fields["text"].startswith("Call to an undefined method App\\Enums\\ExpenseCategory::")
    assert fields["text"].endswith("[ERROR] Found 1 error")
    assert describe.TEXT_CUT_MARK not in fields["text"]


def test_parse_ignores_stray_characters_after_the_object() -> None:
    raw = HEAD + r'{\n\"type\": \"command\",\n"}"}'  # a complete object, then `"}`
    text = salvaged(raw)["text"]
    assert text.endswith('"command",') and describe.TEXT_CUT_MARK not in text
    assert describe.parse_description(answer() + "\nMore text {x}") is not None


def test_parse_accepts_a_raw_line_break_inside_a_string() -> None:
    assert salvaged(HEAD + 'a\nb"}')["text"] == "a\nb"


def test_parse_keeps_a_complete_text_with_repeated_lines() -> None:
    text = "ok\n" * 40
    raw = json.dumps(
        {"kind": "terminal", "title": "T", "description": "D.", "motion": "m", "text": text}
    )
    fields = salvaged(raw)
    assert fields["text"] == text.strip() and fields["text"].count("ok") == 40
    assert describe.TEXT_CUT_MARK not in fields["text"]


def test_parse_line_loop_keeps_the_screen_text_and_one_repeat() -> None:
    text = salvaged(HEAD + r"$query\n" + LOOP_LINE * 12)["text"]
    assert text.startswith("$query") and text.count("->where") == 1
    assert text.endswith(CUT_MARK_LINE)


def test_parse_real_shape_of_the_json_settings_loop() -> None:
    raw = (
        '{"kind": "code", "title": "JSON Settings File", "description": "A settings file.", '
        '"motion": "", "text": "{\\n\\"hooks\\": [\\n{\\n\\"type\\": \\"command\\",\\n'
        + ('{\\n\\"type\\": \\"command\\",\\n' * 8)
    )
    fields = describe.parse_description(raw)
    assert fields is not None and fields["title"] == "JSON Settings File"
    assert fields["text"].startswith('{\n"hooks": [') and fields["text"].endswith(CUT_MARK_LINE)
    assert fields["text"].count('"type": "command"') <= 2


def test_parse_block_loop_of_many_lines_keeps_one_copy() -> None:
    # Shape of the composer.json loop of slice run A5f: a block of about 700 characters repeated.
    names = ["helpers", "middleware", "providers", "commands", "events", "models"]
    names += ["repositories", "services", "traits", "contracts", "exceptions", "policies"]
    block = "".join(rf"      \"Resources/{n.title()}/\": \"resources/{n}/\",\n" for n in names)
    assert 600 < len(block) < describe.TRIM_MAX_PERIOD
    text = salvaged(HEAD + r"{\n  \"autoload\": {\n" + block * 3 + block[:200])["text"]
    assert text.startswith('{\n  "autoload": {') and text.endswith(CUT_MARK_LINE)
    assert text.count('"Resources/Helpers/"') == 1


def test_parse_newline_loop() -> None:
    text = salvaged(HEAD + r"Choose Files\nrulesets" + r"\n" * 150)["text"]
    assert text == "Choose Files\nrulesets" + CUT_MARK_LINE


def test_parse_escape_loop_of_a_real_terminal_answer() -> None:
    # The real loop is `\u001b[39m` (the escape byte) written over and over.
    text = salvaged(HEAD + r"error\n" + r"\u001b[39m" * 20)["text"]
    assert text.startswith("error\n") and text.endswith(CUT_MARK_LINE)
    assert text.count("\x1b[39m") <= 2


def test_parse_sentence_loop_keeps_the_sentence_once() -> None:
    text = salvaged(HEAD + "Done. " + "I added Claude above. " * 10)["text"]
    assert text.count("I added Claude above.") <= 1
    assert text.startswith("Done.") and text.endswith(CUT_MARK_LINE)


def test_parse_cut_at_the_answer_limit_keeps_what_was_written() -> None:
    text = salvaged(HEAD + r"Class App\\Tenancy\\Scope does not comply. Skipping")["text"]
    assert text == "Class App\\Tenancy\\Scope does not comply. Skipping" + CUT_MARK_LINE


@pytest.mark.parametrize("tail", ["\\", "\\u00", "\\u"])
def test_parse_cut_in_the_middle_of_an_escape_does_not_raise(tail: str) -> None:
    text = salvaged(HEAD + r"$query\n" + LOOP_LINE * 12 + tail)["text"]
    assert text.startswith("$query") and text.endswith(CUT_MARK_LINE)


def test_parse_cut_before_the_text_keeps_the_earlier_fields() -> None:
    raw = '{"kind": "code", "title": "T", "description": "D.", "motion": "typ'
    assert describe.parse_description(raw) == {
        "kind": "code",
        "title": "T",
        "description": "D.",
        "motion": "",
        "text": describe.TEXT_CUT_MARK,
    }


def test_parse_cut_inside_the_description_is_invalid() -> None:
    assert describe.parse_description('{"kind": "code", "title": "T", "description": "A sc') is None


def test_parse_long_cut_text_stays_within_the_limit_and_keeps_the_mark() -> None:
    numbers = " ".join(str(n) for n in range(1, 1101))
    assert len(numbers) > describe.TEXT_LIMIT
    text = salvaged(HEAD + numbers + r"\n" + LOOP_LINE * 12)["text"]
    assert len(text) <= describe.TEXT_LIMIT and text.endswith(CUT_MARK_LINE)
    assert text.startswith("1 2 3")


def test_parse_cut_text_that_is_all_repetition_leaves_only_the_mark() -> None:
    assert salvaged(HEAD + r"\n" * 100)["text"] == describe.TEXT_CUT_MARK


def test_pick_evenly() -> None:
    assert describe.pick_evenly([1, 2, 3], 6) == [1, 2, 3]
    picked = describe.pick_evenly(list(range(100)), 6)
    assert len(picked) == 6 and picked[0] == 0 and picked[-1] == 99


# ---- stage --------------------------------------------------------------------------------


def test_describes_every_unique_frame_and_never_the_duplicates(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    vlm = FakeVlm(lambda prompt, images: (time.sleep(0.01), answer())[1])
    use(monkeypatch, vlm)
    progress: list[tuple[int, int]] = []

    result = describe.run(make_ctx(job, progress))

    assert (result.items, result.failed) == (8, 0)
    assert len(vlm.prompts) == 8
    assert vlm.batches == [8]  # the default size 8 takes every frame in one call
    sent = {p.name for images in vlm.images for p in images}
    assert "t00105000.jpg" not in sent  # the duplicate frame is never sent
    frames = job.load_frames()["frames"]
    duplicate = next(f for f in frames if f["duplicate_of"] is not None)
    assert duplicate["status"] == "pending" and duplicate["title"] == ""
    for frame in unique(job):
        assert frame["status"] == "ok" and frame["kind"] == "code"
        assert frame["title"] == "A code" and frame["raw"] == answer()
        assert frame["seconds"] > 0  # model time is recorded per frame
    assert progress[0] == (0, 8) and progress[-1] == (8, 8)
    assert vlm.close_calls == 1
    assert set(vlm.max_new_tokens) == {describe.MAX_NEW_TOKENS}


def test_one_call_per_chunk_in_file_order(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = pending_job(home)
    monkeypatch.setattr(describe, "BATCH_SIZE", 3)
    vlm = FakeVlm([answer()])
    use(monkeypatch, vlm)
    progress: list[tuple[int, int]] = []

    describe.run(make_ctx(job, progress))

    assert vlm.batches == [3, 3, 2]
    assert [i[0].name for i in vlm.images] == [f"t{f['ms']:08d}.jpg" for f in unique(job)]
    assert progress == [(0, 8), (3, 8), (6, 8), (8, 8)]


def test_frames_of_one_chunk_share_the_call_time(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    monkeypatch.setattr(describe, "BATCH_SIZE", 4)
    use(monkeypatch, FakeVlm(lambda prompt, images: (time.sleep(0.01), answer())[1]))

    describe.run(make_ctx(job))

    seconds = [f["seconds"] for f in unique(job)]
    assert all(s > 0 for s in seconds)
    assert len(set(seconds[:4])) == 1 and len(set(seconds[4:])) == 1


def test_unchanged_screen_sends_no_strip_images_and_keeps_motion_empty(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    vlm = FakeVlm(lambda prompt, images: answer(motion="something moves"))
    use(monkeypatch, vlm)

    describe.run(make_ctx(job))

    by_first = {images[0].name: images for images in vlm.images}
    # 150000 is static (activity 0.0): one image, motion forced to empty
    assert [p.name for p in by_first["t00150000.jpg"]] == ["t00150000.jpg"]
    still = next(f for f in unique(job) if f["ms"] == 150_000)
    assert still["motion"] == ""
    # 120000 is active (0.6) and has strip frames in its interval: keyframe + 6 strip frames
    active_images = by_first["t00120000.jpg"]
    assert [p.name for p in active_images] == [
        "t00120000.jpg",
        *(f"s{ms:08d}.jpg" for ms in range(120_000, 130_001, 2000)),
    ][:7]
    active = next(f for f in unique(job) if f["ms"] == 120_000)
    assert active["motion"] == "something moves"
    prompt = vlm.prompts[[i[0].name for i in vlm.images].index("t00120000.jpg")]
    assert "6 later" in prompt
    assert "t00150000.jpg" not in str(prompt)


def test_active_frame_without_strip_frames_in_its_interval_goes_alone(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)  # 420000 has activity 0.2 but no strip files in [420000, 510000)
    vlm = FakeVlm(lambda prompt, images: answer(motion="x"))
    use(monkeypatch, vlm)

    describe.run(make_ctx(job))

    images = next(i for i in vlm.images if i[0].name == "t00420000.jpg")
    assert len(images) == 1
    assert next(f for f in unique(job) if f["ms"] == 420_000)["motion"] == ""


def test_one_bad_answer_is_retried_alone_and_its_neighbours_stay_ok(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    seen: dict[str, int] = {}

    def respond(prompt: str, images: Sequence[Path]) -> str:
        name = images[0].name
        seen[name] = seen.get(name, 0) + 1
        time.sleep(0.01)
        return "oops" if name == "t00240000.jpg" and seen[name] == 1 else answer()

    vlm = FakeVlm(respond)
    use(monkeypatch, vlm)

    result = describe.run(make_ctx(job))

    assert (result.items, result.failed) == (8, 0)
    assert vlm.batches == [8, 1]  # the retry is one call holding only the bad frame
    assert seen["t00240000.jpg"] == 2 and sum(seen.values()) == 9
    assert "not valid" in vlm.prompts[-1] and "not valid" not in "".join(vlm.prompts[:8])
    assert all(f["status"] == "ok" and f["raw"] == answer() for f in unique(job))
    retried = next(f for f in unique(job) if f["ms"] == 240_000)
    others = [f["seconds"] for f in unique(job) if f["ms"] != 240_000]
    assert retried["seconds"] > max(others)  # its share of the retry call is added


def test_unparseable_answer_twice_fails_that_frame_only(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)

    def respond(prompt: str, images: Sequence[Path]) -> str:
        return "I cannot do JSON" if images[0].name == "t00240000.jpg" else answer()

    vlm = FakeVlm(respond)
    use(monkeypatch, vlm)

    result = describe.run(make_ctx(job))

    assert (result.items, result.failed) == (7, 1)
    assert len(vlm.prompts) == 9  # 7 frames once, the bad one twice
    assert vlm.batches == [8, 1]  # one retry only, never a third attempt
    bad = next(f for f in unique(job) if f["ms"] == 240_000)
    assert bad["status"] == "failed" and bad["raw"] == "I cannot do JSON" and bad["title"] == ""
    assert all(f["status"] == "ok" for f in unique(job) if f["ms"] != 240_000)
    retry_prompts = [
        p for p, i in zip(vlm.prompts, vlm.images, strict=True) if i[0].name == "t00240000.jpg"
    ]
    assert "not valid" not in retry_prompts[0] and "not valid" in retry_prompts[1]


def test_retry_runs_once_per_chunk(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = pending_job(home)
    monkeypatch.setattr(describe, "BATCH_SIZE", 4)
    first_seen: set[str] = set()

    def respond(prompt: str, images: Sequence[Path]) -> str:
        name = images[0].name
        if name in {"t00060000.jpg", "t00090000.jpg", "t00240000.jpg"} and name not in first_seen:
            first_seen.add(name)
            return "oops"
        return answer()

    vlm = FakeVlm(respond)
    use(monkeypatch, vlm)

    result = describe.run(make_ctx(job))

    assert (result.items, result.failed) == (8, 0)
    assert vlm.batches == [4, 2, 4, 1]  # two bad frames in chunk 1 share one retry call


def test_cut_answer_is_salvaged_without_a_retry(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    loop = HEAD + r"$query\n" + LOOP_LINE * 12

    def respond(prompt: str, images: Sequence[Path]) -> str:
        return loop if images[0].name == "t00240000.jpg" else answer()

    vlm = FakeVlm(respond)
    use(monkeypatch, vlm)

    result = describe.run(make_ctx(job))

    assert (result.items, result.failed) == (8, 0)
    assert vlm.batches == [8]  # no second call for the salvaged frame
    cut = next(f for f in unique(job) if f["ms"] == 240_000)
    assert cut["status"] == "ok" and cut["raw"] == loop
    assert cut["title"] == "T" and cut["text"].endswith(CUT_MARK_LINE)


def test_answer_cut_inside_the_description_twice_fails_the_frame(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    cut = '{"kind": "code", "title": "T", "description": "A screen sho'

    def respond(prompt: str, images: Sequence[Path]) -> str:
        return cut if images[0].name == "t00240000.jpg" else answer()

    vlm = FakeVlm(respond)
    use(monkeypatch, vlm)

    result = describe.run(make_ctx(job))

    assert (result.items, result.failed) == (7, 1)
    assert vlm.batches == [8, 1]
    bad = next(f for f in unique(job) if f["ms"] == 240_000)
    assert bad["status"] == "failed" and bad["raw"] == cut and bad["text"] == ""


def test_killed_midway_then_rerun_describes_only_the_rest(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    monkeypatch.setattr(describe, "BATCH_SIZE", 3)
    calls = {"n": 0}

    def dying(prompt: str, images: Sequence[Path]) -> str:
        calls["n"] += 1
        if calls["n"] == 4:  # the first frame of chunk 2
            raise RuntimeError("boom")
        return answer()

    use(monkeypatch, FakeVlm(dying))
    with pytest.raises(RuntimeError, match="boom"):
        describe.run(make_ctx(job))
    assert [f["status"] for f in unique(job)].count("ok") == 3  # chunk 1 is kept

    second = FakeVlm([answer("slide")])
    use(monkeypatch, second)
    result = describe.run(make_ctx(job))

    assert (result.items, result.failed) == (8, 0)
    assert len(second.prompts) == 5  # only the five frames of chunk 2 and later
    assert second.close_calls == 1
    kept = [f for f in unique(job) if f["ms"] in (60_000, 90_000, 120_000)]
    assert all(f["kind"] == "code" for f in kept)  # not described again


def test_frames_json_is_saved_after_every_chunk(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    monkeypatch.setattr(describe, "BATCH_SIZE", 2)
    on_disk: list[int] = []

    def respond(prompt: str, images: Sequence[Path]) -> str:
        frames: Frames = read_json(job.path("frames"))
        on_disk.append(sum(1 for f in frames["frames"] if f["status"] == "ok"))
        return answer()

    use(monkeypatch, FakeVlm(respond))
    describe.run(make_ctx(job))

    assert on_disk == [0, 0, 2, 2, 4, 4, 6, 6]
    assert not hasattr(describe, "CHECKPOINT_EVERY")


def test_failed_frames_are_retried_on_rerun(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = make_job(home, status="partial")  # 510000 is failed, the rest ok
    vlm = FakeVlm([answer("webcam")])
    use(monkeypatch, vlm)

    result = describe.run(make_ctx(job))

    assert (result.items, result.failed) == (8, 0)
    assert [i[0].name for i in vlm.images] == ["t00510000.jpg"]


def test_nothing_to_do_loads_no_model(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = make_job(home)  # every unique frame already ok

    def boom(device: str, model: str = "4b") -> FakeVlm:
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(backends, "get_vlm", boom)

    result = describe.run(make_ctx(job))

    assert (result.items, result.failed) == (8, 0)


def test_missing_strip_files_name_the_frames_stage(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    monkeypatch.setattr(describe, "BATCH_SIZE", 2)
    shutil.rmtree(job.dir / "work" / "strip")
    vlm = FakeVlm([answer()])
    use(monkeypatch, vlm)

    with pytest.raises(CliError) as caught:
        describe.run(make_ctx(job))

    assert any("--from-stage frames" in line for line in caught.value.help)
    assert vlm.close_calls == 1
    # chunk 1 (60000, 90000) was described and saved; the active frame is in chunk 2
    assert [f["status"] for f in unique(job)][:3] == ["ok", "ok", "pending"]


def test_missing_frame_file_fails_that_frame_without_a_request(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    job.frame_path(330_000).unlink()
    vlm = FakeVlm([answer()])
    use(monkeypatch, vlm)

    result = describe.run(make_ctx(job))

    assert (result.items, result.failed) == (7, 1)
    missing = next(f for f in unique(job) if f["ms"] == 330_000)
    assert missing["status"] == "failed" and "frame file missing" in missing["raw"]
    assert vlm.batches == [7]
    assert "t00330000.jpg" not in {i[0].name for i in vlm.images}


def test_model_error_propagates_after_closing(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = pending_job(home)
    vlm = FakeVlm(error=CliError("out of GPU memory while describing"))
    use(monkeypatch, vlm)

    with pytest.raises(CliError, match="out of GPU memory"):
        describe.run(make_ctx(job))

    assert vlm.close_calls == 1


# ---- batch size ---------------------------------------------------------------------------


def test_batch_size_is_one_on_the_cpu_even_with_an_override(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = pending_job(home)
    monkeypatch.setenv(describe.BATCH_ENV, "12")
    vlm = FakeVlm([answer()])
    use(monkeypatch, vlm)

    describe.run(make_ctx(job, device="cpu"))

    assert vlm.batches == [1] * 8


def test_batch_size_default_and_override(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = make_ctx(pending_job(home))
    assert describe.batch_size(ctx) == describe.BATCH_SIZE == 8
    monkeypatch.setenv(describe.BATCH_ENV, "12")
    assert describe.batch_size(ctx) == 12
    monkeypatch.setenv(describe.BATCH_ENV, str(describe.BATCH_MAX))
    assert describe.batch_size(ctx) == 16
    monkeypatch.setenv(describe.BATCH_ENV, "1")
    assert describe.batch_size(ctx) == 1


def test_env_override_sets_the_chunk_size(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = pending_job(home)
    monkeypatch.setenv(describe.BATCH_ENV, "5")
    vlm = FakeVlm([answer()])
    use(monkeypatch, vlm)

    describe.run(make_ctx(job))

    assert vlm.batches == [5, 3]


@pytest.mark.parametrize("value", ["0", "17", "-1", "abc", "2.5", "1e1"])
def test_invalid_env_value_is_a_usage_error(
    home: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    job = pending_job(home)
    monkeypatch.setenv(describe.BATCH_ENV, value)

    def boom(device: str, model: str = "4b") -> FakeVlm:
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(backends, "get_vlm", boom)

    with pytest.raises(CliError) as caught:
        describe.run(make_ctx(job))

    assert caught.value.code == 2
    assert describe.BATCH_ENV in caught.value.message and "1 to 16" in caught.value.message


# ---- real model ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_real_model_describes_slice_frames(home: Path, tmp_path: Path) -> None:
    """Needs `ANALYZE_VIDEO_AXI_MODELS` (real weights) and `ANALYZE_VIDEO_AXI_SLICE` (the slice)."""
    from analyze_video_axi.backends.torch.runtime import vram_peak_mb
    from analyze_video_axi.media.ffmpeg import ffmpeg_bin, run_tool
    from analyze_video_axi.models import require_model

    slice_path = Path(os.environ.get("ANALYZE_VIDEO_AXI_SLICE", ""))
    if not slice_path.is_file():
        pytest.skip("set ANALYZE_VIDEO_AXI_SLICE to the benchmark slice")
    try:
        require_model("vlm")
    except CliError as exc:
        pytest.skip(exc.message)

    job = make_job(home)

    def grab(seconds: float, out: Path, width: int) -> None:
        cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-ss", str(seconds)]
        cmd.extend(["-i", str(slice_path), "-frames:v", "1", "-vf", f"scale={width}:-2"])
        cmd.append(str(out))
        run_tool(cmd, timeout=60)

    # a slide (t=1 s), a code frame (t=41 s), a terminal frame (t=81 s)
    grab(1, job.frame_path(60_000), 1280)
    grab(41, job.frame_path(120_000), 1280)
    grab(81, job.frame_path(150_000), 1280)
    # an interval after the 120000 frame: replace its strip files with 6 real low-res frames
    for ms in range(120_000, 130_001, 2000):
        grab(41 + (ms - 120_000) / 1000, job.strip_path(ms), 640)

    doc: Frames = job.load_frames()
    keep = {60_000, 120_000, 150_000}
    doc["frames"] = [f for f in doc["frames"] if f["ms"] in keep]
    for frame in doc["frames"]:
        frame.update(status="pending", kind="", title="", description="", text="", motion="")
    doc["frames"][1]["end_ms"] = 150_000
    job.save("frames", doc)

    result = describe.run(make_ctx(job))

    frames = job.load_frames()["frames"]
    for frame in frames:
        print(frame["ms"], frame["kind"], f"{frame['seconds']}s", ascii(frame["raw"]))
    print("peak VRAM MiB:", vram_peak_mb())
    assert (result.items, result.failed) == (3, 0)
    for frame in frames:
        assert frame["status"] == "ok"
        assert frame["title"] and frame["description"]
        assert frame["kind"] in describe.KINDS
    assert frames[0]["kind"] == "slide"

    # text-only call (scene summaries): no images, device "auto"
    vlm = backends.get_vlm("auto")
    try:
        started = time.perf_counter()
        reply = vlm.generate("Reply with the single word: ready", max_new_tokens=16)
        print("text-only reply:", ascii(reply), f"{time.perf_counter() - started:.2f}s")
        assert reply.strip()
    finally:
        vlm.close()
