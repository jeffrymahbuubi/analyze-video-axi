"""Tests for `bench/faith.py`: add, describe, sheet and score on a synthetic job, fake model."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from analyze_video_axi import backends, models
from analyze_video_axi.backends.torch import runtime
from analyze_video_axi.bench import faith, faithset, make_judge_sheet
from analyze_video_axi.contracts import Job, read_json, write_json
from helpers import FakeVlm, make_job

JOB_PREFIX = "3fa9c1d2"
ID_60 = f"{JOB_PREFIX}-00060000"
ID_120 = f"{JOB_PREFIX}-00120000"  # the active frame: its keyframe comes with 6 strip frames
ID_150 = f"{JOB_PREFIX}-00150000"


def run(capsys: pytest.CaptureFixture[str], *argv: str | int | Path) -> tuple[int, str, str]:
    code = faith.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def judge_sheet(path: Path, job: Job, labels: dict[int, tuple[bool | None, str]]) -> Path:
    """A bench judge sheet of the frames in `labels` (ms -> label, note), as the bench writes it."""
    sheet = make_judge_sheet(job, 8, 0)
    items: list[dict[str, Any]] = []
    for item in sheet["items"]:
        if item["ms"] in labels:
            item["label"], item["note"] = labels[item["ms"]]
            items.append(item)
    sheet["items"] = items
    write_json(path, sheet)
    return path


def answer_json(title: str = "A title") -> str:
    return json.dumps(
        {"kind": "code", "title": title, "description": "Shows code.", "text": "x", "motion": "m"}
    )


@pytest.fixture
def job(home: Path) -> Job:
    return make_job(home)


@pytest.fixture
def set_dir(tmp_path: Path) -> Path:
    return tmp_path / "faith-set"


@pytest.fixture
def built(job: Job, set_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    """A set with the dev frames at 60 s, 120 s and 150 s (the 60 s one labelled false)."""
    sheet = judge_sheet(
        tmp_path / "judge.json",
        job,
        {60_000: (False, "wrong name"), 120_000: (True, ""), 150_000: (None, "")},
    )
    code, _, _ = run(capsys, "add", set_dir, "--job", job.id, "--split", "dev", "--sheet", sheet)
    assert code == 0
    return set_dir


def fake_model(monkeypatch: pytest.MonkeyPatch, vlm: FakeVlm) -> FakeVlm:

    def get_vlm(device: str, model: str = "4b") -> FakeVlm:
        return vlm

    monkeypatch.setattr(backends, "get_vlm", get_vlm)
    return vlm


# --- add -----------------------------------------------------------------------------------------


def test_add_sheet_copies_images_and_writes_item_stored_answer_and_labels(built: Path) -> None:
    doc = faithset.load_set(built)
    items = {i["id"]: i for i in doc["items"]}
    assert set(items) == {ID_60, ID_120, ID_150}
    assert items[ID_60]["split"] == "dev"
    assert items[ID_60]["time"] == "0:01:00"
    assert items[ID_60]["images"] == [f"images/{ID_60}/k.jpg"]
    assert items[ID_120]["images"] == [f"images/{ID_120}/k.jpg"] + [
        f"images/{ID_120}/s{n}.jpg" for n in range(1, 7)
    ]
    assert all((built / rel).exists() for i in doc["items"] for rel in i["images"])

    stored = faithset.load_answers(built, "stored")
    assert stored["prompt_sha"] is None
    assert stored["model"]["repo"].startswith("Qwen/")
    assert stored["answers"][ID_120]["title"] == "Parser module"
    assert stored["answers"][ID_120]["motion"] == "typing a function body"

    sheet = faithset.load_sheet(built, "stored")
    assert sheet is not None
    rows = {r["id"]: r for r in sheet["items"]}
    assert (rows[ID_60]["label"], rows[ID_60]["note"]) == (False, "wrong name")
    assert rows[ID_120]["label"] is True
    assert rows[ID_150]["label"] is None
    assert rows[ID_60]["image"] == str((built / items[ID_60]["images"][0]).resolve())
    assert rows[ID_120]["strips"] == 6


def test_add_the_same_frames_again_adds_nothing(
    built: Path, job: Job, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = (built / "set.json").read_text(encoding="utf-8")
    sheet = judge_sheet(tmp_path / "again.json", job, {60_000: (True, "changed my mind")})
    code, out, _ = run(capsys, "add", built, "--job", job.id, "--split", "dev", "--sheet", sheet)
    assert code == 0
    assert json.loads(out) == {"set": str(built), "added": 0, "skipped": 1, "items": 3}
    assert (built / "set.json").read_text(encoding="utf-8") == before
    labels = faithset.load_sheet(built, "stored")
    assert labels is not None
    assert next(r for r in labels["items"] if r["id"] == ID_60)["label"] is False


def test_add_with_unknown_split_or_missing_sheet_is_exit_code_2(
    job: Job, set_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sheet = judge_sheet(tmp_path / "judge.json", job, {60_000: (True, "")})
    code, _, err = run(
        capsys, "add", set_dir, "--job", job.id, "--split", "train", "--sheet", sheet
    )
    assert code == 2
    assert "split" in err
    gone = tmp_path / "gone.json"
    code, _, err = run(capsys, "add", set_dir, "--job", job.id, "--split", "dev", "--sheet", gone)
    assert code == 2
    assert err.startswith("error:")
    assert not (set_dir / "set.json").exists()


def test_add_sample_twice_gives_other_frames_and_never_a_failed_one(
    home: Path, set_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = make_job(home, status="partial")  # the 510 s frame is failed
    seen: list[str] = []
    for _ in range(2):
        code, out, _ = run(
            capsys, "add", set_dir, "--job", job.id, "--split", "test", "--sample", 3, "--seed", 1
        )
        assert code == 0
        assert json.loads(out)["added"] == 3
        ids = [i["id"] for i in faithset.load_set(set_dir)["items"]]
        seen += ids[len(seen) :]
    assert len(seen) == len(set(seen)) == 6
    assert f"{JOB_PREFIX}-00510000" not in seen
    assert all(i["split"] == "test" for i in faithset.load_set(set_dir)["items"])
    # the stored sheet lists the new frames, to be labelled
    sheet = faithset.load_sheet(set_dir, "stored")
    assert sheet is not None
    assert len(sheet["items"]) == 6 and all(r["label"] is None for r in sheet["items"])


def test_add_golden_sets_strings_and_kind(
    job: Job, set_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = tmp_path / "golden.json"
    write_json(
        golden,
        {
            "video": "workshop.mp4",
            "items": [
                {"type": "text", "id": "t1", "time": "0:01:00", "strings": ["Agenda", "Goals"]},
                {"type": "kind", "id": "k1", "time": "0:01:05", "kind": "slide"},
                {"type": "text", "id": "t2", "time": "0:02:10", "strings": ["def parse"]},
                {
                    "type": "speech",
                    "id": "s1",
                    "start": "0:01:00",
                    "end": "0:01:30",
                    "terms": ["a"],
                },
            ],
        },
    )
    code, _, _ = run(
        capsys, "add", set_dir, "--job", job.id, "--split", "golden", "--golden", golden
    )
    assert code == 0
    items = {i["id"]: i for i in faithset.load_set(set_dir)["items"]}
    assert set(items) == {ID_60, ID_120}
    assert items[ID_60]["strings"] == ["Agenda", "Goals"]
    assert items[ID_60]["kind"] == "slide"
    assert items[ID_120]["strings"] == ["def parse"]
    assert items[ID_120]["kind"] is None
    assert len(items[ID_120]["images"]) == 7
    assert faithset.load_sheet(set_dir, "stored") is None  # golden frames are not judged


# --- describe ------------------------------------------------------------------------------------


def test_describe_gives_one_answer_per_item_in_batches_and_closes_the_model(
    built: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vlm = fake_model(monkeypatch, FakeVlm([answer_json()]))
    code, out, _ = run(
        capsys, "describe", built, "--run", "p1", "--device", "cpu", "--batch", 2, "--model", "4b"
    )
    assert code == 0
    assert json.loads(out) == {"run": "p1", "items": 3, "failed": 0, "batch": 2}
    assert vlm.batches == [2, 1]
    assert vlm.close_calls == 1
    doc = faithset.load_answers(built, "p1")
    assert set(doc["answers"]) == {ID_60, ID_120, ID_150}
    assert doc["answers"][ID_60]["status"] == "ok"
    assert doc["answers"][ID_60]["motion"] == ""  # sent with one image: motion is empty
    assert doc["answers"][ID_120]["motion"] == "m"
    assert doc["prompt_sha"] == faith.prompt_sha()
    assert len(doc["prompt_sha"]) == 12
    assert doc["model"]["quant"] is None
    assert (doc["crop"], doc["zoom"], doc["batch"]) == (None, 1.0, 2)
    # the active frame went to the model with its keyframe and 6 strip frames
    assert any(len(images) == 7 for images in vlm.images)


def test_describe_closes_the_model_when_it_raises(
    built: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vlm = fake_model(monkeypatch, FakeVlm(error=RuntimeError("out of memory")))
    with pytest.raises(RuntimeError):
        faith.main(["describe", str(built), "--run", "p1", "--device", "cpu"])
    assert vlm.close_calls == 1
    assert not faithset.answers_file(built, "p1").exists()


def test_describe_refuses_an_existing_run_without_force(
    built: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vlm = fake_model(monkeypatch, FakeVlm([answer_json("first")]))
    assert run(capsys, "describe", built, "--run", "p1", "--device", "cpu")[0] == 0
    calls = len(vlm.batches)
    code, _, err = run(capsys, "describe", built, "--run", "p1", "--device", "cpu")
    assert code == 2
    assert "--force" in err
    assert len(vlm.batches) == calls
    vlm.responses = [answer_json("second")]
    assert run(capsys, "describe", built, "--run", "p1", "--device", "cpu", "--force")[0] == 0
    assert faithset.load_answers(built, "p1")["answers"][ID_60]["title"] == "second"
    code, _, err = run(capsys, "describe", built, "--run", "stored", "--device", "cpu", "--force")
    assert code == 2
    assert "reserved" in err


def test_describe_crop_and_zoom_change_what_the_model_sees_not_the_set(
    job: Job,
    set_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sheet = judge_sheet(tmp_path / "judge.json", job, {60_000: (True, "")})
    run(capsys, "add", set_dir, "--job", job.id, "--split", "dev", "--sheet", sheet)
    image = set_dir / "images" / ID_60 / "k.jpg"
    Image.new("RGB", (64, 64), (10, 200, 10)).save(image, "JPEG")
    vlm = fake_model(monkeypatch, FakeVlm([answer_json()]))
    code, _, _ = run(
        capsys, "describe", set_dir, "--run", "c1", "--device", "cpu",
        "--crop", "10,10,20,20", "--zoom", 2,
    )  # fmt: skip
    assert code == 0
    seen = vlm.images[0][0]
    assert seen != image
    with Image.open(seen) as shown:
        assert shown.size == (40, 40)
    with Image.open(image) as original:
        assert original.size == (64, 64)
    doc = faithset.load_answers(set_dir, "c1")
    assert (doc["crop"], doc["zoom"]) == ([10, 10, 20, 20], 2.0)
    # the sheet of that run shows the crop the model saw
    run(capsys, "sheet", set_dir, "--run", "c1")
    sheet_doc = faithset.load_sheet(set_dir, "c1")
    assert sheet_doc is not None
    assert Path(sheet_doc["items"][0]["image"]).name == "k.png"


def test_describe_crop_outside_the_keyframe_is_exit_code_2_before_the_model_loads(
    built: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    loaded: list[str] = []

    def get_vlm(device: str) -> None:
        loaded.append(device)

    monkeypatch.setattr(backends, "get_vlm", get_vlm)
    code, _, err = run(
        capsys, "describe", built, "--run", "c1", "--device", "cpu", "--crop", "0,0,640,640"
    )
    assert code == 2
    assert "outside" in err
    assert loaded == []


@pytest.fixture
def on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "pick_device", lambda requested="": "cuda")
    monkeypatch.setattr(models, "quant_installed", lambda: True)


@pytest.mark.usefixtures("on_cuda")
def test_describe_8b_4bit_without_the_folder_fails_with_the_fetch_command_before_the_model(
    built: Path,
    models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_model(monkeypatch, FakeVlm(error=AssertionError("no model may load")))
    args = ("describe", built, "--run", "e1", "--device", "cuda", "--model", "8b-4bit")
    code, _, err = run(capsys, *args)
    assert code == 2
    assert "Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b" in err
    assert str(models_dir / "Qwen3-VL-8B-Instruct") in err
    assert not faithset.answers_file(built, "e1").exists()


@pytest.mark.usefixtures("on_cuda")
def test_describe_8b_4bit_loads_the_folder_in_4bit_and_records_the_quant(
    built: Path,
    models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from analyze_video_axi.backends.torch import vlm as torch_vlm

    folder = models_dir / "Qwen3-VL-8B-Instruct"
    folder.mkdir()
    for name in ("config.json", "model-00001-of-00004.safetensors"):
        (folder / name).write_bytes(b"{}")
    fake = FakeVlm([answer_json("from 8b")])
    calls: list[tuple[Path, str, bool, str | None]] = []

    def torch_vlm_class(
        model_dir: Path, device: str, *, four_bit: bool = False, revision: str | None = None
    ) -> FakeVlm:
        calls.append((model_dir, device, four_bit, revision))
        return fake

    monkeypatch.setattr(torch_vlm, "TorchVlm", torch_vlm_class)
    args = ("describe", built, "--run", "e1", "--device", "cuda", "--model", "8b-4bit")
    assert run(capsys, *args)[0] == 0
    sha = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    assert calls == [(folder, "cuda", True, sha)]
    doc = faithset.load_answers(built, "e1")
    assert doc["model"] == {"repo": "Qwen/Qwen3-VL-8B-Instruct", "sha": sha, "quant": "nf4"}
    assert doc["answers"][ID_60]["title"] == "from 8b"


def test_describe_unknown_model_is_exit_code_2(
    built: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, "describe", built, "--run", "e1", "--model", "70b")
    assert code == 2
    assert "--model" in err


# --- sheet ---------------------------------------------------------------------------------------


def stored_copy(set_dir: Path, name: str, **titles: str) -> None:
    """Run `name`: the stored answers, with the given titles replaced (id -> title)."""
    doc = faithset.load_answers(set_dir, "stored")
    doc["run"] = name
    for key, title in titles.items():
        doc["answers"][key]["title"] = title
    faithset.save_answers(set_dir, name, doc)


def test_sheet_carries_labels_and_marks_changed_titles(
    built: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stored_copy(built, "p1", **{ID_120: "A new title"})
    code, out, _ = run(capsys, "sheet", built, "--run", "p1")
    assert code == 0
    assert json.loads(out) == {"run": "p1", "against": "stored", "items": 3, "carried": 1}
    sheet = faithset.load_sheet(built, "p1")
    assert sheet is not None
    rows = {r["id"]: r for r in sheet["items"]}
    assert rows[ID_60]["carried"] is True
    assert (rows[ID_60]["label"], rows[ID_60]["note"]) == (False, "wrong name")
    assert rows[ID_120]["label"] is None
    assert rows[ID_120]["previous"]["changed"] == ["title"]
    assert rows[ID_120]["previous"]["label"] is True
    assert rows[ID_150]["label"] is None and rows[ID_150]["carried"] is False


def test_sheet_leaves_golden_items_out(
    built: Path, job: Job, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = tmp_path / "golden.json"
    write_json(
        golden,
        {
            "video": "w.mp4",
            "items": [{"type": "kind", "id": "k", "time": "0:04:10", "kind": "diagram"}],
        },
    )
    assert (
        run(capsys, "add", built, "--job", job.id, "--split", "golden", "--golden", golden)[0] == 0
    )
    stored_copy(built, "p1")
    run(capsys, "sheet", built, "--run", "p1")
    sheet = faithset.load_sheet(built, "p1")
    assert sheet is not None
    assert len(sheet["items"]) == 3
    assert {r["split"] for r in sheet["items"]} == {"dev"}


def test_sheet_with_labels_needs_force(built: Path, capsys: pytest.CaptureFixture[str]) -> None:
    stored_copy(built, "p1")
    assert run(capsys, "sheet", built, "--run", "p1")[0] == 0  # carries 2 labels
    code, _, err = run(capsys, "sheet", built, "--run", "p1")
    assert code == 2
    assert "--force" in err
    assert run(capsys, "sheet", built, "--run", "p1", "--force")[0] == 0
    code, _, _ = run(capsys, "sheet", built, "--run", "stored")  # no run against itself
    assert code == 2


# --- score ---------------------------------------------------------------------------------------


def test_score_of_the_stored_run_and_of_a_changed_run(
    built: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, "score", built, "--run", "stored")
    assert code == 0
    stored = json.loads(out)
    assert stored["splits"]["dev"] | {"errors": None} == {
        "frames": 3,
        "judged": 2,
        "faithful": 1,
        "rate": 0.5,
        "pending": 1,
        "errors": None,
    }
    assert stored["splits"]["test"]["frames"] == 0
    assert stored["failed"] == 0
    assert stored["against"] is None
    assert stored["mean_chars"] > 0

    stored_copy(built, "p1", **{ID_120: "A new title"})
    run(capsys, "sheet", built, "--run", "p1")
    sheet = read_json(faithset.sheet_file(built, "p1"))
    for row in sheet["items"]:
        if row["id"] == ID_60:
            row["label"], row["error"] = True, None  # fixed
        if row["id"] == ID_120:
            row["label"], row["error"] = False, "overclaim"
    write_json(faithset.sheet_file(built, "p1"), sheet)
    code, out, _ = run(capsys, "score", built, "--run", "p1", "--against", "stored")
    assert code == 0
    result = json.loads(out)
    assert result["splits"]["dev"]["faithful"] == 1
    assert result["splits"]["dev"]["errors"]["overclaim"] == 1
    assert result["against"]["run"] == "stored"
    assert result["against"]["fixed"] == [ID_60]
    assert result["against"]["broken"] == [ID_120]


def test_score_with_a_label_that_is_not_a_boolean_is_exit_code_2(
    built: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sheet = read_json(faithset.sheet_file(built, "stored"))
    sheet["items"][0]["label"] = "yes"
    write_json(faithset.sheet_file(built, "stored"), sheet)
    code, out, err = run(capsys, "score", built, "--run", "stored")
    assert code == 2
    assert out == ""
    assert "true, false or null" in err


def test_score_of_a_run_that_does_not_exist_is_exit_code_2(
    built: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, "score", built, "--run", "nope")
    assert code == 2
    assert "describe" in err


def test_command_line_mistakes_are_exit_code_2(
    built: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(capsys, "frobnicate")[0] == 2
    assert run(capsys, "add", built, "--job", "3fa9", "--split", "dev")[0] == 2
    assert run(capsys, "describe", built, "--run", "bad/name")[0] == 2


def test_main_accepts_an_argument_list_of_strings(built: Path) -> None:
    args: Sequence[str] = ["score", str(built), "--run", "stored"]
    assert faith.main(args) == 0
