"""Tests for `bench/faithset.py`: the three file formats, the sheet carry-over and the score."""

import json
from pathlib import Path
from typing import Any

import pytest

from analyze_video_axi.bench import faithset
from analyze_video_axi.bench.faithset import Reference
from analyze_video_axi.contracts import CliError, write_json


def _item(key: str, split: str, **fields: Any) -> dict[str, Any]:
    return {
        "id": key,
        "split": split,
        "job": "5678b7286d77cda8",
        "ms": 1000,
        "time": "0:00:01",
        "images": [f"images/{key}/k.jpg"],
        "kind": None,
        "strings": [],
        "avoid": [],
    } | fields


def _answer(raw_len: int, seconds: float, **fields: Any) -> dict[str, Any]:
    return {
        "status": "ok",
        "kind": "slide",
        "title": "T",
        "description": "D",
        "text": "",
        "motion": "",
        "raw": "x" * raw_len,
        "seconds": seconds,
    } | fields


def _answers(run: str, answers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    doc = faithset.new_answers("2026-12-09T00:00:00+00:00", run, prompt_sha=None, model=None)
    doc["answers"] = answers
    return doc


def _row(key: str, label: bool | None, error: str | None = None, note: str = "") -> dict[str, Any]:
    return {"id": key, "label": label, "error": error, "note": note}


def _sheet(run: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"schema": faithset.SHEET_SCHEMA, "run": run, "items": rows}


def _set(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"schema": faithset.SET_SCHEMA, "items": items}


# --- files ---------------------------------------------------------------------------------------


def test_set_round_trip(tmp_path: Path) -> None:
    doc = _set([_item("a", "dev", strings=["x"]), _item("b", "golden", kind="code")])
    faithset.save_set(tmp_path, doc)
    assert faithset.load_set(tmp_path) == doc


def test_answers_and_sheet_round_trip(tmp_path: Path) -> None:
    answers = _answers("p1", {"a": _answer(3, 1.5)})
    faithset.save_answers(tmp_path, "p1", answers)
    assert faithset.load_answers(tmp_path, "p1") == answers
    assert faithset.load_sheet(tmp_path, "p1") is None
    sheet = _sheet("p1", [_row("a", False, "misread", "n")])
    sheet["schema"] = faithset.SHEET_SCHEMA
    faithset.save_sheet(tmp_path, "p1", sheet)
    assert faithset.load_sheet(tmp_path, "p1") == sheet


def test_set_with_wrong_schema_is_an_error(tmp_path: Path) -> None:
    write_json(tmp_path / "set.json", {"schema": "other/v1", "items": []})
    with pytest.raises(CliError, match="schema"):
        faithset.load_set(tmp_path)


def test_missing_set_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CliError, match="does not exist"):
        faithset.load_set(tmp_path)


def test_duplicate_id_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CliError, match="duplicate item id"):
        faithset.save_set(tmp_path, _set([_item("a", "dev"), _item("a", "test")]))


def test_unknown_split_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CliError, match="split"):
        faithset.save_set(tmp_path, _set([_item("a", "train")]))


def test_kind_outside_the_kinds_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CliError, match="kind"):
        faithset.save_set(tmp_path, _set([_item("a", "golden", kind="poster")]))


@pytest.mark.parametrize("label", ["yes", 1, "true"])
def test_label_that_is_not_a_boolean_is_an_error(tmp_path: Path, label: Any) -> None:
    with pytest.raises(CliError, match="true, false or null"):
        faithset.save_sheet(tmp_path, "p1", _sheet("p1", [_row("a", label)]))


def test_unknown_error_class_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CliError, match="error"):
        faithset.save_sheet(tmp_path, "p1", _sheet("p1", [_row("a", False, "sloppy")]))


# --- sheet ---------------------------------------------------------------------------------------


def _two_item_set() -> dict[str, Any]:
    return _set([_item("a", "dev"), _item("b", "dev"), _item("g", "golden")])


def test_sheet_carries_labels_of_unchanged_answers_and_lists_changed_fields(
    tmp_path: Path,
) -> None:
    before = _answers("stored", {"a": _answer(5, 1.0), "b": _answer(5, 1.0), "g": _answer(5, 1.0)})
    after = _answers(
        "p1",
        {
            "a": _answer(5, 1.0, text="other text"),  # text is not judged: still carried
            "b": _answer(5, 1.0, title="new title"),
            "g": _answer(5, 1.0),
        },
    )
    reference = Reference(
        "stored",
        before,
        _sheet("stored", [_row("a", False, "misread", "bad hash"), _row("b", True)]),
    )
    sheet = faithset.build_sheet(tmp_path, _two_item_set(), "p1", after, reference=reference)
    rows = {r["id"]: r for r in sheet["items"]}
    assert set(rows) == {"a", "b"}  # golden items are not judged
    assert rows["a"]["carried"] is True
    assert (rows["a"]["label"], rows["a"]["error"], rows["a"]["note"]) == (
        False,
        "misread",
        "bad hash",
    )
    assert rows["a"]["previous"]["changed"] == []
    assert rows["b"]["carried"] is False
    assert rows["b"]["label"] is None
    assert rows["b"]["previous"] == {"label": True, "error": None, "note": "", "changed": ["title"]}
    assert sheet["against"] == "stored"
    assert sheet["errors"] == list(faithset.ERROR_CLASSES)


def test_sheet_without_a_reference_label_has_no_previous(tmp_path: Path) -> None:
    answers = _answers("p1", {"a": _answer(1, 1.0), "b": _answer(1, 1.0), "g": _answer(1, 1.0)})
    reference = Reference("stored", answers, None)
    sheet = faithset.build_sheet(tmp_path, _two_item_set(), "p1", answers, reference=reference)
    assert all(r["previous"] is None and r["label"] is None for r in sheet["items"])


def test_sheet_with_a_missing_answer_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CliError, match="no answer"):
        faithset.build_sheet(tmp_path, _two_item_set(), "p1", _answers("p1", {"a": _answer(1, 1)}))


# --- score ---------------------------------------------------------------------------------------


def _four_item_score() -> dict[str, Any]:
    items = _set(
        [
            _item("a", "dev", strings=["Alpha"], avoid=["CI/CD"]),
            _item("b", "dev", kind="code"),
            _item("c", "test", kind="terminal", strings=["hash 4acd49c"]),
            _item("d", "test"),
        ]
    )
    p1 = _answers(
        "p1",
        {
            "a": _answer(10, 1.0, title="CI/CD pipeline", text="ALPHA  here", kind="slide"),
            "b": _answer(20, 2.0, kind="code"),
            "c": _answer(30, 3.0, kind="code", text="hash 4acd49d"),
            "d": _answer(40, 4.0, status="failed", kind="", title="", description=""),
        },
    )
    lengths = dict(zip("abcd", (5, 15, 25, 35), strict=True))
    stored = _answers("stored", {k: _answer(n, 1.0) for k, n in lengths.items()})
    sheet = _sheet(
        "p1",
        [
            _row("a", False, "overclaim"),
            _row("b", True),
            _row("c", None),
            _row("d", False, "misread"),
        ],
    )
    reference = Reference(
        "stored",
        stored,
        _sheet("stored", [_row("a", True), _row("b", False, "invented"), _row("c", True)]),
    )
    return faithset.score_run(items, "p1", p1, sheet, reference)


def test_score_of_a_four_item_set_has_exact_numbers() -> None:
    result = _four_item_score()
    zero = dict.fromkeys(faithset.ERROR_CLASSES, 0)
    assert result["run"] == "p1"
    assert result["splits"]["dev"] == {
        "frames": 2,
        "judged": 2,
        "faithful": 1,
        "rate": 0.5,
        "pending": 0,
        "errors": zero | {"overclaim": 1},
    }
    assert result["splits"]["test"] == {
        "frames": 2,
        "judged": 1,
        "faithful": 0,
        "rate": 0.0,
        "pending": 1,
        "errors": zero | {"misread": 1},
    }
    assert result["failed"] == 1
    assert result["kind_accuracy"] == {"hits": 1, "total": 2}
    assert result["string_recall"] == {"hits": 1, "total": 2, "misses": ["c: 'hash 4acd49c'"]}
    assert result["avoid_hits"] == ["a: 'CI/CD'"]
    assert result["mean_chars"] == 25.0
    assert result["mean_seconds"] == 2.5
    assert result["against"] == {
        "run": "stored",
        "mean_chars": 20.0,
        "fixed": ["b"],
        "broken": ["a"],
    }


def test_score_is_valid_json() -> None:
    assert json.loads(json.dumps(_four_item_score()))["splits"]["dev"]["rate"] == 0.5


def test_score_without_labels_leaves_every_frame_pending() -> None:
    items = _set([_item("a", "dev"), _item("b", "test")])
    answers = _answers("p1", {"a": _answer(1, 1.0), "b": _answer(1, 1.0)})
    result = faithset.score_run(items, "p1", answers, None)
    assert result["splits"]["dev"]["pending"] == 1
    assert result["splits"]["dev"]["rate"] is None
    assert result["against"] is None
