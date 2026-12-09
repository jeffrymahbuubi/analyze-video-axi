"""The frame set of the faithfulness evaluation: files, sheets and scores (no model, no torch).

Layout of a set folder (`<set_dir>`; paths inside the files are relative to it):

- `set.json`: the frozen items (`dev`, `test` and `golden` frames with their copied images).
- `runs/<run>/answers.json`: what the model answered for every item in one run.
- `runs/<run>/sheet.json`: the judged view of a run (`dev` and `test` items with labels).

The judging rule: a frame is false when one claim in its kind, title, description or motion is
contradicted by the image. The on-screen text is scored by code (`strings`); `avoid` strings mark a
known wrong claim. `faith.py` has the commands; this module holds what they share.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from analyze_video_axi.bench.evaluators import norm_text
from analyze_video_axi.bench.golden import read_object
from analyze_video_axi.contracts import KINDS, CliError, write_json

SET_SCHEMA = "analyze-video-axi/faith-set/v1"
RUN_SCHEMA = "analyze-video-axi/faith-run/v1"
SHEET_SCHEMA = "analyze-video-axi/faith-sheet/v1"
SPLITS = ("dev", "test", "golden")
JUDGED_SPLITS = ("dev", "test")  # the splits that get labels
ERROR_CLASSES = ("overclaim", "wrong_name", "misread", "wrong_kind", "invented", "motion")
JUDGED_FIELDS = ("kind", "title", "description", "motion")  # the fields a label speaks about
STORED = "stored"  # the run made of the answers stored in the jobs
JUDGE_QUESTION = (
    "true = no claim in the kind, title, description or motion is contradicted by the image; "
    "false = at least one claim is contradicted (the on-screen text is scored by text recall, "
    "not here). Leave null if not yet judged."
)
_ANSWER_TEXT = ("status", "kind", "title", "description", "text", "motion", "raw")


@dataclass(frozen=True)
class Reference:
    """The run a new run is compared with: its answers and its sheet (when it has one)."""

    name: str
    answers: dict[str, Any]
    sheet: dict[str, Any] | None


# --- paths ---------------------------------------------------------------------------------------


def set_file(set_dir: Path) -> Path:
    return set_dir / "set.json"


def run_dir(set_dir: Path, run: str) -> Path:
    return set_dir / "runs" / run


def answers_file(set_dir: Path, run: str) -> Path:
    return run_dir(set_dir, run) / "answers.json"


def sheet_file(set_dir: Path, run: str) -> Path:
    return run_dir(set_dir, run) / "sheet.json"


def item_id(job_id: str, ms: int) -> str:
    """`5678b728-01097345`: the first 8 characters of the job id and the frame time as 8 digits."""
    return f"{job_id[:8]}-{ms:08d}"


def seen_keyframe(set_dir: Path, run: str, item: Mapping[str, Any]) -> Path:
    """The keyframe the model saw in `run`: its enlarged copy if it has one, else the set image."""
    copy = run_dir(set_dir, run) / "images" / str(item["id"]) / "k.png"
    return copy if copy.exists() else set_dir / str(item["images"][0])


# --- validation ----------------------------------------------------------------------------------


def _fail(path: Path, message: str) -> CliError:
    return CliError(f"{path}: {message}", code=2)


def _objects(path: Path, doc: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = doc.get(key)
    if not isinstance(value, list) or not all(
        isinstance(v, dict) for v in cast("list[Any]", value)
    ):
        raise _fail(path, f"`{key}` must be a list of objects")
    return cast("list[dict[str, Any]]", value)


def _strings(path: Path, owner: str, item: Mapping[str, Any], key: str) -> None:
    value = item.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in cast("list[Any]", value)):
        raise _fail(path, f"item {owner}: `{key}` must be a list of strings")


def check_label(path: Path, owner: str, label: Any) -> None:
    """A label is true, false or null; anything else is a `CliError`."""
    if label is not None and not isinstance(label, bool):
        raise _fail(path, f"item {owner}: `label` must be true, false or null, got {label!r}")


def _read(path: Path, what: str, schema: str) -> dict[str, Any]:
    if not path.exists():
        raise CliError(f"{what} {path} does not exist", code=2)
    doc = read_object(path, what)
    if doc.get("schema") != schema:
        raise _fail(path, f"schema must be {schema!r}, got {doc.get('schema')!r}")
    return doc


def check_set(path: Path, doc: dict[str, Any]) -> None:
    seen: set[str] = set()
    for item in _objects(path, doc, "items"):
        owner = str(item.get("id"))
        if not isinstance(item.get("id"), str) or not item["id"]:
            raise _fail(path, "every item needs a non-empty `id`")
        if owner in seen:
            raise _fail(path, f"duplicate item id {owner!r}")
        seen.add(owner)
        if item.get("split") not in SPLITS:
            raise _fail(path, f"item {owner}: `split` must be one of {', '.join(SPLITS)}")
        if not isinstance(item.get("job"), str) or not isinstance(item.get("ms"), int):
            raise _fail(path, f"item {owner}: `job` must be a string and `ms` a whole number")
        _strings(path, owner, item, "images")
        if not item["images"]:
            raise _fail(path, f"item {owner}: `images` needs at least the keyframe")
        _strings(path, owner, item, "strings")
        _strings(path, owner, item, "avoid")
        if item.get("kind") is not None and item["kind"] not in KINDS:
            raise _fail(path, f"item {owner}: `kind` must be null or one of {', '.join(KINDS)}")


def check_answers(path: Path, doc: dict[str, Any]) -> None:
    answers = doc.get("answers")
    if not isinstance(answers, dict):
        raise _fail(path, "`answers` must be an object")
    for owner, answer in cast("dict[str, Any]", answers).items():
        if not isinstance(answer, dict):
            raise _fail(path, f"answer {owner} must be an object")
        fields = cast("dict[str, Any]", answer)
        if not all(isinstance(fields.get(k), str) for k in _ANSWER_TEXT):
            raise _fail(path, f"answer {owner}: {', '.join(_ANSWER_TEXT)} must be strings")
        if not isinstance(fields.get("seconds"), int | float):
            raise _fail(path, f"answer {owner}: `seconds` must be a number")


def check_sheet(path: Path, doc: dict[str, Any]) -> None:
    for item in _objects(path, doc, "items"):
        owner = str(item.get("id"))
        check_label(path, owner, item.get("label"))
        if item.get("error") is not None and item["error"] not in ERROR_CLASSES:
            raise _fail(path, f"item {owner}: `error` must be null or one of {ERROR_CLASSES}")


# --- files ---------------------------------------------------------------------------------------


def new_set() -> dict[str, Any]:
    return {"schema": SET_SCHEMA, "items": []}


def load_set(set_dir: Path) -> dict[str, Any]:
    path = set_file(set_dir)
    doc = _read(path, "frame set", SET_SCHEMA)
    check_set(path, doc)
    return doc


def save_set(set_dir: Path, doc: dict[str, Any]) -> None:
    check_set(set_file(set_dir), doc)
    write_json(set_file(set_dir), doc)


def load_answers(set_dir: Path, run: str) -> dict[str, Any]:
    path = answers_file(set_dir, run)
    if not path.exists():
        raise CliError(
            f"run {run!r} has no answers in {set_dir}",
            help=[f"Run `describe {set_dir} --run {run}` first"],
            code=2,
        )
    doc = _read(path, "run answers", RUN_SCHEMA)
    check_answers(path, doc)
    return doc


def save_answers(set_dir: Path, run: str, doc: dict[str, Any]) -> None:
    path = answers_file(set_dir, run)
    check_answers(path, doc)
    write_json(path, doc)


def load_sheet(set_dir: Path, run: str) -> dict[str, Any] | None:
    """The sheet of a run, or None when it has none."""
    path = sheet_file(set_dir, run)
    if not path.exists():
        return None
    doc = _read(path, "judge sheet", SHEET_SCHEMA)
    check_sheet(path, doc)
    return doc


def save_sheet(set_dir: Path, run: str, doc: dict[str, Any]) -> None:
    path = sheet_file(set_dir, run)
    check_sheet(path, doc)
    write_json(path, doc)


def has_labels(sheet: Mapping[str, Any] | None) -> bool:
    if sheet is None:
        return False
    items = cast("list[dict[str, Any]]", sheet["items"])
    return any(item.get("label") is not None for item in items)


def new_answers(
    created_at: str,
    run: str,
    *,
    prompt_sha: str | None,
    model: Mapping[str, Any] | None,
    crop: Sequence[int] | None = None,
    zoom: float = 1.0,
    batch: int | None = None,
    vram_peak_mb: int | None = None,
) -> dict[str, Any]:
    """An answers document without answers (the format of design.md `runs/<run>/answers.json`)."""
    return {
        "schema": RUN_SCHEMA,
        "run": run,
        "created_at": created_at,
        "prompt_sha": prompt_sha,
        "model": dict(model) if model is not None else None,
        "crop": list(crop) if crop is not None else None,
        "zoom": zoom,
        "batch": batch,
        "vram_peak_mb": vram_peak_mb,
        "answers": {},
    }


# --- sheet ---------------------------------------------------------------------------------------


def _answers_for(items: Sequence[Mapping[str, Any]], doc: Mapping[str, Any]) -> dict[str, Any]:
    answers = cast("dict[str, Any]", doc["answers"])
    missing = [str(i["id"]) for i in items if i["id"] not in answers]
    if missing:
        raise CliError(
            f"run {doc.get('run')!r} has no answer for {len(missing)} items (first: {missing[0]})",
            help=["Describe the run again with --force after adding items to the set"],
            code=2,
        )
    return answers


def judged_items(set_doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [i for i in set_doc["items"] if i["split"] in JUDGED_SPLITS]


def build_sheet(
    set_dir: Path,
    set_doc: Mapping[str, Any],
    run: str,
    answers_doc: Mapping[str, Any],
    *,
    reference: Reference | None = None,
    known: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The sheet of `run` for the `dev` and `test` items.

    `known` holds labels to keep as they are (id -> label, error, note). With a `reference`, an
    answer whose four judged fields equal the reference answer takes its label (`carried`);
    otherwise the label is null and `previous.changed` lists the fields that differ.
    """
    items = judged_items(set_doc)
    answers = _answers_for(items, answers_doc)
    before: dict[str, Any] = {}
    before_labels: dict[str, dict[str, Any]] = {}
    if reference is not None:
        before = reference.answers["answers"]
        if reference.sheet is not None:
            before_labels = {
                str(i["id"]): i for i in cast("list[dict[str, Any]]", reference.sheet["items"])
            }
    rows: list[dict[str, Any]] = []
    for item in items:
        key = str(item["id"])
        answer = answers[key]
        label: bool | None = None
        error: str | None = None
        note = ""
        carried = False
        previous: dict[str, Any] | None = None
        if known is not None and key in known:
            label, error, note = known[key]["label"], known[key]["error"], known[key]["note"]
        elif key in before_labels:
            old = before_labels[key]
            old_answer = before.get(key)
            changed = [f for f in JUDGED_FIELDS if old_answer is None or old_answer[f] != answer[f]]
            previous = {
                "label": old["label"],
                "error": old["error"],
                "note": old["note"],
                "changed": changed,
            }
            if old["label"] is not None and not changed:
                label, error, note, carried = old["label"], old["error"], old["note"], True
        rows.append(
            {
                "id": key,
                "split": item["split"],
                "time": item["time"],
                "image": str(seen_keyframe(set_dir, run, item).resolve()),
                "strips": len(item["images"]) - 1,
                **{f: answer[f] for f in JUDGED_FIELDS},
                "text": answer["text"],
                "label": label,
                "error": error,
                "note": note,
                "carried": carried,
                "previous": previous,
            }
        )
    return {
        "schema": SHEET_SCHEMA,
        "run": run,
        "against": reference.name if reference is not None else None,
        "question": JUDGE_QUESTION,
        "errors": list(ERROR_CLASSES),
        "items": rows,
    }


# --- score ---------------------------------------------------------------------------------------


def _mean(values: Sequence[float], digits: int) -> float:
    return round(sum(values) / len(values), digits) if values else 0.0


def _labels(sheet: Mapping[str, Any] | None) -> dict[str, bool]:
    if sheet is None:
        return {}
    rows = cast("list[dict[str, Any]]", sheet["items"])
    return {str(r["id"]): r["label"] for r in rows if isinstance(r.get("label"), bool)}


def _split_score(
    frames: Sequence[Mapping[str, Any]], sheet: Mapping[str, Any] | None
) -> dict[str, Any]:
    ids = {str(i["id"]) for i in frames}
    rows = (
        [r for r in cast("list[dict[str, Any]]", sheet["items"]) if r["id"] in ids] if sheet else []
    )
    judged = [r for r in rows if isinstance(r.get("label"), bool)]
    faithful = sum(1 for r in judged if r["label"])
    errors = dict.fromkeys(ERROR_CLASSES, 0)
    for row in judged:
        if row["label"] is False and row.get("error") in errors:
            errors[row["error"]] += 1
    return {
        "frames": len(frames),
        "judged": len(judged),
        "faithful": faithful,
        "rate": round(faithful / len(judged), 4) if judged else None,
        "pending": len(frames) - len(judged),
        "errors": errors,
    }


def score_run(
    set_doc: Mapping[str, Any],
    run: str,
    answers_doc: Mapping[str, Any],
    sheet: Mapping[str, Any] | None,
    reference: Reference | None = None,
) -> dict[str, Any]:
    """The score of a run: code-only checks plus the counts of the labels in its sheet."""
    items = cast("list[dict[str, Any]]", set_doc["items"])
    answers = _answers_for(items, answers_doc)
    splits = {
        split: _split_score([i for i in items if i["split"] == split], sheet)
        for split in JUDGED_SPLITS
    }
    kind_total = kind_hits = string_total = string_hits = 0
    misses: list[str] = []
    avoid_hits: list[str] = []
    for item in items:
        answer = answers[str(item["id"])]
        if item["kind"] is not None:
            kind_total += 1
            kind_hits += answer["kind"] == item["kind"]
        text = norm_text(answer["text"])
        for string in item["strings"]:
            string_total += 1
            if norm_text(string) in text:
                string_hits += 1
            else:
                misses.append(f"{item['id']}: {string!r}")
        claims = " ".join(answer[f] for f in ("title", "description", "motion")).lower()
        avoid_hits += [f"{item['id']}: {s!r}" for s in item["avoid"] if s.lower() in claims]
    against: dict[str, Any] | None = None
    if reference is not None:
        mine, theirs = _labels(sheet), _labels(reference.sheet)
        ids = [str(i["id"]) for i in items]
        ref_answers = cast("dict[str, Any]", reference.answers["answers"])
        against = {
            "run": reference.name,
            "mean_chars": _mean([len(ref_answers[i]["raw"]) for i in ids if i in ref_answers], 1),
            "fixed": [i for i in ids if i in mine and i in theirs and mine[i] and not theirs[i]],
            "broken": [i for i in ids if i in mine and i in theirs and theirs[i] and not mine[i]],
        }
    return {
        "run": run,
        "splits": splits,
        "failed": sum(1 for a in answers.values() if a["status"] == "failed"),
        "kind_accuracy": {"hits": kind_hits, "total": kind_total},
        "string_recall": {"hits": string_hits, "total": string_total, "misses": misses},
        "avoid_hits": avoid_hits,
        "mean_chars": _mean([len(a["raw"]) for a in answers.values()], 1),
        "mean_seconds": _mean([a["seconds"] for a in answers.values()], 3),
        "against": against,
    }
