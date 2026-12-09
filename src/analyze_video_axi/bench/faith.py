"""`python -m analyze_video_axi.bench.faith`: do frame descriptions stay true to the image?

A fixed set of frames (copied out of indexed jobs) is described again with another prompt, crop or
model, and the runs are compared with the stored answers. No video is indexed. Commands, each with
the set folder first:

- `add resources/evals/faith-v1 --job 5678b728 --split dev --sheet judge-sheet.json`
  (or `--sample 20 --seed 11`, or `--golden golden.json`): copy frames and stored answers.
- `describe resources/evals/faith-v1 --run p1 [--device cuda] [--batch 8] [--crop 279,80,994,560
  --zoom 1.28] [--model 4b|8b-4bit] [--force]`: describe every item with the model; writes
  `runs/p1/answers.json` (`model.quant` is `nf4` for `8b-4bit`, which sends the p3 prompt and
  stores its `prompt_sha`).
- `sheet resources/evals/faith-v1 --run p1 [--against stored] [--force]`: write `runs/p1/sheet.json`
  to label; labels of unchanged answers are carried over from the reference run.
- `score resources/evals/faith-v1 --run p1 [--against stored]`: print one JSON object with the
  counts of the labels and the code-only checks (failed frames, kinds, strings, `avoid` hits).

Exit code 0, or 2 with `error: ...` on stderr. A frame is false when one claim in its kind, title,
description or motion is contradicted by the image; the text is scored by `strings` (see
`faithset.py`).
"""

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn, cast

from analyze_video_axi import models
from analyze_video_axi.backends.torch import runtime
from analyze_video_axi.bench import faithrun, faithset
from analyze_video_axi.bench.evaluators import frame_at
from analyze_video_axi.bench.faithset import SPLITS, STORED
from analyze_video_axi.bench.golden import TextItem, load_golden, read_object
from analyze_video_axi.contracts import CliError, Frame, Job, fmt_time
from analyze_video_axi.stages import describe
from analyze_video_axi.store import open_job

_RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_ANSWER_FIELDS = ("status", "kind", "title", "description", "text", "motion", "raw", "seconds")


@dataclass
class _Pick:
    """A frame to add, with what the source file says about it."""

    frame: Frame
    label: dict[str, Any] | None = None
    kind: str | None = None
    strings: list[str] = field(default_factory=list[str])


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise CliError(message, code=2)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def prompt_sha(variant: str = describe.PROMPT_DEFAULT) -> str:
    """First 12 hex characters of the sha256 of the two stage prompts of `variant`."""
    prompts = describe.prompt_for(1, variant) + describe.prompt_for(2, variant)
    return hashlib.sha256(prompts.encode("utf-8")).hexdigest()[:12]


def _check_run(name: str) -> str:
    if not _RUN_NAME.fullmatch(name):
        raise CliError(f"run name {name!r} must be letters, digits, '.', '_' or '-'", code=2)
    return name


def _answer_of(frame: Frame) -> dict[str, Any]:
    data = cast("dict[str, Any]", frame)
    return {key: data[key] for key in _ANSWER_FIELDS}


# --- add -----------------------------------------------------------------------------------------


def _unique_frames(job: Job) -> dict[int, Frame]:
    return {f["ms"]: f for f in job.load_frames()["frames"] if f["duplicate_of"] is None}


def _from_sheet(job: Job, path: Path, unique: dict[int, Frame]) -> list[_Pick]:
    doc = read_object(path, "judge sheet")
    if doc.get("job", job.id) != job.id:
        raise CliError(f"judge sheet {path} is for job {doc.get('job')}, not {job.id}", code=2)
    picks: list[_Pick] = []
    for raw in cast("list[Any]", doc.get("items", [])):
        row = cast("dict[str, Any]", raw)
        ms = row.get("ms")
        frame = unique.get(ms) if isinstance(ms, int) else None
        if frame is None:
            raise CliError(f"judge sheet {path}: no unique frame at ms {ms!r} in job {job.id}")
        faithset.check_label(path, str(ms), row.get("label"))
        error, note = row.get("error"), row.get("note", "")
        if error is not None and error not in faithset.ERROR_CLASSES:
            raise CliError(f"judge sheet {path}: unknown error class {error!r}", code=2)
        picks.append(_Pick(frame, {"label": row.get("label"), "error": error, "note": str(note)}))
    return picks


def _from_sample(
    job: Job, count: int, seed: int, unique: dict[int, Frame], known: set[str]
) -> list[_Pick]:
    if count < 1:
        raise CliError("--sample must be at least 1", code=2)
    pool = [
        f
        for ms, f in sorted(unique.items())
        if f["status"] == "ok" and faithset.item_id(job.id, ms) not in known
    ]
    rng = random.Random(seed)  # noqa: S311  (a reproducible sample, not security)
    return [
        _Pick(f) for f in sorted(rng.sample(pool, min(count, len(pool))), key=lambda f: f["ms"])
    ]


def _from_golden(job: Job, path: Path) -> list[_Pick]:
    golden = load_golden(path)
    frames = job.load_frames()
    picks: dict[int, _Pick] = {}
    for item in (*golden.text, *golden.kind):
        frame = frame_at(frames, item.time_ms)
        if frame is None:
            raise CliError(f"golden item {item.id}: job {job.id} has no frame at that time")
        pick = picks.setdefault(frame["ms"], _Pick(frame))
        if isinstance(item, TextItem):
            pick.strings += [s for s in item.strings if s not in pick.strings]
        else:
            pick.kind = item.kind
    return [picks[ms] for ms in sorted(picks)]


def _copy_images(job: Job, set_dir: Path, pick: _Pick, strip_times: list[int] | None) -> list[str]:
    """Copy the keyframe and the strip frames the stage sends; returns the relative paths."""
    frame = pick.frame
    sources = [job.dir / frame["file"]]
    # `interval_strips` is [] only when the interval is not active: probe it without strip files.
    if describe.interval_strips(frame, [frame["ms"]]):
        sources += [job.strip_path(t) for t in describe.interval_strips(frame, strip_times or [])]
    names = ["k.jpg"] + [f"s{n}.jpg" for n in range(1, len(sources))]
    folder = f"images/{faithset.item_id(job.id, frame['ms'])}"
    for source, name in zip(sources, names, strict=True):
        if not source.exists():
            raise CliError(f"image file missing: {source}")
        (set_dir / folder).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, set_dir / folder / name)
    return [f"{folder}/{name}" for name in names]


def _stored_answers(set_dir: Path, job: Job) -> dict[str, Any]:
    if faithset.answers_file(set_dir, STORED).exists():
        return faithset.load_answers(set_dir, STORED)
    manifest = job.manifest()
    vlm = manifest["models"]["vlm"]
    return faithset.new_answers(
        _now(),
        STORED,
        prompt_sha=None,
        model={"repo": vlm["repo"], "sha": vlm["sha"], "quant": None},
        vram_peak_mb=manifest["stages"]["describe"]["vram_mb"],
    )


def cmd_add(args: argparse.Namespace) -> dict[str, Any]:
    set_dir = Path(args.set_dir)
    if args.split not in SPLITS:
        raise CliError(f"unknown split {args.split!r}: use {', '.join(SPLITS)}", code=2)
    job = open_job(args.job)
    unique = _unique_frames(job)
    set_doc = faithset.load_set(set_dir) if faithset.set_file(set_dir).exists() else None
    set_doc = set_doc or faithset.new_set()
    items = cast("list[dict[str, Any]]", set_doc["items"])
    known = {str(i["id"]) for i in items}
    if args.sheet:
        picks = _from_sheet(job, Path(args.sheet), unique)
    elif args.sample is not None:
        picks = _from_sample(job, args.sample, args.seed, unique, known)
    else:
        picks = _from_golden(job, Path(args.golden))

    strip_times = describe.strip_times_of(job) if _needs_strips(picks) else None
    answers = _stored_answers(set_dir, job)
    stored = cast("dict[str, Any]", answers["answers"])
    labels: dict[str, dict[str, Any]] = {}
    added = 0
    for pick in picks:
        key = faithset.item_id(job.id, pick.frame["ms"])
        if key in known:
            continue
        known.add(key)
        added += 1
        ms = pick.frame["ms"]
        items.append(
            {
                "id": key,
                "split": args.split,
                "job": job.id,
                "ms": ms,
                "time": fmt_time(ms),
                "images": _copy_images(job, set_dir, pick, strip_times),
                "kind": pick.kind,
                "strings": pick.strings,
                "avoid": [],
            }
        )
        stored[key] = _answer_of(pick.frame)
        if pick.label is not None:
            labels[key] = pick.label
    faithset.save_set(set_dir, set_doc)
    faithset.save_answers(set_dir, STORED, answers)
    _write_stored_sheet(set_dir, set_doc, answers, labels)
    return {"set": str(set_dir), "added": added, "skipped": len(picks) - added, "items": len(items)}


def _needs_strips(picks: Sequence[_Pick]) -> bool:
    return any(describe.interval_strips(p.frame, [p.frame["ms"]]) for p in picks)


def _write_stored_sheet(
    set_dir: Path, set_doc: dict[str, Any], answers: dict[str, Any], imported: dict[str, Any]
) -> None:
    """Rewrite the sheet of the stored run: old labels are kept, imported labels are added."""
    if not faithset.judged_items(set_doc):
        return
    old = faithset.load_sheet(set_dir, STORED)
    known: dict[str, dict[str, Any]] = {}
    for row in cast("list[dict[str, Any]]", old["items"]) if old else []:
        known[row["id"]] = {k: row[k] for k in ("label", "error", "note")}
    known.update(imported)
    sheet = faithset.build_sheet(set_dir, set_doc, STORED, answers, known=known)
    faithset.save_sheet(set_dir, STORED, sheet)


# --- describe ------------------------------------------------------------------------------------


def _batch(requested: int | None, device: str) -> int:
    if requested is None:
        return 1 if runtime.pick_device(device) == "cpu" else describe.BATCH_SIZE
    if not 1 <= requested <= describe.BATCH_MAX:
        raise CliError(f"--batch must be from 1 to {describe.BATCH_MAX}", code=2)
    return requested


def cmd_describe(args: argparse.Namespace) -> dict[str, Any]:
    set_dir = Path(args.set_dir)
    run = _check_run(args.run)
    if run == STORED:
        raise CliError(f"the run name {STORED!r} is reserved for the stored answers", code=2)
    set_doc = faithset.load_set(set_dir)
    if faithset.answers_file(set_dir, run).exists() and not args.force:
        raise CliError(
            f"run {run!r} already exists in {set_dir}",
            help=["Choose another --run name, or use --force to replace it"],
            code=2,
        )
    crop = faithrun.parse_crop(args.crop)
    if args.zoom <= 0:
        raise CliError("--zoom must be greater than 0", code=2)
    batch = _batch(args.batch, args.device)
    faithrun.check_model(args.model, args.device)
    variant = models.vlm_choice(args.model).prompt
    items = cast("list[dict[str, Any]]", set_doc["items"])
    shutil.rmtree(faithset.run_dir(set_dir, run) / "images", ignore_errors=True)
    entries: list[tuple[Frame, list[Path]]] = [
        (faithrun.fresh_frame(item), faithrun.prepare_images(set_dir, run, item, crop, args.zoom))
        for item in items
    ]
    vlm = faithrun.open_vlm(args.model, args.device)
    try:
        for first in range(0, len(entries), batch):
            describe.describe_items(vlm, entries[first : first + batch], prompt=variant)
    finally:
        vlm.close()
    doc = faithset.new_answers(
        _now(),
        run,
        prompt_sha=prompt_sha(variant),
        model=faithrun.model_record(args.model),
        crop=crop,
        zoom=args.zoom,
        batch=batch,
        vram_peak_mb=runtime.vram_peak_mb(),
    )
    doc["answers"] = {str(i["id"]): _answer_of(f) for i, (f, _) in zip(items, entries, strict=True)}
    faithset.save_answers(set_dir, run, doc)
    failed = sum(1 for a in doc["answers"].values() if a["status"] == "failed")
    return {"run": run, "items": len(items), "failed": failed, "batch": batch}


# --- sheet and score -----------------------------------------------------------------------------


def _reference(set_dir: Path, name: str | None) -> faithset.Reference | None:
    if name is None:
        return None
    return faithset.Reference(
        name, faithset.load_answers(set_dir, name), faithset.load_sheet(set_dir, name)
    )


def cmd_sheet(args: argparse.Namespace) -> dict[str, Any]:
    set_dir = Path(args.set_dir)
    run = _check_run(args.run)
    against = args.against or STORED
    if run == against:
        raise CliError(
            f"run {run!r} cannot be compared with itself "
            f"(the sheet of {STORED!r} is written by `add`)",
            code=2,
        )
    if faithset.has_labels(faithset.load_sheet(set_dir, run)) and not args.force:
        raise CliError(
            f"the sheet of run {run!r} holds labels",
            help=["Use --force to replace it (the labels are lost)"],
            code=2,
        )
    set_doc = faithset.load_set(set_dir)
    sheet = faithset.build_sheet(
        set_dir,
        set_doc,
        run,
        faithset.load_answers(set_dir, run),
        reference=_reference(set_dir, against),
    )
    faithset.save_sheet(set_dir, run, sheet)
    rows = cast("list[dict[str, Any]]", sheet["items"])
    carried = sum(1 for r in rows if r["carried"])
    return {"run": run, "against": against, "items": len(rows), "carried": carried}


def cmd_score(args: argparse.Namespace) -> dict[str, Any]:
    set_dir = Path(args.set_dir)
    run = _check_run(args.run)
    return faithset.score_run(
        faithset.load_set(set_dir),
        run,
        faithset.load_answers(set_dir, run),
        faithset.load_sheet(set_dir, run),
        _reference(set_dir, args.against),
    )


# --- command line --------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="python -m analyze_video_axi.bench.faith",
        description="Check that frame descriptions stay true to the image, on a fixed frame set.",
    )
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    add = sub.add_parser("add", help="copy frames of a job into the set")
    add.add_argument("set_dir")
    add.add_argument("--job", required=True, help="job id or unique prefix")
    add.add_argument("--split", required=True, help="dev, test or golden")
    source = add.add_mutually_exclusive_group(required=True)
    source.add_argument("--sheet", help="a bench judge sheet: its frames and labels")
    source.add_argument("--sample", type=int, metavar="N", help="N more described frames")
    source.add_argument("--golden", help="a golden file: the frames of its text and kind items")
    add.add_argument("--seed", type=int, default=0, help="seed of --sample (default 0)")

    desc = sub.add_parser("describe", help="describe every item with the model")
    desc.add_argument("set_dir")
    desc.add_argument("--run", required=True)
    desc.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    desc.add_argument("--batch", type=int, help="frames per model call (default: stage default)")
    desc.add_argument("--crop", metavar="X,Y,W,H", help="crop in keyframe pixels before the model")
    desc.add_argument("--zoom", type=float, default=1.0, help="enlarge the (cropped) images")
    desc.add_argument(
        "--model",
        default=faithrun.MODEL_4B,
        choices=faithrun.MODEL_CHOICES,
        help="4b: the stage model (default); 8b-4bit: Qwen3-VL-8B in NF4 (CUDA only)",
    )
    desc.add_argument("--force", action="store_true", help="replace an existing run")

    sheet = sub.add_parser("sheet", help="write the sheet of a run to label")
    sheet.add_argument("set_dir")
    sheet.add_argument("--run", required=True)
    sheet.add_argument("--against", help=f"run to carry labels from (default {STORED})")
    sheet.add_argument("--force", action="store_true", help="replace a sheet that holds labels")

    score = sub.add_parser("score", help="print the score of a run as JSON")
    score.add_argument("set_dir")
    score.add_argument("--run", required=True)
    score.add_argument("--against", help="run to compare labels and answer length with")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        commands = {
            "add": cmd_add,
            "describe": cmd_describe,
            "sheet": cmd_sheet,
            "score": cmd_score,
        }
        result = commands[args.command](args)
    except CliError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        for line in exc.help:
            print(f"help: {line}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=1 if args.command == "score" else None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
