"""Benchmark harness: scoring, bars, lookup-budget check, judge sheet and the written report.

`python -m analyze_video_axi.bench <slice|run|judge-sheet|report|template>` (see `__main__.py`).
Scoring is deterministic code over the artifacts of one job; the only judged dimension is
faithfulness, with binary labels filled by the session into `judge-sheet.json`.
"""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from analyze_video_axi import models
from analyze_video_axi.bench import evaluators as ev
from analyze_video_axi.bench.golden import Golden, load_cuts, load_golden, read_object
from analyze_video_axi.contracts import (
    DEFAULT_MAX_TOKENS,
    CliError,
    DeadAir,
    Frames,
    Job,
    Scenes,
    Segment,
    Sounds,
    Transcript,
    est_tokens,
    fmt_time,
    overlaps,
)

RESULTS_SCHEMA = "analyze-video-axi/bench/v1"
JUDGE_SCHEMA = "analyze-video-axi/bench-judge/v1"
JUDGE_QUESTION = (
    "true = no claim in the kind, title, description or motion is contradicted by the image; "
    "false = at least one claim is contradicted (the on-screen text is scored by text recall, "
    "not here). Leave null if not yet judged."
)
DEAD_AIR_INSET_MS = 2000  # stream-copy cuts snap to a keyframe (2 s GOP)
LOOKUP_PAGE = {"scenes": 50, "frames": 20, "transcript": 50}
MISS_LIMIT = 20

Runner = Callable[[Sequence[str]], str]  # CLI args (without the program name) -> stdout


@dataclass(frozen=True)
class Bar:
    key: str
    label: str
    op: Literal[">=", "<="]
    threshold: float


# Fixed before the first run (design.md, "Benchmark protocol"); the lead records any change.
BARS: tuple[Bar, ...] = (
    Bar("text_recall", "On-screen text recall", ">=", 0.80),
    Bar("kind_accuracy", "Frame kind accuracy", ">=", 0.85),
    Bar("speech_recall", "Speech term recall", ">=", 0.90),
    Bar("motion_f1", "Motion F1", ">=", 0.70),
    Bar("boundary_recall", "Boundary recall (scene start within tolerance)", ">=", 0.80),
    Bar("boundary_precision", "Boundary precision (scene starts at a listed boundary)", ">=", 0.70),
    Bar("deadair_iou", "Dead-air IoU against cuts.json", ">=", 0.95),
    Bar("nothing_in_dead_air", "Share of indexed items outside dead air", ">=", 1.0),
    Bar("scene_count_delta", "Scene count difference to baseline run", "<=", 0.10),
    Bar("failed_frames", "Failed frames (share of unique frames)", "<=", 0.02),
    Bar("lookups_within_budget", "Lookup pages within the token budget", ">=", 1.0),
    Bar("judged_faithfulness", "Judged faithfulness (binary labels)", ">=", 0.90),
    Bar("index_time_ratio", "Index time / kept duration", "<=", 1.0),
    Bar("peak_vram_gb", "Peak VRAM (GB)", "<=", 14.0),
)


def bar_status(bar: Bar, value: float | None, *, pending: bool = False) -> str:
    """`met`, `missed`, `pending` (judging not finished) or `n/a` (not measured in this run)."""
    if value is None:
        return "n/a"
    if pending:
        return "pending"
    ok = value >= bar.threshold if bar.op == ">=" else value <= bar.threshold
    return "met" if ok else "missed"


def run_dir(out_root: Path, label: str, job_id: str) -> Path:
    return out_root / f"{label}-{job_id}"


# --- lookup budget -------------------------------------------------------------------------------


def _pages(count: int, size: int) -> list[int]:
    return [offset for offset in range(0, max(count, 1), size)]


def check_lookups(
    job: Job, runner: Runner, queries: Sequence[str] = (), *, max_tokens: int = DEFAULT_MAX_TOKENS
) -> dict[str, Any]:
    """Run every lookup command page of the job and check its stdout against the token budget.

    Pages: `scenes` (all pages), per scene `scene`, `frames --scene` and `transcript --scene`
    (all pages), `sounds`, and one `search` per query. A command that fails counts as a failure.
    """
    scenes = job.load_scenes()["scenes"]
    frames = job.load_frames()
    unique = {f["ms"] for f in frames["frames"] if f["duplicate_of"] is None}
    try:
        segments: list[Segment] = job.load_transcript()["segments"]
    except CliError:
        segments = []
    calls: list[list[str]] = [
        ["scenes", job.id, "--offset", str(o)] for o in _pages(len(scenes), 50)
    ]
    for scene in scenes:
        n = str(scene["n"])
        calls.append(["scene", job.id, n])
        n_frames = len([ms for ms in scene["frames"] if ms in unique])
        for offset in _pages(n_frames, LOOKUP_PAGE["frames"]):
            calls.append(["frames", job.id, "--scene", n, "--offset", str(offset)])
        n_segments = len(
            [
                s
                for s in segments
                if overlaps(s["start_ms"], s["end_ms"], scene["start_ms"], scene["end_ms"])
            ]
        )
        for offset in _pages(n_segments, LOOKUP_PAGE["transcript"]):
            calls.append(["transcript", job.id, "--scene", n, "--offset", str(offset)])
    calls.append(["sounds", job.id])
    calls += [["search", job.id, query] for query in queries]

    over: list[str] = []
    failures: list[str] = []
    for args in calls:
        shown = " ".join(args[:1] + args[2:])
        try:
            stdout = runner(args)
        except CliError as exc:
            failures.append(f"{shown}: {exc.message}")
            continue
        tokens = est_tokens(stdout)
        if tokens > max_tokens:
            over.append(f"{shown}: {tokens} tokens")
    within = len(calls) - len(over) - len(failures)
    return {
        "checked": len(calls),
        "within_budget": within,
        "over_budget": over[:MISS_LIMIT],
        "failures": failures[:MISS_LIMIT],
        "max_tokens": max_tokens,
    }


# --- judge sheet ---------------------------------------------------------------------------------


def make_judge_sheet(job: Job, n: int, seed: int) -> dict[str, Any]:
    """`n` described unique frames chosen with a fixed seed; every `label` starts as null."""
    frames = [
        f for f in job.load_frames()["frames"] if f["duplicate_of"] is None and f["status"] == "ok"
    ]
    rng = random.Random(seed)  # noqa: S311  (a reproducible sample, not security)
    picked = sorted(rng.sample(frames, min(n, len(frames))), key=lambda f: f["ms"])
    return {
        "schema": JUDGE_SCHEMA,
        "job": job.id,
        "seed": seed,
        "question": JUDGE_QUESTION,
        "items": [
            {
                "ms": f["ms"],
                "time": fmt_time(f["ms"]),
                "image": str(job.dir / f["file"]),
                "kind": f["kind"],
                "title": f["title"],
                "description": f["description"],
                "text": f["text"],
                "motion": f["motion"],
                "label": None,
            }
            for f in picked
        ],
    }


def judged_faithfulness(path: Path) -> tuple[ev.Score, bool]:
    """Faithfulness over the labelled items of a judge sheet and whether some are still null."""
    items = cast("list[Any]", read_object(path, "judge sheet").get("items", []))
    labels = [cast("dict[str, Any]", i).get("label") for i in items]
    for label in labels:
        if label is not None and not isinstance(label, bool):
            raise CliError(f"judge sheet {path}: `label` must be true, false or null")
    judged = [lab for lab in labels if isinstance(lab, bool)]
    misses = [
        f"frame at {cast('dict[str, Any]', i).get('time')}"
        for i, lab in zip(items, labels, strict=True)
        if lab is False
    ]
    hits = sum(judged)
    score = ev.Score(
        "judged_faithfulness",
        hits / len(judged) if judged else None,
        hits,
        len(judged),
        tuple(misses),
        {"sheet": float(len(labels))},
    )
    return score, len(judged) < len(labels)


# --- scoring one job -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Inputs:
    """Reference files of a run; stored as paths in `results.json` so `report` can re-score."""

    golden: Path | None = None
    cuts: Path | None = None
    baseline: Path | None = None
    judge: Path | None = None

    def as_dict(self) -> dict[str, str | None]:
        return {k: str(v) if v else None for k, v in self.__dict__.items()}


def _empty_transcript() -> Transcript:
    return {"segments": []}


def _empty_sounds() -> Sounds:
    return {"window_s": 10.0, "threshold": 0.30, "events": []}


def _kept_ms(job: Job, deadair: DeadAir | None) -> int:
    if deadair is not None:
        return sum(r["end_ms"] - r["start_ms"] for r in deadair["kept"])
    media = job.manifest()["media"]
    return media["duration_ms"] if media else 0


def evaluate_job(
    job: Job, label: str, inputs: Inputs, lookups: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Score one indexed job; returns the JSON-ready `results.json` document."""
    manifest = job.manifest()
    frames: Frames = job.load_frames()
    scenes: Scenes = job.load_scenes()
    warnings: list[str] = []
    try:
        transcript = job.load_transcript()
    except CliError as exc:
        transcript = _empty_transcript()
        warnings.append(exc.message)
    try:
        sounds = job.load_sounds()
    except CliError as exc:
        sounds = _empty_sounds()
        warnings.append(exc.message)
    try:
        deadair: DeadAir | None = job.load_deadair()
    except CliError as exc:
        deadair = None
        warnings.append(exc.message)

    scores: dict[str, ev.Score] = {}
    golden: Golden | None = load_golden(inputs.golden) if inputs.golden else None
    answers: ev.Answerable | None = None
    if golden is not None:
        filename = manifest["source"]["filename"]
        if golden.video != filename:
            warnings.append(f"golden file is for {golden.video} but the job is {filename}")
        scores["text_recall"] = ev.text_recall(frames, golden.text)
        scores["kind_accuracy"] = ev.kind_accuracy(frames, golden.kind)
        scores["speech_recall"] = ev.speech_recall(transcript, golden.speech)
        scores["motion_f1"] = ev.motion_f1(frames, golden.motion)
        windowed = ev.scenes_in_window(scenes, golden.boundary_window)
        scores["boundary_recall"] = ev.boundary_recall(windowed, golden.boundary)
        if golden.boundaries_complete:
            scores["boundary_precision"] = ev.boundary_precision(windowed, golden.boundary)
        scores["sound_recall"] = ev.sound_recall(sounds, golden.sound)
        if golden.question:
            answers = ev.answerable(transcript, frames, sounds, scenes, golden.question)
    if inputs.cuts and deadair is not None:
        reference = load_cuts(inputs.cuts)
        detected = [(d["start_ms"], d["end_ms"]) for d in deadair["dead"]]
        scores["deadair_iou"] = ev.deadair_iou(reference, detected)
        scores["nothing_in_dead_air"] = ev.nothing_in_dead_air(
            frames, transcript, sounds, reference, DEAD_AIR_INSET_MS
        )
    n_scenes = len(scenes["scenes"])
    if inputs.baseline:
        baseline = read_object(inputs.baseline, "baseline results")
        base_scenes = int(baseline.get("counts", {}).get("scenes", 0))
        scores["scene_count_delta"] = ev.scene_count_delta(n_scenes, base_scenes)
    scores["failed_frames"] = ev.failed_frame_rate(frames)

    latency = ev.latency_stats(frames, manifest, _kept_ms(job, deadair))
    values: dict[str, float | None] = {k: s.value for k, s in scores.items()}
    values["index_time_ratio"] = latency.rtf
    vram = ev.peak_vram_mb(manifest)
    values["peak_vram_gb"] = vram / 1024 if vram is not None else None
    if lookups is not None and lookups["checked"]:
        values["lookups_within_budget"] = lookups["within_budget"] / lookups["checked"]
    pending = False
    if inputs.judge and inputs.judge.exists():
        judge, pending = judged_faithfulness(inputs.judge)
        scores["judged_faithfulness"] = judge
        values["judged_faithfulness"] = judge.value

    return {
        "schema": RESULTS_SCHEMA,
        "label": label,
        "job": job.id,
        "job_dir": str(job.dir),
        "source": manifest["source"]["filename"],
        "model": models.vlm_name(manifest["options"]),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "inputs": inputs.as_dict(),
        "counts": {
            "scenes": n_scenes,
            "unique_frames": len([f for f in frames["frames"] if f["duplicate_of"] is None]),
            "segments": len(transcript["segments"]),
            "sound_events": len(sounds["events"]),
        },
        "measures": {
            k: {**s.as_dict(), "misses": list(s.misses[:MISS_LIMIT])} for k, s in scores.items()
        },
        "answerable": answers.as_dict() if answers else None,
        "latency": latency.as_dict(),
        "peak_vram_mb": vram,
        "lookups": lookups,
        "bars": [
            {
                "key": bar.key,
                "label": bar.label,
                "op": bar.op,
                "threshold": bar.threshold,
                "value": values.get(bar.key),
                "status": bar_status(
                    bar, values.get(bar.key), pending=pending and bar.key == "judged_faithfulness"
                ),
            }
            for bar in BARS
        ],
        "warnings": warnings,
    }


# --- report --------------------------------------------------------------------------------------


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def render_report(results: dict[str, Any]) -> str:
    """The `report.md` text: every bar met or missed, then the numbers behind it."""
    lines = [
        f"# Benchmark {results['label']}: job {results['job']}",
        "",
        f"Source: {results['source']}. Scored {results['created_at']}.",
        f"Description model: {results.get('model', models.VLM_DEFAULT)}.",
        "",
        "## Bars",
        "",
        "| Bar | Measured | Bar | Status |",
        "|---|---|---|---|",
    ]
    for bar in results["bars"]:
        lines.append(
            f"| {bar['label']} | {_num(bar['value'])} | {bar['op']} {bar['threshold']} "
            f"| {bar['status']} |"
        )
    counts = results["counts"]
    lat = results["latency"]
    lines += [
        "",
        "## Index",
        "",
        f"- Scenes {counts['scenes']}, unique frames {counts['unique_frames']}, "
        f"transcript segments {counts['segments']}, sound events {counts['sound_events']}.",
        f"- Frame seconds: p50 {_num(lat['frame_p50_s'])}, p95 {_num(lat['frame_p95_s'])} "
        f"({lat['frames_timed']} frames timed).",
        f"- Index time {lat['total_s']:.0f} s for {lat['kept_s']:.0f} s kept "
        f"(real-time factor {_num(lat['rtf'])}).",
        "- Stage seconds: "
        + ", ".join(f"{name} {sec:.1f}" for name, sec in lat["stage_seconds"].items()),
        f"- Peak VRAM {results['peak_vram_mb']} MB.",
    ]
    answers = results["answerable"]
    if answers:
        lines += [
            "",
            "## Questions answerable from speech alone (reported without a bar)",
            "",
            "| Modality | Questions | Speech only | Full index |",
            "|---|---|---|---|",
        ]
        for modality, row in answers["by_modality"].items():
            lines.append(f"| {modality} | {row['total']} | {row['speech_only']} | {row['full']} |")
        lines.append(f"| all | {answers['total']} | {answers['speech_only']} | {answers['full']} |")
    sound = results["measures"].get("sound_recall")
    if sound and sound["value"] is not None:
        lines += ["", f"Sound recall (reported without a bar): {_num(sound['value'])}."]
    lookups = results["lookups"]
    if lookups:
        lines += [
            "",
            f"## Lookups: {lookups['within_budget']} of {lookups['checked']} pages within "
            f"{lookups['max_tokens']} tokens",
        ]
        lines += [f"- over budget: {m}" for m in lookups["over_budget"]]
        lines += [f"- failed: {m}" for m in lookups["failures"]]
    misses = [(k, v["misses"]) for k, v in results["measures"].items() if v["misses"]]
    if misses:
        lines += ["", "## Misses", ""]
        for key, items in misses:
            lines.append(f"- {key}:")
            lines += [f"  - {m}" for m in items]
    if results["warnings"]:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in results["warnings"]]
    return "\n".join(lines) + "\n"
