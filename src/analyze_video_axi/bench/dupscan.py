"""`python -m analyze_video_axi.bench.dupscan <job>...`: the current duplicate rule, stored frames.

Read-only and offline: it recomputes the moving-region mask from `work/strip`, applies
`media.dedup.judge_duplicates` to the stored keyframes (no model, nothing written) and compares the
result with the stored `duplicate_of`. One JSON line per job on stdout:

- `job`, `frames`: job id, number of keyframes.
- `strip_pairs`, `mask_cells`: strip pairs that feed the mask (0 without a strip), mask cells.
- `pixel_check`: false when the mask covers more than `MASK_MAX_SHARE` (fingerprint rule only).
- `unique_before` / `unique_after`: unique frames stored, and under the current rule.
- `newly_unique` / `newly_duplicate`: ms of stored duplicates that are now unique, and of stored
  unique frames that are now duplicates. `transient`: ms kept duplicates by the settle rule.
- `largest_kept`: the 5 duplicates with the largest changed share (`ms`, `of`, `share`).
- `repeats_earlier`: unique frames (current rule) that match ANY earlier unique frame by the pixel
  test; what a "reuse the answer of a screen seen earlier" step could skip. 0 without pixel check.
- `describe_seconds`: stored describe seconds of the stored unique frames. `extra_seconds`: an
  estimate of the change: per newly unique frame the mean stored seconds of the `ok` unique frames
  of the kind of the frame it was a duplicate of (overall mean without one), minus the stored
  seconds of the newly duplicate frames.
- with `--sample N`: `sample`, N of `newly_unique` (seeded, time order), each with `ms`, `time`,
  `at` (its image), `was_duplicate_of` (the image of the unique frame it used to repeat) and
  `share`, for an eye check.

Reuse of described screens (`media.dedup.mark_seen`, intervals from `stages.frames.intervals` with
the kept ranges of `deadair.json` and the strip), on the unique frames of the current rule:

- `reuse`: unique frames that would get a `same_as` (quiet interval, a screen described earlier);
  0 without pixel check. `reuse_active`: further matches when every frame may reuse, i.e. repeated
  screens that are described because their interval is active. `reuse_pairs`: `[[ms, same_as], ..]`.
- `reuse_seconds`: stored describe seconds of the `reuse` frames that hold a model answer.
- `reuse_agreement`: over the pairs where both frames hold a stored model answer, `pairs`,
  `kind_equal`, `text_median` (similarity of the lower-cased, whitespace-collapsed `text`; null
  without pairs) and `text_low` (ms of the pairs under 0.5).
- `reuse_stored`: stored rows with a `same_as`. `reuse_flips`: ms whose stored `same_as` differs
  from the recomputed one (empty when none is stored).
- with `--reuse-sample N`: `reuse_sample`, N of `reuse_pairs` (seeded, time order), each with `ms`,
  `time`, `at`, `same_as`, `same_as_at`, `share`, `kind_equal` and `text_similarity` (the last two
  null unless both frames hold a model answer), for an eye check.

Exit 0, or 2 on a `CliError` (unknown job, a missing keyframe image, no `deadair.json`).
"""

import argparse
import itertools
import json
import random
import re
import statistics
import sys
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any

import numpy as np

from analyze_video_axi.contracts import CliError, Frame, Job, fmt_time
from analyze_video_axi.media.dedup import (
    ACTIVITY_MIN,
    CHANGED_MAX,
    MASK_GRID,
    MASK_MAX_SHARE,
    Mask,
    Screen,
    Thumb,
    Verdict,
    changed_share,
    grey_thumb,
    judge_duplicates,
    mark_seen,
    moving_mask,
    screen_thumb,
)
from analyze_video_axi.stages.frames import intervals
from analyze_video_axi.store import open_job

DEFAULT_SEED = 7
LARGEST_KEPT = 5
TEXT_LOW = 0.5  # text similarity under this is listed in `reuse_agreement.text_low`
_PAIR_GAP = 1.25  # strip frames further apart than step * this are no pair (as in `moving_mask`)
_STRIP_FILE = re.compile(r"^s(\d{8})\.jpg$")


def _load_strip(job: Job) -> list[tuple[int, Thumb]]:
    """The strip thumbnails `(ms, grey)` of the job, in time order; empty without a strip."""
    folder = job.dir / "work" / "strip"
    if not folder.is_dir():
        return []
    found = [(int(m.group(1)), p) for p in folder.iterdir() if (m := _STRIP_FILE.match(p.name))]
    return [(ms, grey_thumb(path)) for ms, path in sorted(found)]


def _strip_pairs(strip: Sequence[tuple[int, Thumb]], step_ms: int) -> int:
    """Consecutive strip frames close enough to be a pair for the mask."""
    return sum(1 for (a, _), (b, _) in itertools.pairwise(strip) if not b - a > step_ms * _PAIR_GAP)


def _check_images(job: Job, rows: Sequence[Frame]) -> None:
    for row in rows:
        path = job.frame_path(row["ms"])
        if not path.is_file():
            raise CliError(
                f"keyframe image {path.name} of job {job.id} is missing",
                help=[f"Expected at {path}", "Re-run the frames stage: `index <video> --force`"],
            )


def _repeats_earlier(job: Job, unique_ms: Sequence[int], mask: Mask) -> int:
    """Unique frames whose picture matches an earlier unique frame (pixel test only)."""
    seen: list[Screen] = []
    count = 0
    for ms in unique_ms:
        screen = screen_thumb(job.frame_path(ms))
        if any(changed_share(screen, old, mask) <= CHANGED_MAX for old in seen):
            count += 1
        seen.append(screen)
    return count


def _extra_seconds(
    by_ms: dict[int, Frame], newly_unique: Sequence[int], newly_duplicate: Sequence[int]
) -> float:
    """Estimated describe seconds added (or saved) by the current rule."""
    ok = [f for f in by_ms.values() if f["duplicate_of"] is None and f["status"] == "ok"]
    overall = sum(f["seconds"] for f in ok) / len(ok) if ok else 0.0
    by_kind: dict[str, list[float]] = {}
    for f in ok:
        by_kind.setdefault(f["kind"], []).append(f["seconds"])
    total = 0.0
    for ms in newly_unique:
        was = by_ms[ms]["duplicate_of"]
        same = by_kind.get(by_ms[was]["kind"]) if was in by_ms else None
        total += sum(same) / len(same) if same else overall
    total -= sum(by_ms[ms]["seconds"] for ms in newly_duplicate)
    return round(total, 1)


def _sample(
    job: Job,
    by_ms: dict[int, Frame],
    verdicts: dict[int, Verdict],
    newly_unique: Sequence[int],
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)  # noqa: S311 - a repeatable eye-check sample, not security
    chosen = sorted(rng.sample(list(newly_unique), min(count, len(newly_unique))))
    sample: list[dict[str, Any]] = []
    for ms in chosen:
        share, was = verdicts[ms].share, by_ms[ms]["duplicate_of"]
        sample.append(
            {
                "ms": ms,
                "time": fmt_time(ms),
                "at": str(job.frame_path(ms)),
                "was_duplicate_of": str(job.frame_path(was)) if was is not None else None,
                "share": None if share is None else round(share, 5),
            }
        )
    return sample


def _answered(row: Frame) -> bool:
    """The stored row holds a model answer (a unique frame that was described, not copied)."""
    return row["duplicate_of"] is None and row["status"] == "ok" and row["raw"] != ""


def _similarity(a: str, b: str) -> float:
    one, two = " ".join(a.lower().split()), " ".join(b.lower().split())
    return SequenceMatcher(None, one, two, autojunk=False).ratio()


def _reuse_seen(
    job: Job,
    rows: Sequence[Frame],
    verdicts: dict[int, Verdict],
    unique: Sequence[int],
    mask: Mask,
    strip: Sequence[tuple[int, Thumb]],
) -> tuple[dict[int, int | None], int]:
    """`mark_seen` as the frames stage runs it, and the matches an active interval holds back."""
    stamps = [f["ms"] for f in rows]
    duplicates = {ms: verdicts[ms].duplicate_of for ms in stamps}
    spans = intervals(stamps, duplicates, job.load_deadair()["kept"], dict(strip))
    quiet = {ms for ms in unique if spans[ms][1] < ACTIVITY_MIN}
    frames = [(ms, job.frame_path(ms)) for ms in unique]
    seen = mark_seen(frames, mask, may_reuse=quiet)
    everywhere = mark_seen(frames, mask, may_reuse=set(unique))
    matched = sum(1 for same in seen.values() if same is not None)
    active = sum(1 for same in everywhere.values() if same is not None) - matched
    return seen, active


def _reuse_keys(
    by_ms: dict[int, Frame],
    unique: Sequence[int],
    seen: dict[int, int | None],
    active: int,
) -> dict[str, Any]:
    """The `reuse*` keys of the report (without the sample)."""
    pairs: list[list[int]] = [[ms, same] for ms, same in sorted(seen.items()) if same is not None]
    seconds = sum(by_ms[ms]["seconds"] for ms, _ in pairs if _answered(by_ms[ms]))
    kind_equal = 0
    similarities: list[float] = []
    low: list[int] = []
    for ms, same in pairs:
        if not (_answered(by_ms[ms]) and _answered(by_ms[same])):
            continue
        similarity = _similarity(by_ms[ms]["text"], by_ms[same]["text"])
        kind_equal += by_ms[ms]["kind"] == by_ms[same]["kind"]
        similarities.append(similarity)
        if similarity < TEXT_LOW:
            low.append(ms)
    stored = sum(1 for f in by_ms.values() if f.get("same_as") is not None)
    flips = [ms for ms in unique if by_ms[ms].get("same_as") != seen[ms]] if stored else []
    return {
        "reuse": len(pairs),
        "reuse_active": active,
        "reuse_pairs": pairs,
        "reuse_seconds": round(seconds, 1),
        "reuse_agreement": {
            "pairs": len(similarities),
            "kind_equal": kind_equal,
            "text_median": round(statistics.median(similarities), 3) if similarities else None,
            "text_low": low,
        },
        "reuse_stored": stored,
        "reuse_flips": flips,
    }


def _reuse_sample(
    job: Job,
    by_ms: dict[int, Frame],
    mask: Mask,
    pairs: list[list[int]],
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)  # noqa: S311 - a repeatable eye-check sample, not security
    chosen = sorted(rng.sample(pairs, min(count, len(pairs))))
    sample: list[dict[str, Any]] = []
    for ms, same in chosen:
        share = changed_share(
            screen_thumb(job.frame_path(ms)), screen_thumb(job.frame_path(same)), mask
        )
        both = _answered(by_ms[ms]) and _answered(by_ms[same])
        sample.append(
            {
                "ms": ms,
                "time": fmt_time(ms),
                "at": str(job.frame_path(ms)),
                "same_as": same,
                "same_as_at": str(job.frame_path(same)),
                "share": round(share, 5),
                "kind_equal": by_ms[ms]["kind"] == by_ms[same]["kind"] if both else None,
                "text_similarity": (
                    round(_similarity(by_ms[ms]["text"], by_ms[same]["text"]), 3) if both else None
                ),
            }
        )
    return sample


def scan_job(
    job: Job,
    *,
    sample: int | None = None,
    seed: int = DEFAULT_SEED,
    reuse_sample: int | None = None,
) -> dict[str, Any]:
    """Apply the current duplicate rule to the stored keyframes of `job`; never writes."""
    document = job.load_frames()
    rows = sorted(document["frames"], key=lambda f: f["ms"])
    _check_images(job, rows)
    job.load_deadair()  # fail early (exit 2) when the kept ranges are missing
    by_ms = {f["ms"]: f for f in rows}

    strip = _load_strip(job)
    step_ms = document["strip_step_ms"]
    mask = moving_mask(strip, step_ms=step_ms) if strip else np.zeros(MASK_GRID, dtype=np.bool_)
    pixel_check = float(mask.mean()) <= MASK_MAX_SHARE
    verdicts = judge_duplicates([(f["ms"], job.frame_path(f["ms"])) for f in rows], mask)

    stored_unique = [ms for ms, f in by_ms.items() if f["duplicate_of"] is None]
    unique = [ms for ms in by_ms if verdicts[ms].duplicate_of is None]
    newly_unique = [ms for ms in by_ms if by_ms[ms]["duplicate_of"] is not None and ms in unique]
    newly_duplicate = [ms for ms in stored_unique if verdicts[ms].duplicate_of is not None]
    kept = sorted(
        (ms for ms, v in verdicts.items() if v.duplicate_of is not None and v.share is not None),
        key=lambda ms: (-(verdicts[ms].share or 0.0), ms),
    )[:LARGEST_KEPT]

    result: dict[str, Any] = {
        "job": job.id,
        "frames": len(rows),
        "strip_pairs": _strip_pairs(strip, step_ms),
        "mask_cells": int(mask.sum()),
        "pixel_check": pixel_check,
        "unique_before": len(stored_unique),
        "unique_after": len(unique),
        "newly_unique": newly_unique,
        "newly_duplicate": newly_duplicate,
        "transient": [ms for ms, v in verdicts.items() if v.transient],
        "largest_kept": [
            {
                "ms": ms,
                "of": verdicts[ms].duplicate_of,
                "share": round(verdicts[ms].share or 0.0, 5),
            }
            for ms in kept
        ],
        "repeats_earlier": _repeats_earlier(job, unique, mask) if pixel_check else 0,
        "describe_seconds": round(sum(by_ms[ms]["seconds"] for ms in stored_unique), 1),
        "extra_seconds": _extra_seconds(by_ms, newly_unique, newly_duplicate),
    }
    seen: dict[int, int | None] = {ms: None for ms in unique}
    active = 0
    if pixel_check:
        seen, active = _reuse_seen(job, rows, verdicts, unique, mask, strip)
    result |= _reuse_keys(by_ms, unique, seen, active)
    if sample is not None:
        result["sample"] = _sample(job, by_ms, verdicts, newly_unique, sample, seed)
    if reuse_sample is not None:
        result["reuse_sample"] = _reuse_sample(
            job, by_ms, mask, result["reuse_pairs"], reuse_sample, seed
        )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analyze_video_axi.bench.dupscan",
        description="Re-score the duplicate keyframes of jobs with the current rule (read-only).",
    )
    parser.add_argument("jobs", nargs="+", metavar="job", help="job id or unique prefix")
    parser.add_argument("--sample", type=int, metavar="N", help="list N newly unique frames")
    parser.add_argument("--reuse-sample", type=int, metavar="N", help="list N reused frames")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of both samples")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        for ref in args.jobs:
            report = scan_job(
                open_job(ref),
                sample=args.sample,
                seed=args.seed,
                reuse_sample=args.reuse_sample,
            )
            print(json.dumps(report))
    except CliError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        for line in exc.help:
            print(f"help: {line}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
