"""`python -m analyze_video_axi.bench.regroup <job>...`: the current scene rule on stored frames.

Read-only and offline: it groups the stored keyframes of each job with `scenes.group_scenes` (no
model, nothing written) and compares the result with the stored `scenes.json`. One JSON line per
job on stdout:

- `scenes_before` / `scenes_after` / `growth` (after / before - 1, 4 decimals; null without scenes).
- `shortest_s`: the shortest regrouped scene in seconds (null without scenes).
- `starts_ms`: the regrouped scene starts; `new_starts_ms`: those that no stored scene starts at.
- with `--golden`: `boundary_recall`, `recall_misses`, `boundary_precision` (null unless the file
  says `"boundaries_complete": true`) and `precision_misses`. A `boundary_window` limits both
  scores to the scenes of `scenes_in_window`.
- with `--sample N`: `sample`, N of `new_starts_ms` (seeded), each with `ms`, `time` and the
  `before` / `at` paths of the unique keyframes (the one before the start, the one at it), for an
  eye check.

Exit 0, or 2 on a `CliError`.
"""

import argparse
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from analyze_video_axi.bench import evaluators as ev
from analyze_video_axi.bench.golden import Golden, load_golden
from analyze_video_axi.contracts import (
    CliError,
    DeadRange,
    Frames,
    Job,
    Scenes,
    fmt_time,
)
from analyze_video_axi.stages import scenes as scenes_stage
from analyze_video_axi.store import open_job

DEFAULT_SEED = 7


def regroup_job(frames: Frames, dead: Sequence[DeadRange], stored: Scenes) -> dict[str, Any]:
    """Group the frames with the current rule and compare with the stored scenes."""
    new = scenes_stage.group_scenes(frames["frames"], dead)
    before = len(stored["scenes"])
    stored_starts = {s["start_ms"] for s in stored["scenes"]}
    starts = [s["start_ms"] for s in new]
    lengths = [s["end_ms"] - s["start_ms"] for s in new]
    return {
        "scenes_before": before,
        "scenes_after": len(new),
        "growth": round(len(new) / before - 1, 4) if before else None,
        "shortest_s": round(min(lengths) / 1000, 3) if lengths else None,
        "starts_ms": starts,
        "new_starts_ms": [ms for ms in starts if ms not in stored_starts],
    }


def score_golden(frames: Frames, dead: Sequence[DeadRange], golden: Golden) -> dict[str, Any]:
    """Boundary recall and (for a complete list) precision of the regrouped scenes."""
    new: Scenes = {"scenes": scenes_stage.group_scenes(frames["frames"], dead)}
    windowed = ev.scenes_in_window(new, golden.boundary_window)
    recall = ev.boundary_recall(windowed, golden.boundary)
    result: dict[str, Any] = {
        "boundary_recall": recall.value,
        "recall_misses": list(recall.misses),
        "boundary_precision": None,
        "precision_misses": [],
    }
    if golden.boundaries_complete:
        precision = ev.boundary_precision(windowed, golden.boundary)
        result["boundary_precision"] = precision.value
        result["precision_misses"] = list(precision.misses)
    return result


def sample_new_starts(
    job: Job, frames: Frames, new_starts: Sequence[int], count: int, seed: int
) -> list[dict[str, Any]]:
    """`count` of the new starts, in time order, with the keyframe paths before and at each."""
    unique = sorted(f["ms"] for f in frames["frames"] if f["duplicate_of"] is None)
    rng = random.Random(seed)  # noqa: S311 - a repeatable eye-check sample, not security
    chosen = sorted(rng.sample(list(new_starts), min(count, len(new_starts))))
    sample: list[dict[str, Any]] = []
    for ms in chosen:
        earlier = [m for m in unique if m < ms]
        sample.append(
            {
                "ms": ms,
                "time": fmt_time(ms),
                "before": str(job.frame_path(earlier[-1])) if earlier else None,
                "at": str(job.frame_path(ms)),
            }
        )
    return sample


def _dead_ranges(job: Job) -> list[DeadRange]:
    """The dead-air ranges of the job; a job without `deadair.json` has none."""
    if not job.path("deadair").exists():
        return []
    return job.load_deadair()["dead"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analyze_video_axi.bench.regroup",
        description="Regroup the stored frames of jobs with the current scene rule (read-only).",
    )
    parser.add_argument("jobs", nargs="+", metavar="job", help="job id or unique prefix")
    parser.add_argument("--golden", type=Path, help="golden file; scores every job given")
    parser.add_argument("--sample", type=int, metavar="N", help="list N new scene starts to check")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of --sample")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        golden = load_golden(args.golden) if args.golden else None
        for ref in args.jobs:
            job = open_job(ref)
            frames, dead = job.load_frames(), _dead_ranges(job)
            summary = regroup_job(frames, dead, job.load_scenes())
            result: dict[str, Any] = {"job": job.id, **summary}
            if golden is not None:
                result |= score_golden(frames, dead, golden)
            if args.sample is not None:
                result["sample"] = sample_new_starts(
                    job, frames, summary["new_starts_ms"], args.sample, args.seed
                )
            print(json.dumps(result))
    except CliError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        for line in exc.help:
            print(f"help: {line}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
