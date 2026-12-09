"""`python -m analyze_video_axi.bench <slice|run|judge-sheet|report|template>`.

- `slice`: cut a time range out of a video by ffmpeg stream copy (no re-encode).
- `run [--model NAME]`: index a video through the package entry point in a subprocess, score the
  job (`--model` goes to `index`; `results.json` records the job's model), check every
  lookup page against the token budget and write `runs/bench/<label>-<job id>/results.json` and
  `report.md`.
- `judge-sheet`: write N described frames (fixed seed, `label: null`) for the session to judge.
- `report`: re-score a run from its `results.json`, including filled judge labels.
- `template`: print the golden file format.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

from analyze_video_axi import models
from analyze_video_axi.bench import (
    Inputs,
    Runner,
    check_lookups,
    evaluate_job,
    make_judge_sheet,
    render_report,
    run_dir,
)
from analyze_video_axi.bench.golden import TEMPLATE, load_golden
from analyze_video_axi.contracts import CliError, Job, parse_time, read_json, write_json
from analyze_video_axi.media.ffmpeg import ffmpeg_bin, run_tool
from analyze_video_axi.store import job_id_for, open_job

# The CLI entry point as a child process: `analyze-video-axi` may not be on PATH in a dev checkout.
_ENTRY = "from analyze_video_axi import main; main()"
DEFAULT_OUT_ROOT = Path("runs/bench")
INDEX_TIMEOUT_S = 24 * 3600
LOOKUP_TIMEOUT_S = 300
Indexer = Callable[[Path], Job]


def _cli(args: Sequence[str], *, timeout: int) -> str:
    return run_tool([sys.executable, "-c", _ENTRY, *args], timeout=timeout).stdout


def cli_runner(args: Sequence[str]) -> str:
    """Run one lookup command in a subprocess and return its stdout."""
    return _cli(args, timeout=LOOKUP_TIMEOUT_S)


def index_video(video: Path, model: str | None = None) -> Job:
    """Index `video` with `analyze-video-axi index` in a subprocess (a rerun is a cache hit).

    `model` is passed as `--model`; without it the command is `index <video>` (the job's model).
    """
    if not video.is_file():
        raise CliError(f"video not found: {video}")
    command = ["index", str(video)] + ([] if model is None else ["--model", model])
    _cli(command, timeout=INDEX_TIMEOUT_S)
    job = open_job(job_id_for(video))
    status = job.manifest()["status"]
    if status not in ("indexed", "partial"):
        raise CliError(
            f"indexing {video.name} ended with status {status}",
            help=[f"Run `analyze-video-axi show {job.id}` to see the failed stage"],
        )
    return job


def slice_video(video: Path, start: str, end: str, out: Path) -> None:
    """Stream-copy `[start, end]` of `video` to `out` (cuts snap to keyframes)."""
    start_ms, end_ms = parse_time(start), parse_time(end)
    if end_ms <= start_ms:
        raise CliError("--end must be later than --start", code=2)
    if not video.is_file():
        raise CliError(f"video not found: {video}")
    if out.resolve() == video.resolve():
        raise CliError("--out must differ from the source video", code=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error"]
    cmd += ["-ss", f"{start_ms / 1000:.3f}", "-i", str(video)]
    cmd += ["-t", f"{(end_ms - start_ms) / 1000:.3f}", "-c", "copy", str(out)]
    run_tool(cmd, timeout=3600)


def _write_outputs(directory: Path, results: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "results.json", results)
    (directory / "report.md").write_text(render_report(results), encoding="utf-8", newline="\n")


def run_bench(
    video: Path,
    *,
    label: str,
    inputs: Inputs,
    out_root: Path = DEFAULT_OUT_ROOT,
    indexer: Indexer = index_video,
    runner: Runner = cli_runner,
    lookups: bool = True,
) -> Path:
    """Index, score and write the run folder; returns it. `indexer` and `runner` are test seams."""
    job = indexer(video)
    directory = run_dir(out_root, label, job.id)
    judge = Inputs(inputs.golden, inputs.cuts, inputs.baseline, directory / "judge-sheet.json")
    queries: list[str] = []
    if inputs.golden:
        queries = [" ".join(q.keywords[:2]) for q in load_golden(inputs.golden).question]
    found = check_lookups(job, runner, queries) if lookups else None
    _write_outputs(directory, evaluate_job(job, label, judge, found))
    return directory


def _path(value: str | None) -> Path | None:
    return Path(value) if value else None


def rescore(directory: Path) -> dict[str, Any]:
    """Re-score a run folder from its `results.json` (keeps the stored lookup check)."""
    old = cast("dict[str, Any]", read_json(directory / "results.json"))
    stored = cast("dict[str, str | None]", old["inputs"])
    inputs = Inputs(
        golden=_path(stored.get("golden")),
        cuts=_path(stored.get("cuts")),
        baseline=_path(stored.get("baseline")),
        judge=directory / "judge-sheet.json",
    )
    results = evaluate_job(Job(Path(old["job_dir"])), old["label"], inputs, old.get("lookups"))
    _write_outputs(directory, results)
    return results


def _summary(results: dict[str, Any], directory: Path) -> str:
    bars = [b for b in results["bars"] if b["status"] != "n/a"]
    met = sum(b["status"] == "met" for b in bars)
    lines = [f"run: {directory}", f"bars: {met} of {len(bars)} met"]
    lines += [
        f"  {b['status']}: {b['label']} = {b['value']:.3f} (bar {b['op']} {b['threshold']})"
        for b in bars
        if b["status"] in ("missed", "pending")
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m analyze_video_axi.bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cut = sub.add_parser("slice", help="stream-copy a time range of a video")
    cut.add_argument("video", type=Path)
    cut.add_argument("--start", required=True, help="e.g. 0:33:00")
    cut.add_argument("--end", required=True, help="e.g. 0:38:00")
    cut.add_argument("--out", required=True, type=Path)

    run = sub.add_parser("run", help="index, score, write results.json and report.md")
    run.add_argument("video", type=Path)
    run.add_argument("--label", required=True, help="run name, e.g. A, B or C")
    run.add_argument("--golden", type=Path, help="golden file (resources/evals/...)")
    run.add_argument(
        "--cuts", type=Path, help="cuts.json whose `removed` list is the dead-air truth"
    )
    run.add_argument("--baseline", type=Path, help="results.json of an earlier run (scene count)")
    run.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    run.add_argument(
        "--model",
        choices=tuple(models.VLM_CHOICES),
        metavar="NAME",
        help=f"description model passed to `index --model` ({', '.join(models.VLM_CHOICES)}); "
        "omitted: the job's model",
    )
    run.add_argument(
        "--skip-lookups", action="store_true", help="do not run the lookup budget check"
    )

    sheet = sub.add_parser("judge-sheet", help="write frames for the session to judge")
    sheet.add_argument("job", help="job id or unique prefix")
    sheet.add_argument("--label", required=True, help="label of the run this sheet belongs to")
    sheet.add_argument("-n", type=int, default=20, help="number of frames (default 20)")
    sheet.add_argument("--seed", type=int, default=7)
    sheet.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    sheet.add_argument("--force", action="store_true", help="overwrite a sheet that exists")

    rep = sub.add_parser("report", help="re-score a run folder, including judge labels")
    rep.add_argument("run_dir", type=Path)

    sub.add_parser("template", help="print the golden file format")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "slice":
            slice_video(args.video, args.start, args.end, args.out)
            print(f"wrote {args.out}")
        elif args.command == "run":
            inputs = Inputs(golden=args.golden, cuts=args.cuts, baseline=args.baseline)
            model = args.model
            directory = run_bench(
                args.video,
                label=args.label,
                inputs=inputs,
                out_root=args.out_root,
                indexer=lambda video: index_video(video, model),
                lookups=not args.skip_lookups,
            )
            print(
                _summary(cast("dict[str, Any]", read_json(directory / "results.json")), directory)
            )
        elif args.command == "judge-sheet":
            job = open_job(args.job)
            path = run_dir(args.out_root, args.label, job.id) / "judge-sheet.json"
            if path.exists() and not args.force:
                raise CliError(
                    f"{path} exists and may hold labels", help=["Use --force to overwrite it"]
                )
            write_json(path, make_judge_sheet(job, args.n, args.seed))
            print(f"wrote {path}")
        elif args.command == "report":
            results = rescore(args.run_dir)
            print(_summary(results, args.run_dir))
        else:
            print(json.dumps(TEMPLATE, indent=2))
    except CliError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        for line in exc.help:
            print(f"help: {line}", file=sys.stderr)
        return exc.code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
