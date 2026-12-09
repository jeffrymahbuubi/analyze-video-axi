"""`python -m analyze_video_axi.bench.reparse <job>...`: the current parser on stored answers.

Read-only and offline: it re-parses the stored `raw` answer of every unique frame of each job with
`describe.parse_description` (no model, nothing written). One JSON line per job on stdout:

- `failed_before`: unique frames stored as `failed`.
- `repaired` / `cut`: those frames that parse now, without / with the `TEXT_CUT_MARK` text.
- `still_failed`: ms of the failed frames that still do not parse; `failed_after`: their share.
- `changed_ok`: ms of `ok` frames whose kind, title, description or text would change; frames
  that hold a copied answer (`reuse.is_copy`) are left out.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from typing import Any

from analyze_video_axi.contracts import CliError, Frame, Frames
from analyze_video_axi.stages import describe, reuse
from analyze_video_axi.store import open_job

Parser = Callable[[str], dict[str, str] | None]
# `motion` is left out: the stage empties it for frames sent without interval images.
_COMPARED = ("kind", "title", "description", "text")


def _is_cut(text: str) -> bool:
    return text == describe.TEXT_CUT_MARK or text.endswith("\n" + describe.TEXT_CUT_MARK)


def _changed(frame: Frame, parsed: dict[str, str] | None) -> bool:
    if parsed is None:
        return True
    return any(parsed[key] != frame[key] for key in _COMPARED)


def count_salvage(frames: Frames, parse: Parser = describe.parse_description) -> dict[str, Any]:
    """Count what `parse` recovers from the stored answers of the unique frames."""
    unique = [f for f in frames["frames"] if f["duplicate_of"] is None]
    failed_before = repaired = cut = 0
    still_failed: list[int] = []
    changed_ok: list[int] = []
    for frame in unique:
        if frame["status"] == "failed":
            failed_before += 1
            parsed = parse(frame["raw"])
            if parsed is None:
                still_failed.append(frame["ms"])
            elif _is_cut(parsed["text"]):
                cut += 1
            else:
                repaired += 1
        elif (
            frame["status"] == "ok"
            and not reuse.is_copy(frame)  # a copied answer has no raw to parse
            and _changed(frame, parse(frame["raw"]))
        ):
            changed_ok.append(frame["ms"])
    return {
        "unique": len(unique),
        "failed_before": failed_before,
        "repaired": repaired,
        "cut": cut,
        "still_failed": still_failed,
        "changed_ok": changed_ok,
        "failed_after": round(len(still_failed) / len(unique), 4) if unique else 0.0,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analyze_video_axi.bench.reparse",
        description="Re-parse the stored answers of jobs with the current parser (read-only).",
    )
    parser.add_argument("jobs", nargs="+", metavar="job", help="job id or unique prefix")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    exit_code = 0
    try:
        for ref in args.jobs:
            job = open_job(ref)
            result = count_salvage(job.load_frames())
            print(json.dumps({"job": job.id, **result}))
            if result["changed_ok"]:
                exit_code = 1
    except CliError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        for line in exc.help:
            print(f"help: {line}", file=sys.stderr)
        return 2
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
