"""Home view: executable, store and newest jobs (also the session-start hook)."""

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

from analyze_video_axi.commands.jobs import all_rows
from analyze_video_axi.contracts import Payload
from analyze_video_axi.store import home_dir

SUMMARY = "Show the home view: store location and the newest indexed videos"
DESCRIPTION = "Index a video once, then look up its scenes, transcript and on-screen text cheaply."
HOME_LIMIT = 20
_COLUMNS = ("id", "file", "duration", "status")


_EXAMPLES = """\
examples:
  analyze-video-axi
  analyze-video-axi home --here
"""


def configure(parser: argparse.ArgumentParser) -> None:
    parser.epilog = _EXAMPLES
    parser.description = "Show the executable, the store and the newest indexed videos."
    parser.add_argument(
        "--here",
        action="store_true",
        help="only videos whose source file lies under the current directory",
    )
    parser.add_argument(
        "--quiet-empty",
        action="store_true",
        help="print nothing when no video matches (for the session hook)",
    )


def _collapse_home(path: str) -> str:
    try:
        rest = Path(path).relative_to(Path.home())
    except ValueError:
        return path
    return str(Path("~") / rest)


def _under_cwd(source: str) -> bool:
    try:
        return Path(source).resolve().is_relative_to(Path.cwd().resolve())
    except OSError:
        return False


def run(args: argparse.Namespace) -> Payload:
    here: bool = args.here
    quiet_empty: bool = args.quiet_empty
    rows = all_rows()
    if here:
        rows = [row for row in rows if _under_cwd(str(row["source"]))]
    if not rows and quiet_empty:
        return Payload(data={})  # empty data and no help: cli.py prints nothing

    exe = shutil.which("analyze-video-axi") or sys.argv[0]
    data: dict[str, Any] = {
        "bin": _collapse_home(exe),
        "description": DESCRIPTION,
        "store": _collapse_home(str(home_dir())),
    }
    if not rows:
        data["message"] = "0 videos indexed here" if here else "0 videos indexed"
    data["jobs"] = [{name: row[name] for name in _COLUMNS} for row in rows[:HOME_LIMIT]]

    if rows:
        first = rows[0]["id"]
        help_lines = [
            f"Run `analyze-video-axi scenes {first}` to browse the newest video's scenes",
            f"Run `analyze-video-axi show {first}` for its stages and totals",
            "Run `analyze-video-axi index <video>` to index another video",
        ]
    else:
        help_lines = ["Run `analyze-video-axi index <video>` to index a video"]
    return Payload(data=data, rows_key="jobs", total=len(rows), help=help_lines)
