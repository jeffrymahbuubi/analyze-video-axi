"""Locating and running ffmpeg/ffprobe. Every subprocess call goes through `run_tool`."""

import os
import shutil
import subprocess

from analyze_video_axi.contracts import CliError

FFMPEG_DIR_ENV = "ANALYZE_VIDEO_AXI_FFMPEG_DIR"
_DOCTOR = "Run `analyze-video-axi doctor` to check ffmpeg and the models"


def _find(name: str) -> str:
    """`ANALYZE_VIDEO_AXI_FFMPEG_DIR` first, then PATH; no download fallback."""
    folder = os.environ.get(FFMPEG_DIR_ENV)
    found = shutil.which(name, path=folder) if folder else None
    found = found or shutil.which(name)
    if found is None:
        raise CliError(
            f"{name} was not found: install ffmpeg, put it on PATH or set {FFMPEG_DIR_ENV}",
            help=[_DOCTOR],
        )
    return found


def ffmpeg_bin() -> str:
    return _find("ffmpeg")


def ffprobe_bin() -> str:
    return _find("ffprobe")


def run_tool(cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
    """Run an external tool; stdout and stderr are decoded as UTF-8 (bad bytes replaced).

    Raises `CliError` when the tool cannot start, times out, or exits non-zero; the message holds
    the tool name, the exit code and the last stderr line, never the full output.
    """
    tool = os.path.basename(cmd[0]) if cmd else "tool"  # noqa: PTH119
    try:
        result = subprocess.run(  # noqa: S603  (the only subprocess call of the tool)
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        raise CliError(f"{tool} timed out after {timeout} s", help=[_DOCTOR]) from None
    except OSError as exc:
        raise CliError(f"{tool} could not start: {exc.strerror or exc}", help=[_DOCTOR]) from exc
    if result.returncode != 0:
        lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
        detail = lines[-1] if lines else "no error output"
        raise CliError(f"{tool} failed (exit {result.returncode}): {detail}", help=[_DOCTOR])
    return result


def tool_version() -> str:
    """Version token of ffmpeg, e.g. '9.1-essentials_build-www.gyan.dev'."""
    out = run_tool([ffmpeg_bin(), "-version"], timeout=30).stdout
    first = out.splitlines()[0] if out.strip() else ""
    parts = first.split()
    if len(parts) >= 3 and parts[0] == "ffmpeg" and parts[1] == "version":
        return parts[2]
    return first or "unknown"
