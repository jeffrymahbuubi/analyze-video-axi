"""`doctor`: check ffmpeg, the compute device, the 4-bit package and the pinned model folders.

Required models (`MODELS`) missing: exit code 1 and their fetch commands. Optional models
(`OPTIONAL_MODELS`, e.g. the 8B of `index --model 8b-4bit`) and the `bitsandbytes` package are
only listed (`absent` / `not installed`); they never change the exit code or add a help line.
Changes nothing.
"""

import argparse
import importlib
from importlib import metadata
from typing import Any

from analyze_video_axi.contracts import CliError, Payload
from analyze_video_axi.media.ffmpeg import FFMPEG_DIR_ENV, ffmpeg_bin, ffprobe_bin, tool_version
from analyze_video_axi.models import (
    MODELS,
    NEEDED_FOR,
    OPTIONAL_MODELS,
    QUANT_PACKAGE,
    fetch_command,
    model_dir,
    require_model,
)
from analyze_video_axi.store import models_root

SUMMARY = "Check ffmpeg, the compute device, the 4-bit package and the model folders"


_EXAMPLES = """\
examples:
  analyze-video-axi doctor
"""


def configure(parser: argparse.ArgumentParser) -> None:
    parser.epilog = _EXAMPLES
    del parser  # doctor takes no flags beyond the global ones


def _find_tool(finder: Any) -> str | None:
    try:
        return str(finder())
    except CliError:
        return None


def _ffmpeg_version() -> str:
    try:
        return tool_version()
    except CliError as exc:
        return f"unknown ({exc.message})"


def _device() -> tuple[str, str, str]:
    """`(device, gpu name, torch description)`; an unimportable torch is reported, not raised."""
    try:
        torch: Any = importlib.import_module("torch")
    except Exception as exc:  # broken installs raise more than ImportError
        return "cpu", "", f"not importable: {type(exc).__name__}: {exc}"
    description = str(torch.__version__)
    try:
        if torch.cuda.is_available():
            return "cuda", str(torch.cuda.get_device_name(0)), description
    except Exception as exc:
        return "cpu", "", f"{description}, cuda check failed: {exc}"
    return "cpu", "", description


def _quant_version() -> str:
    """Version of the 4-bit package, or `not installed`; read from metadata, never imported."""
    try:
        return metadata.version(QUANT_PACKAGE)
    except metadata.PackageNotFoundError:
        return "not installed"


def _model_row(role: str, *, optional: bool = False) -> dict[str, str]:
    try:
        require_model(role)
        status = "present"
    except CliError:
        status = "absent" if optional else "missing"
    return {
        "role": role,
        "status": status,
        "needed_for": NEEDED_FOR[role] if optional else "index",
        "path": str(model_dir(role)),
    }


def run(args: argparse.Namespace) -> Payload:
    del args
    ffmpeg_path = _find_tool(ffmpeg_bin)
    ffprobe_path = _find_tool(ffprobe_bin)
    device, gpu, torch_info = _device()
    required = [_model_row(role) for role in MODELS]
    models = required + [_model_row(role, optional=True) for role in OPTIONAL_MODELS]

    help_lines: list[str] = []
    if ffmpeg_path is None or ffprobe_path is None:
        help_lines.append(
            f"Install ffmpeg, put it on PATH or set {FFMPEG_DIR_ENV} to the folder holding "
            "ffmpeg and ffprobe"
        )
    help_lines += [fetch_command(m["role"]) for m in required if m["status"] == "missing"]

    data: dict[str, Any] = {
        "ffmpeg": ffmpeg_path or "missing",
        "ffprobe": ffprobe_path or "missing",
        "ffmpeg_version": _ffmpeg_version() if ffmpeg_path else "unknown",
        "device": device,
        "gpu": gpu or "none",
        "torch": torch_info,
        QUANT_PACKAGE: _quant_version(),
        "models_root": str(models_root()),
        "models": models,
    }
    problem = bool(help_lines)
    return Payload(data=data, help=help_lines, exit_code=1 if problem else 0)
