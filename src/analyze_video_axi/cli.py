"""Command line entry: parse, dispatch to a command module, render the result as TOON.

A command module exposes `SUMMARY`, `configure(parser)` and `run(args) -> Payload` and never prints.
Modules are imported only when their command runs, so lookups never load model libraries.
"""

import argparse
import importlib
import io
import os
import sys
import traceback
from collections.abc import Sequence
from typing import Any, NoReturn, Protocol, cast

from analyze_video_axi._version import __version__
from analyze_video_axi.commands import COMMANDS
from analyze_video_axi.contracts import (
    DEFAULT_MAX_TOKENS,
    MAX_MAX_TOKENS,
    MIN_MAX_TOKENS,
    CliError,
    Payload,
)
from analyze_video_axi.output import BIN, render, render_data, render_error

DESCRIPTION = "Index a video once, then look up its speech, frames, scenes and sounds cheaply."
_DEBUG_ENV = "ANALYZE_VIDEO_AXI_DEBUG"


class _CommandModule(Protocol):
    SUMMARY: str

    def configure(self, parser: argparse.ArgumentParser) -> None: ...

    def run(self, args: argparse.Namespace) -> Payload: ...


class _Parser(argparse.ArgumentParser):
    """argparse that raises `CliError` (exit code 2) instead of printing and exiting."""

    def __init__(self, command: str) -> None:
        super().__init__(prog=f"{BIN} {command}", add_help=False, allow_abbrev=False)
        self.command = command

    def error(self, message: str) -> NoReturn:
        raise CliError(message, help=self._usage_help(), code=2)

    def parse_strict(self, argv: Sequence[str]) -> argparse.Namespace:
        """Parse `argv`; unknown flags and extra arguments are usage errors."""
        args, extras = self.parse_known_args(list(argv))
        if extras:
            flags = [x for x in extras if x.startswith("-")]
            if flags:
                name = flags[0].split("=", 1)[0]
                message = f"unknown flag {name} for {self.command}"
            else:
                message = f"unexpected argument {extras[0]} for {self.command}"
            raise CliError(message, help=self._usage_help(), code=2)
        return args

    def flags(self) -> list[str]:
        return [
            option
            for action in self._actions  # pyright: ignore[reportPrivateUsage]
            for option in action.option_strings
        ]

    def _usage_help(self) -> list[str]:
        return [
            f"Valid flags for {self.command}: {', '.join(self.flags())}",
            f"Run `{BIN} {self.command} --help` for usage and examples",
        ]


def run(argv: list[str]) -> int:
    """Run the CLI for `argv` (no program name); prints to stdout and returns the exit code."""
    try:
        return _run(argv)
    except CliError as exc:
        _write(render_error(exc.message, exc.help))
        return exc.code
    except KeyboardInterrupt:
        _write(render_error("interrupted", [f"Run `{BIN} jobs` to see what was indexed"]))
        return 1
    except Exception as exc:
        if os.environ.get(_DEBUG_ENV):
            traceback.print_exc(file=sys.stderr)
        message = " ".join(f"{type(exc).__name__}: {exc}".split())
        _write(render_error(message, [f"Run `{BIN} doctor` to check the environment"]))
        return 1


def _run(argv: list[str]) -> int:
    if not argv:
        argv = ["home"]
    head = argv[0]
    if head in ("-v", "-V", "--version"):
        _write(__version__)
        return 0
    if head in ("-h", "--help"):
        _write(_top_help())
        return 0
    if head.startswith("-"):
        raise CliError(f"unknown flag {head}", help=_command_help(), code=2)
    if head not in COMMANDS:
        raise CliError(f"unknown command {head}", help=_command_help(), code=2)

    module, parser = _command_parser(head)
    rest = argv[1:]
    if _wants_help(rest):
        _write(render_data(_help_data(head, module, parser)))
        return 0
    args = parser.parse_strict(rest)
    payload = module.run(args)
    if not payload.data and not payload.help:
        return payload.exit_code  # an empty payload prints nothing (the session hook relies on it)
    _write(render(payload, argv=[head, *rest], max_tokens=cast(int, args.max_tokens)))
    return payload.exit_code


def _command_parser(name: str) -> tuple[_CommandModule, _Parser]:
    module = cast(_CommandModule, importlib.import_module(COMMANDS[name]))
    parser = _Parser(name)
    module.configure(parser)
    _add_globals(parser)
    return module, parser


def command_help(name: str) -> dict[str, Any]:
    """The help of one command as data, the same that `<command> --help` renders:
    {"command": str, "summary": str, "usage": str,
     "flags": [{"flag": str, "default": str, "help": str}, ...], "examples": [str, ...]}.
    Looks `name` up in COMMANDS at call time; KeyError for an unknown name."""
    module, parser = _command_parser(name)
    return _help_data(name, module, parser)


def _add_globals(parser: _Parser) -> None:
    parser.add_argument(
        "--max-tokens",
        type=_budget,
        default=DEFAULT_MAX_TOKENS,
        metavar="N",
        help=f"output budget in tokens, {MIN_MAX_TOKENS}-{MAX_MAX_TOKENS}",
    )
    parser.add_argument("-h", "--help", action="store_true", help="show this help and exit")


def _budget(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = -1
    if not MIN_MAX_TOKENS <= value <= MAX_MAX_TOKENS:
        raise argparse.ArgumentTypeError(
            f"must be an integer from {MIN_MAX_TOKENS} to {MAX_MAX_TOKENS}, got {text!r}"
        )
    return value


def _wants_help(args: Sequence[str]) -> bool:
    before_separator = args[: args.index("--")] if "--" in args else args
    return "-h" in before_separator or "--help" in before_separator


def _command_help() -> list[str]:
    return [f"Valid commands: {', '.join(COMMANDS)}", f"Run `{BIN} --help` for what each one does"]


def _top_help() -> str:
    rows = [{"name": name, "summary": _summary(name)} for name in COMMANDS]
    return render_data(
        {
            "bin": BIN,
            "description": DESCRIPTION,
            "usage": f"{BIN} <command> [options]",
            "commands": rows,
            "help": [
                f"Run `{BIN} <command> --help` for one command's flags and examples",
                f"Run `{BIN} index <video>` to index a video first",
            ],
        }
    )


def _summary(name: str) -> str:
    try:
        return cast(_CommandModule, importlib.import_module(COMMANDS[name])).SUMMARY
    except Exception:
        return ""


def _help_data(name: str, module: _CommandModule, parser: _Parser) -> dict[str, Any]:
    actions = parser._actions  # pyright: ignore[reportPrivateUsage]
    usage = " ".join(parser.format_usage().removeprefix("usage:").split())
    flags: list[dict[str, str]] = []
    for action in actions:
        no_default = (
            action.nargs == 0 or action.default is None or action.default == argparse.SUPPRESS
        )
        default = "" if no_default else str(action.default)
        label = ", ".join(action.option_strings) or action.dest
        if action.option_strings and action.nargs != 0:
            label += f" {action.metavar or action.dest.upper()}"
        text = (action.help or "").replace("%(default)s", default)
        flags.append({"flag": label, "default": default, "help": text})
    epilog = [line.strip() for line in (parser.epilog or "").splitlines() if line.strip()]
    examples = [x for x in epilog if not x.endswith(":")]
    return {
        "command": name,
        "summary": module.SUMMARY,
        "usage": usage,
        "flags": flags,
        "examples": examples,
    }


def _write(text: str) -> None:
    stream = sys.stdout
    if isinstance(stream, io.TextIOWrapper):
        stream.reconfigure(encoding="utf-8", errors="replace")
    stream.write(text + "\n")
    stream.flush()
