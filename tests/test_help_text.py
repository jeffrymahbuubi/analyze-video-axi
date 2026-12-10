"""Help data of every command: defaults said once, real examples that parse."""

import re
import shlex
from typing import Any, cast

import pytest

from analyze_video_axi import cli
from analyze_video_axi.commands import COMMANDS
from analyze_video_axi.output import BIN

NAMES = list(COMMANDS)


def _flags(name: str) -> dict[str, dict[str, str]]:
    data = cli.command_help(name)
    return {row["flag"]: row for row in cast(list[dict[str, str]], data["flags"])}


def _examples(name: str) -> list[str]:
    return cast(list[str], cli.command_help(name)["examples"])


@pytest.mark.parametrize("name", NAMES)
def test_help_text_does_not_repeat_the_default_column(name: str) -> None:
    for flag, row in _flags(name).items():
        if row["default"]:
            assert not re.search(r"\bdefault\b", row["help"], re.IGNORECASE), (
                f"{name} {flag}: help text says the default that the default column shows"
            )


@pytest.mark.parametrize("name", NAMES)
def test_offset_shows_zero(name: str) -> None:
    for flag, row in _flags(name).items():
        if flag.startswith("--offset"):
            assert row["default"] == "0", f"{name} {flag}"


def test_switches_have_an_empty_default() -> None:
    flags = _flags("index")
    assert flags["--no-skip-dead-air"]["default"] == ""
    assert flags["--force"]["default"] == ""
    assert flags["--max-frames MAX_FRAMES"]["default"] == "900"
    assert flags["--max-frames MAX_FRAMES"]["help"] == "keyframe budget"


@pytest.mark.parametrize("name", NAMES)
def test_every_command_has_one_to_three_real_examples(name: str) -> None:
    data: dict[str, Any] = cli.command_help(name)
    examples = _examples(name)
    assert 1 <= len(examples) <= 3
    for example in examples:
        assert example.startswith(BIN)
        assert example != data["usage"]
        assert "[" not in example


@pytest.mark.parametrize("name", NAMES)
def test_every_example_is_accepted_by_its_parser(name: str) -> None:
    for example in _examples(name):
        words = shlex.split(example.replace("<job>", "abcd"))
        assert words[0] == BIN
        if len(words) == 1:
            assert name == "home"  # a bare `analyze-video-axi` is the home view
            command, rest = "home", []
        else:
            command, rest = words[1], words[2:]
            assert command == name, example
        _, parser = cli._command_parser(command)  # pyright: ignore[reportPrivateUsage]
        parser.parse_strict(rest)
