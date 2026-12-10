"""The CLI front end: parsing, dispatch, error rendering and the version fast path."""

import argparse
import importlib.metadata
import subprocess
import sys
import types
from typing import Any, cast

import pytest
import toon_format

from analyze_video_axi import _version, cli
from analyze_video_axi.commands import COMMANDS
from analyze_video_axi.contracts import CliError, Payload

JOB = "3fa9c1d2e4b5a6f7"
ROWS = [{"n": n, "title": f"Scene {n} " + "topic " * 12} for n in range(1, 63)]


class _Stub(types.ModuleType):
    """A command module: lists scenes, fails on demand, counts its `run` calls."""

    SUMMARY = "List the scenes of a job"

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.calls: list[argparse.Namespace] = []

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.epilog = (
            "Examples:\n  analyze-video-axi stub <job> --limit 10\n  analyze-video-axi stub <job>"
        )
        parser.add_argument("job", help="job id")
        parser.add_argument(
            "--limit", type=int, default=50, help="rows to show (default: %(default)s)"
        )
        parser.add_argument("--offset", type=int, default=0, help="rows to skip")
        parser.add_argument("--fail", choices=["job", "boom"], default=None, help="test hook")
        parser.add_argument("--loud", action="store_true", help="a switch that turns something on")
        parser.add_argument(
            "--no-cache", dest="cache", action="store_false", help="a switch that turns it off"
        )

    def run(self, args: argparse.Namespace) -> Payload:
        self.calls.append(args)
        if args.fail == "job":
            raise CliError(
                f"no job id starts with {args.job}",
                help=["Run `analyze-video-axi jobs` to list indexed videos"],
            )
        if args.fail == "boom":
            raise ValueError("secret\ninternal detail")
        rows = ROWS[args.offset : args.offset + args.limit]
        return Payload(
            data={"job": args.job, "scenes": rows},
            rows_key="scenes",
            total=len(ROWS),
            offset=args.offset,
            exit_code=3 if args.job == "three" else 0,
        )


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> _Stub:
    module = _Stub("stub_cmd")
    monkeypatch.setitem(sys.modules, "stub_cmd", module)
    monkeypatch.setitem(COMMANDS, "stub", "stub_cmd")
    return module


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, Any], str]:
    code = cli.run(list(argv))
    out = capsys.readouterr().out
    return code, cast(dict[str, Any], toon_format.loads(out)), out


def test_result_is_valid_toon_on_stdout(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, out = _run(capsys, "stub", JOB, "--limit", "10", "--offset", "10")
    assert code == 0
    assert decoded["count"] == "10 of 62 total"
    assert [row["n"] for row in decoded["scenes"]] == list(range(11, 21))
    assert out.endswith("\n")
    assert len(stub.calls) == 1


def test_payload_exit_code_is_returned(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(capsys, "stub", "three")[0] == 3


def test_misspelled_flag(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, out = _run(capsys, "stub", JOB, "--limt", "5")
    assert code == 2
    assert decoded["error"] == "unknown flag --limt for stub"
    assert "--limit" in decoded["help"][0]
    assert "--max-tokens" in decoded["help"][0]
    assert stub.calls == []  # nothing ran, so no job file was read
    assert "Traceback" not in out


def test_unknown_flag_with_equals_value(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, _ = _run(capsys, "stub", JOB, "--limt=5")
    assert (code, decoded["error"]) == (2, "unknown flag --limt for stub")


def test_flags_are_not_abbreviated(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, _ = _run(capsys, "stub", JOB, "--lim", "5")
    assert (code, decoded["error"]) == (2, "unknown flag --lim for stub")
    assert stub.calls == []


def test_extra_argument(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, _ = _run(capsys, "stub", JOB, "surplus")
    assert (code, decoded["error"]) == (2, "unexpected argument surplus for stub")
    assert stub.calls == []


def test_missing_argument(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, _ = _run(capsys, "stub")
    assert code == 2
    assert "job" in decoded["error"]
    assert "--limit" in decoded["help"][0]


def test_bad_flag_value(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, _ = _run(capsys, "stub", JOB, "--limit", "many")
    assert code == 2
    assert "--limit" in decoded["error"]


def test_unknown_command(capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, _ = _run(capsys, "nosuch")
    assert code == 2
    assert decoded["error"] == "unknown command nosuch"
    assert "scenes" in decoded["help"][0]
    assert "transcript" in decoded["help"][0]


def test_unknown_top_level_flag(capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, _ = _run(capsys, "--nosuch")
    assert (code, decoded["error"]) == (2, "unknown flag --nosuch")


@pytest.mark.parametrize("value", ["100", "499", "20001", "0", "-5", "lots", "4000.5"])
def test_budget_out_of_range(stub: _Stub, capsys: pytest.CaptureFixture[str], value: str) -> None:
    code, decoded, _ = _run(capsys, "stub", JOB, "--max-tokens", value)
    assert code == 2
    assert "--max-tokens" in decoded["error"]
    assert "500" in decoded["error"] and "20000" in decoded["error"]
    assert stub.calls == []


@pytest.mark.parametrize("value", ["500", "4000", "20000"])
def test_budget_in_range(stub: _Stub, capsys: pytest.CaptureFixture[str], value: str) -> None:
    code, _, _ = _run(capsys, "stub", JOB, "--max-tokens", value)
    assert code == 0
    assert stub.calls[0].max_tokens == int(value)


def test_default_budget_applies(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    _run(capsys, "stub", JOB)
    assert stub.calls[0].max_tokens == 4000


def test_budget_shortens_the_rows(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, out = _run(capsys, "stub", JOB, "--limit", "62", "--max-tokens", "500")
    assert code == 0
    shown = len(decoded["scenes"])
    assert 0 < shown < 62
    assert len(out) / 4 <= 500
    assert f"--offset {shown}" in decoded["help"][0]


def test_subcommand_help(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, _ = _run(capsys, "stub", "--help")
    assert code == 0
    assert decoded["command"] == "stub"
    assert decoded["summary"] == "List the scenes of a job"
    flags = {row["flag"]: row for row in decoded["flags"]}
    assert set(flags) == {
        "job",
        "--limit LIMIT",
        "--offset OFFSET",
        "--fail FAIL",
        "--loud",
        "--no-cache",
        "--max-tokens N",
        "-h, --help",
    }
    assert flags["--limit LIMIT"]["default"] == "50"
    assert flags["--limit LIMIT"]["help"] == "rows to show (default: 50)"
    assert flags["--max-tokens N"]["default"] == "4000"
    assert flags["--max-tokens N"]["help"] == "output budget in tokens, 500-20000"
    assert decoded["examples"] == [
        "analyze-video-axi stub <job> --limit 10",
        "analyze-video-axi stub <job>",
    ]
    assert stub.calls == []


def test_default_column_follows_the_flag_kind(
    stub: _Stub, capsys: pytest.CaptureFixture[str]
) -> None:
    _, decoded, _ = _run(capsys, "stub", "--help")
    flags = {row["flag"]: row for row in decoded["flags"]}
    assert flags["--loud"]["default"] == ""  # store_true
    assert flags["--no-cache"]["default"] == ""  # store_false: its stored default True is no value
    assert flags["-h, --help"]["default"] == ""
    assert flags["--fail FAIL"]["default"] == ""  # default None
    assert flags["--offset OFFSET"]["default"] == "0"  # a default of 0 is shown
    assert flags["--limit LIMIT"]["default"] == "50"
    assert flags["--limit LIMIT"]["help"] == "rows to show (default: 50)"  # %(default)s still fills


def test_help_does_not_need_the_required_arguments(
    stub: _Stub, capsys: pytest.CaptureFixture[str]
) -> None:
    for flag in ("-h", "--help"):
        assert _run(capsys, "stub", flag)[0] == 0


def test_top_level_help_lists_commands(stub: _Stub, capsys: pytest.CaptureFixture[str]) -> None:
    code, decoded, _ = _run(capsys, "--help")
    assert code == 0
    names = [row["name"] for row in decoded["commands"]]
    assert names == list(COMMANDS)
    stub_row = next(row for row in decoded["commands"] if row["name"] == "stub")
    assert stub_row["summary"] == "List the scenes of a job"


def test_unknown_job_is_rendered_as_error_and_help(
    stub: _Stub, capsys: pytest.CaptureFixture[str]
) -> None:
    code, decoded, _ = _run(capsys, "stub", "deadbeef", "--fail", "job")
    assert code == 1
    assert decoded == {
        "error": "no job id starts with deadbeef",
        "help": ["Run `analyze-video-axi jobs` to list indexed videos"],
    }


def test_unexpected_exception_is_one_line_without_traceback(
    stub: _Stub, capsys: pytest.CaptureFixture[str]
) -> None:
    code, decoded, out = _run(capsys, "stub", JOB, "--fail", "boom")
    assert code == 1
    assert decoded["error"] == "ValueError: secret internal detail"
    assert decoded["help"]
    assert "Traceback" not in out
    assert "\n  File" not in out


def test_traceback_goes_to_stderr_in_debug_mode(
    stub: _Stub, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANALYZE_VIDEO_AXI_DEBUG", "1")
    assert cli.run(["stub", JOB, "--fail", "boom"]) == 1
    captured = capsys.readouterr()
    assert "Traceback" not in captured.out
    assert "Traceback" in captured.err


def test_no_arguments_runs_home(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = types.ModuleType("stub_home")

    def configure(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--here", action="store_true")

    def run(args: argparse.Namespace) -> Payload:
        return Payload(data={"bin": "~/analyze-video-axi", "here": args.here})

    home.SUMMARY = "Home view"  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue]
    home.configure = configure  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue]
    home.run = run  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, "stub_home", home)
    monkeypatch.setitem(COMMANDS, "home", "stub_home")
    code, decoded, _ = _run(capsys)
    assert code == 0
    assert decoded == {"bin": "~/analyze-video-axi", "here": False}


def test_empty_payload_prints_nothing(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def empty(_args: argparse.Namespace) -> Payload:
        return Payload(data={})

    monkeypatch.setattr(stub, "run", empty)
    assert cli.run(["stub", JOB]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("flag", ["-v", "-V", "--version"])
def test_version_flags_print_the_bare_version(
    capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    assert cli.run([flag]) == 0
    assert capsys.readouterr().out == f"{_version.__version__}\n"


def test_version_probe_does_not_import_model_libraries() -> None:
    code = (
        "import sys\n"
        "from analyze_video_axi import main\n"
        "sys.argv = ['analyze-video-axi', '--version']\n"
        "main()\n"
        "bad = [m for m in ('torch', 'transformers') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == _version.__version__


def test_lookup_path_does_not_import_model_libraries() -> None:
    code = (
        "import sys\n"
        "from analyze_video_axi import cli\n"
        "cli.run(['nosuch'])\n"
        "bad = [m for m in ('torch', 'transformers') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert toon_format.loads(result.stdout)["error"] == "unknown command nosuch"


def test_version_constant_matches_package_metadata() -> None:
    assert _version.__version__ == importlib.metadata.version("analyze-video-axi")
