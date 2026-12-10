"""The generated command reference: layout, escaping, `--check` and the committed pages."""

from pathlib import Path
from typing import Any

import pytest

from analyze_video_axi import cli, docgen
from analyze_video_axi.commands import COMMANDS

SITE = Path(__file__).resolve().parent.parent / "docs-site"


def _fake_help(name: str) -> dict[str, Any]:
    return {
        "command": name,
        "summary": "Find <job> & more",
        "usage": f"analyze-video-axi {name} [--in A|B] job",
        "flags": [
            {"flag": "--in A|B", "default": "", "help": "pick <one> | the other & `a|b`"},
            {"flag": "job", "default": "x", "help": "the <job> id"},
        ],
        "examples": [f"analyze-video-axi {name} <job>", f"analyze-video-axi {name} <job> --in a"],
    }


def test_keys_are_the_overview_plus_one_page_per_command() -> None:
    pages = docgen.build_pages()
    expected = ["reference/index.md"] + [
        f"reference/{'index-command' if name == 'index' else name}.md" for name in COMMANDS
    ]
    assert list(pages) == expected


def test_overview_lists_every_command_with_a_link_and_its_summary() -> None:
    overview = docgen.build_pages()["reference/index.md"]
    assert overview.startswith("# Command reference\n")
    for name in COMMANDS:
        page = "index-command" if name == "index" else name
        row = f"| [`{name}`]({page}.md) | "
        assert row in overview
    assert "`--max-tokens` and `--help` exist on every command." in overview


def test_pages_are_deterministic_lf_and_end_with_one_newline() -> None:
    first, second = docgen.build_pages(), docgen.build_pages()
    assert first == second
    for text in first.values():
        assert "\r" not in text
        assert text.endswith("-->\n")
        assert not text.endswith("\n\n")


def test_committed_pages_equal_the_generated_ones() -> None:
    pages = docgen.build_pages()
    stale = [
        key
        for key, text in pages.items()
        if not (SITE / key).is_file() or docgen._read(SITE / key) != text  # pyright: ignore[reportPrivateUsage]
    ]
    extra = sorted(
        f"reference/{path.name}"
        for path in (SITE / "reference").glob("*.md")
        if f"reference/{path.name}" not in pages
    )
    assert not stale and not extra, (
        f"reference pages out of date (missing or differing: {stale}, extra: {extra}); "
        f"regenerate with `{docgen.REGENERATE}`"
    )


def test_cells_escape_pipe_and_angle_brackets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docgen, "command_help", _fake_help)
    page = docgen.build_pages()["reference/home.md"]
    assert "Find &lt;job&gt; &amp; more\n" in page  # summary paragraph
    assert "| `--in A\\|B` |  | pick &lt;one&gt; \\| the other &amp; `a\\|b` |" in page
    assert "| `job` | `x` | the &lt;job&gt; id |" in page
    # the usage and the examples sit in code blocks, unescaped
    assert "analyze-video-axi home <job>\nanalyze-video-axi home <job> --in a\n" in page
    overview = docgen.build_pages()["reference/index.md"]
    assert "| Find &lt;job&gt; &amp; more |" in overview


def test_every_command_page_has_an_examples_section() -> None:
    pages = docgen.build_pages()
    for name in COMMANDS:
        page = pages[f"reference/{'index-command' if name == 'index' else name}.md"]
        assert "## Examples\n\n```text\nanalyze-video-axi" in page, name


def test_no_examples_section_for_a_command_without_examples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bare(name: str) -> dict[str, Any]:
        data = _fake_help(name)
        data["examples"] = []
        return data

    monkeypatch.setattr(docgen, "command_help", bare)
    assert "## Examples" not in docgen.build_pages()["reference/home.md"]
    monkeypatch.setattr(docgen, "command_help", _fake_help)
    assert "## Examples" in docgen.build_pages()["reference/home.md"]


def test_check_reports_a_differing_page_until_regenerated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert docgen.main(["--out", str(tmp_path)]) == 0
    assert docgen.main(["--check", "--out", str(tmp_path)]) == 0
    (tmp_path / "reference" / "search.md").write_bytes(b"# edited\n")
    (tmp_path / "reference" / "stale.md").write_bytes(b"# stale\n")
    (tmp_path / "reference" / "jobs.md").unlink()
    capsys.readouterr()
    assert docgen.main(["--check", "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "differs: reference/search.md" in out
    assert "extra: reference/stale.md" in out
    assert "missing: reference/jobs.md" in out
    assert (
        tmp_path / "reference" / "search.md"
    ).read_bytes() == b"# edited\n"  # check writes nothing
    assert docgen.main(["--out", str(tmp_path)]) == 0
    assert not (tmp_path / "reference" / "stale.md").exists()
    assert docgen.main(["--check", "--out", str(tmp_path)]) == 0


def test_written_files_have_lf_line_ends(tmp_path: Path) -> None:
    docgen.main(["--out", str(tmp_path)])
    for path in (tmp_path / "reference").glob("*.md"):
        assert b"\r" not in path.read_bytes()


def test_check_tolerates_crlf_from_a_windows_checkout(tmp_path: Path) -> None:
    docgen.main(["--out", str(tmp_path)])
    path = tmp_path / "reference" / "scene.md"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert docgen.main(["--check", "--out", str(tmp_path)]) == 0


def test_command_help_data_matches_the_help_output(capsys: pytest.CaptureFixture[str]) -> None:
    from analyze_video_axi.output import render_data

    assert cli.run(["scene", "--help"]) == 0
    assert capsys.readouterr().out == render_data(cli.command_help("scene")) + "\n"
    with pytest.raises(KeyError):
        cli.command_help("nope")
