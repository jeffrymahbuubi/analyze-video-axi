"""README links must resolve in the release tree (docs-site spec)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEV_ONLY = ("docs/", "openspec/", "resources/", "references/", ".claude/", ".agents/")
LINK = re.compile(r"\]\(([^)\s]+)\)")


def broken_links(text: str, root: Path) -> list[str]:
    """Return the relative links in Markdown text that are dev-only or name no file."""
    problems: list[str] = []
    for target in LINK.findall(text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path = target.split("#", 1)[0]
        if path.startswith(DEV_ONLY):
            problems.append(f"{target}: dev-only folder, not in the release")
        elif not (root / path).exists():
            problems.append(f"{target}: no such file")
    return problems


def test_readme_links_resolve() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert broken_links(text, ROOT) == []


def test_broken_links_flags_dev_only_and_missing(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.png").write_bytes(b"")
    (tmp_path / "ok.png").write_bytes(b"")
    text = (
        "![a](docs/a.png) ![b](missing.png) ![c](ok.png) "
        "[d](https://example.com/x) [e](#top) [f](ok.png#part)"
    )
    assert broken_links(text, tmp_path) == [
        "docs/a.png: dev-only folder, not in the release",
        "missing.png: no such file",
    ]
