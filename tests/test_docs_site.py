"""Docs-site checks that need no site generator: navigation, links, content rules, workflow.

The helpers take a root folder (the one that holds `zensical.toml` and the site folder), so the
same code runs on the real tree and on small trees built in `tmp_path`.
`tests/test_docs_build.py` reuses the constants and the text scan.
"""

import contextlib
import getpass
import re
import socket
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = "docs-site"
FORBIDDEN_TERMS = (
    "CLAUDE.md",
    "AGENTS.md",
    "openspec",
    "docs/handoff",
    "docs/decisions",
    "docs/plans",
    "docs/diagrams",
    "resources/",
    "hf-safe-get",
    "sonnet-implementer",
    "fable-planner",
)  # matched case-insensitively, except the two file names below
# `guide/agents.md` is a legitimate page: only the upper-case tooling files are forbidden.
CASE_SENSITIVE_TERMS = ("CLAUDE.md", "AGENTS.md")
WORKFLOW = ROOT / ".github" / "workflows" / "docs.yml"

# The release audit's own rule: a home-folder path whose name is not a placeholder.
LOCAL_PATH = re.compile(  # scan:allow (the detection pattern itself)
    r"(?<![A-Za-z])[A-Za-z]:[\\/]+(?:Users|home|Documents and Settings)[\\/]+([A-Za-z0-9._-]+)"
    r"|/(?:home|Users)/([A-Za-z0-9._-]+)"
)
PLACEHOLDERS = {
    "someone",
    "user",
    "username",
    "you",
    "me",
    "example",
    "name",
    "runner",
    "public",
    "shared",
    "default",
    "x",
    "foo",
}

FENCE = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.DOTALL | re.MULTILINE)
INLINE_CODE = re.compile(r"`[^`\n]*`")
INLINE_TARGET = re.compile(r"\]\(\s*<?([^)\s>]+)")
REFERENCE_TARGET = re.compile(r"^ {0,3}\[[^\]]+\]:\s*<?([^\s>]+)", re.MULTILINE)
HTML_TARGET = re.compile(r"""\b(?:src|href)=["']([^"']+)["']""")
SCHEME = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:|//)")


# --- navigation ---------------------------------------------------------------------------


def load_config(root: Path) -> dict[str, Any]:
    with (root / "zensical.toml").open("rb") as handle:
        return tomllib.load(handle)


def site_root(root: Path) -> Path:
    """The docs folder named by the config (`docs_dir`), `docs-site` when it names none."""
    project: dict[str, Any] = load_config(root).get("project", {})
    return root / str(project.get("docs_dir", SITE_DIR))


def flatten_nav(entries: Any) -> list[str]:
    """Every page path of a Zensical `nav` value (paths, `{title = path}` and nested lists)."""
    if isinstance(entries, str):
        return [entries]
    if isinstance(entries, dict):
        pages: list[str] = []
        for value in entries.values():  # pyright: ignore[reportUnknownVariableType]
            pages.extend(flatten_nav(value))
        return pages
    if isinstance(entries, list):
        pages = []
        for item in entries:  # pyright: ignore[reportUnknownVariableType]
            pages.extend(flatten_nav(item))
        return pages
    return []


def nav_paths(root: Path) -> list[str]:
    project: dict[str, Any] = load_config(root).get("project", {})
    return flatten_nav(project.get("nav", []))


def markdown_files(site: Path) -> list[str]:
    """Markdown files under the site folder, as POSIX paths relative to it."""
    return sorted(path.relative_to(site).as_posix() for path in site.rglob("*.md"))


def navigation_problems(root: Path) -> list[str]:
    site = site_root(root)
    nav = nav_paths(root)
    files = markdown_files(site)
    problems = [f"navigation names a missing page: {page}" for page in nav if page not in files]
    problems += [f"page is not in the navigation: {page}" for page in files if page not in nav]
    problems += [
        f"page is listed twice in the navigation: {p}" for p in sorted(set(nav)) if nav.count(p) > 1
    ]
    return problems


# --- links and images ---------------------------------------------------------------------


def link_targets(text: str) -> list[str]:
    """Link and image targets of a Markdown page, code spans and fenced code left out."""
    text = INLINE_CODE.sub("", FENCE.sub("", text))
    return INLINE_TARGET.findall(text) + REFERENCE_TARGET.findall(text) + HTML_TARGET.findall(text)


def link_problems(root: Path) -> list[str]:
    site = site_root(root).resolve()
    problems: list[str] = []
    for name in markdown_files(site):
        page = site / name
        for target in link_targets(page.read_text(encoding="utf-8")):
            if target.startswith("#") or SCHEME.match(target):
                continue
            path_part = unquote(re.split(r"[#?]", target, maxsplit=1)[0])
            if not path_part:
                continue
            if path_part.startswith("/"):
                problems.append(f"{name}: absolute link {target}")
                continue
            resolved = (page.parent / path_part).resolve()
            if not resolved.is_relative_to(site):
                problems.append(f"{name}: link leaves the site folder: {target}")
            elif not resolved.is_file():
                problems.append(f"{name}: link target does not exist: {target}")
    return problems


# --- content rules ------------------------------------------------------------------------


def machine_terms(root: Path | None = None) -> list[str]:
    """The OS user and the host name of this machine, read at run time, never written down.

    A name of fewer than 4 characters, or one of the audit's placeholders, is not used. A name
    that the config publishes on purpose (inside `site_url` or `repo_url` of `root`) is not used
    either: it cannot be told apart from the address of the site.
    """
    raw: list[str] = []
    with contextlib.suppress(KeyError, OSError):
        raw.append(getpass.getuser())
    host = socket.gethostname()
    raw += [host, host.split(".")[0]]
    published = ""
    if root is not None:
        project: dict[str, Any] = load_config(root).get("project", {})
        published = f"{project.get('site_url', '')} {project.get('repo_url', '')}".lower()
    terms: list[str] = []
    for term in raw:
        lowered = term.lower()
        usable = len(term) >= 4 and lowered not in PLACEHOLDERS and lowered not in published
        if usable and lowered not in terms:
            terms.append(lowered)
    return terms


def text_problems(name: str, text: str, extra_terms: tuple[str, ...] | list[str] = ()) -> list[str]:
    """Forbidden terms, local paths and extra denied terms in one text, one line per hit."""
    problems: list[str] = []
    lowered = text.lower()
    for term in (*FORBIDDEN_TERMS, *extra_terms):
        found = term in text if term in CASE_SENSITIVE_TERMS else term.lower() in lowered
        if found:
            problems.append(f"{name}: forbidden term {term!r}")
    for match in LOCAL_PATH.finditer(text):
        owner = (match.group(1) or match.group(2)).lower()
        if owner not in PLACEHOLDERS:
            problems.append(f"{name}: local absolute path {match.group(0)!r}")
    return problems


def content_problems(root: Path) -> list[str]:
    site = site_root(root)
    extra = machine_terms(root)
    problems: list[str] = []
    for name in markdown_files(site):
        text = (site / name).read_text(encoding="utf-8")
        problems += text_problems(f"{site.name}/{name}", text, extra)
    config = (root / "zensical.toml").read_text(encoding="utf-8")
    return problems + text_problems("zensical.toml", config, extra)


# --- helpers for the workflow tests -------------------------------------------------------


def docs_group_pin(root: Path) -> str:
    """The version of `zensical` pinned in the `docs` dependency group of pyproject.toml."""
    with (root / "pyproject.toml").open("rb") as handle:
        data: dict[str, Any] = tomllib.load(handle)
    group: list[Any] = data.get("dependency-groups", {}).get("docs", [])
    for requirement in group:
        found = re.fullmatch(r"zensical==(\S+)", str(requirement).strip())
        if found:
            return found.group(1)
    return ""


def workflow_pin(text: str) -> list[str]:
    return re.findall(r"zensical==([^\s\"']+)", text)


def workflow_permissions(text: str) -> dict[str, str]:
    """The `key: value` lines of the top-level `permissions:` block."""
    found: dict[str, str] = {}
    inside = False
    for line in text.splitlines():
        if re.match(r"^permissions:\s*$", line):
            inside = True
        elif inside and re.match(r"^\s+\S", line):
            key, _, value = line.strip().partition(":")
            found[key.strip()] = value.strip()
        elif inside and line.strip():
            break
    return found


# --- the real tree ------------------------------------------------------------------------


def test_navigation_equals_the_files() -> None:
    problems = navigation_problems(ROOT)
    assert not problems, "\n".join(problems)


def test_every_relative_link_and_image_resolves() -> None:
    problems = link_problems(ROOT)
    assert not problems, "\n".join(problems)


def test_no_tooling_term_or_local_path_in_the_source() -> None:
    problems = content_problems(ROOT)
    assert not problems, "\n".join(problems)


def test_strict_mode_is_on() -> None:
    assert load_config(ROOT)["project"].get("strict") is True


def test_workflow_pin_equals_the_project_pin() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    pin = docs_group_pin(ROOT)
    assert pin, "pyproject.toml has no `zensical==X` in the docs dependency group"
    assert workflow_pin(text) == [pin], (
        f"{WORKFLOW.name} installs {workflow_pin(text)}, pyproject.toml pins {pin}"
    )


def test_workflow_keeps_its_gate_permissions_and_no_secret() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "if: ${{ !github.event.repository.private }}" in text
    assert workflow_permissions(text) == {
        "contents": "read",
        "pages": "write",
        "id-token": "write",
    }
    assert "secrets." not in text


# --- fixture trees: each check fails on a bad tree ----------------------------------------


def make_site(root: Path, pages: dict[str, str], nav: list[str] | None = None) -> Path:
    """A minimal site under `root`: `zensical.toml` plus the given pages."""
    for name, text in pages.items():
        page = root / SITE_DIR / name
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(text, encoding="utf-8")
    listed = ", ".join(f'"{name}"' for name in (pages if nav is None else nav))
    (root / "zensical.toml").write_text(
        f'[project]\ndocs_dir = "{SITE_DIR}"\nnav = [{listed}]\n', encoding="utf-8"
    )
    return root


def test_fixture_clean_tree_has_no_problems(tmp_path: Path) -> None:
    make_site(
        tmp_path,
        {
            "index.md": "# Home\n\n[Next](sub/page.md#part), [web](https://example.com/a.md)\n",
            "sub/page.md": (
                "# Page\n\n[Home](../index.md) and [here](#top)\n\n```\n[x](gone.md)\n```\n"
            ),
        },
    )
    assert navigation_problems(tmp_path) == []
    assert link_problems(tmp_path) == []
    assert content_problems(tmp_path) == []


def test_fixture_missing_link_target_is_reported(tmp_path: Path) -> None:
    make_site(tmp_path, {"index.md": "# Home\n\n[gone](missing.md) and ![pic](assets/none.png)\n"})
    problems = link_problems(tmp_path)
    assert any("index.md" in p and "missing.md" in p for p in problems)
    assert any("assets/none.png" in p for p in problems)


def test_fixture_link_leaving_the_site_folder_is_reported(tmp_path: Path) -> None:
    (tmp_path / "outside.md").write_text("# Outside\n", encoding="utf-8")
    make_site(tmp_path, {"index.md": "# Home\n\n[out](../outside.md) [abs](/index.md)\n"})
    problems = link_problems(tmp_path)
    assert any("leaves the site folder" in p for p in problems)
    assert any("absolute link" in p for p in problems)


def test_fixture_page_missing_from_navigation_is_reported(tmp_path: Path) -> None:
    make_site(tmp_path, {"index.md": "# Home\n", "orphan.md": "# Orphan\n"}, nav=["index.md"])
    assert navigation_problems(tmp_path) == ["page is not in the navigation: orphan.md"]


def test_fixture_navigation_entry_without_a_file_is_reported(tmp_path: Path) -> None:
    make_site(tmp_path, {"index.md": "# Home\n"}, nav=["index.md", "ghost.md"])
    assert navigation_problems(tmp_path) == ["navigation names a missing page: ghost.md"]


def test_fixture_nested_navigation_is_flattened(tmp_path: Path) -> None:
    make_site(tmp_path, {"index.md": "# Home\n", "a/b.md": "# B\n"})
    (tmp_path / "zensical.toml").write_text(
        '[project]\nnav = [{ "Home" = "index.md" }, { "Group" = [{ "B" = "a/b.md" }] }]\n',
        encoding="utf-8",
    )
    assert nav_paths(tmp_path) == ["index.md", "a/b.md"]
    assert navigation_problems(tmp_path) == []


def test_fixture_forbidden_term_is_reported(tmp_path: Path) -> None:
    make_site(tmp_path, {"index.md": "# Home\n\nSee the OpenSpec change.\n"})
    problems = content_problems(tmp_path)
    assert any("index.md" in p and "openspec" in p for p in problems)


def test_fixture_local_path_is_reported(tmp_path: Path) -> None:
    windows = "C:" + "\\Users\\" + "alice" + "\\video"
    posix = "/ho" + "me/" + "bob" + "/video"
    make_site(tmp_path, {"index.md": f"# Home\n\n{windows} and {posix}\n"})
    problems = content_problems(tmp_path)
    assert any("alice" in p for p in problems)
    assert any("bob" in p for p in problems)


def test_fixture_placeholder_path_is_allowed(tmp_path: Path) -> None:
    placeholder = "/ho" + "me/" + "you" + "/videos"
    make_site(tmp_path, {"index.md": f"# Home\n\n{placeholder}\n"})
    assert content_problems(tmp_path) == []


def test_fixture_machine_terms_are_denied(tmp_path: Path) -> None:
    make_site(tmp_path, {"index.md": "# Home\n"})
    terms = machine_terms(tmp_path)
    if not terms:
        return
    make_site(tmp_path, {"index.md": f"# Home\n\nbuilt on {terms[0]}\n"})
    assert any(terms[0] in p for p in content_problems(tmp_path))


def test_machine_terms_skip_short_names_and_placeholders() -> None:
    assert all(len(term) >= 4 and term not in PLACEHOLDERS for term in machine_terms(ROOT))


def test_machine_terms_skip_a_name_the_config_publishes(tmp_path: Path) -> None:
    make_site(tmp_path, {"index.md": "# Home\n"})
    plain = machine_terms(tmp_path)
    if not plain:
        return
    (tmp_path / "zensical.toml").write_text(
        f'[project]\nsite_url = "https://{plain[0]}.github.io/x/"\nnav = ["index.md"]\n',
        encoding="utf-8",
    )
    assert plain[0] not in machine_terms(tmp_path)


def test_file_name_terms_are_case_sensitive() -> None:
    link = 'see [agents](guide/agents.md) and <a href="guide/agents/">x</a>'
    assert text_problems("p.md", link) == []
    assert text_problems("p.md", "read AGENTS.md first") == ["p.md: forbidden term 'AGENTS.md'"]
    assert text_problems("p.md", "read CLAUDE.md first") == ["p.md: forbidden term 'CLAUDE.md'"]


def test_fixture_workflow_pin_and_permission_parsing() -> None:
    text = "permissions:\n  contents: read\n  pages: write\nconcurrency:\n  group: x\n"
    assert workflow_permissions(text) == {"contents": "read", "pages": "write"}
    assert workflow_pin("- run: pip install zensical==1.2.3\n- run: zensical build") == ["1.2.3"]
