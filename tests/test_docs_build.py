"""Docs-site build checks: a strict build in a temp copy, then a scan and the release audit.

Needs the site generator, so the module is skipped without the `docs` dependency group:
`uv run --group docs pytest tests/test_docs_build.py -rs`.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from test_docs_site import (
    ROOT,
    SITE_DIR,
    machine_terms,
    nav_paths,
    text_problems,
)

pytest.importorskip("zensical")

AUDIT_SCRIPTS = (
    ROOT / "scripts" / "audit_release.py",
    ROOT / ".claude" / "skills" / "public-release-split" / "scripts" / "audit_release.py",
)
BUILT_SUFFIXES = {".html", ".json", ".xml"}


def clean_env() -> dict[str, str]:
    """The environment without GIT_* variables, so a hook run cannot steer the temp repo."""
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def copy_site(dest: Path) -> Path:
    """`zensical.toml` and the site source, copied to `dest` (no build output, no cache)."""
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "zensical.toml", dest / "zensical.toml")
    shutil.copytree(ROOT / SITE_DIR, dest / SITE_DIR)
    return dest


def build(folder: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "zensical", "build", "--clean"],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=clean_env(),
    )


def page_output(page: str) -> str:
    """Where a navigation entry lands in `site/` (directory URLs)."""
    parts = page.removesuffix(".md").split("/")
    if parts[-1] == "index":
        return "/".join([*parts, ""]).removesuffix("/") + ".html"
    return "/".join(parts) + "/index.html"


@pytest.fixture(scope="module")
def built(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, subprocess.CompletedProcess[str]]:
    folder = copy_site(tmp_path_factory.mktemp("docs-build"))
    return folder, build(folder)


def test_strict_build_succeeds_with_a_page_per_navigation_entry(
    built: tuple[Path, subprocess.CompletedProcess[str]],
) -> None:
    folder, result = built
    assert result.returncode == 0, result.stdout + result.stderr
    assert (folder / "site" / "index.html").is_file()
    missing = [p for p in nav_paths(ROOT) if not (folder / "site" / page_output(p)).is_file()]
    assert not missing, f"no built page for: {missing}"


def test_built_output_holds_no_tooling_term_local_path_or_machine_name(
    built: tuple[Path, subprocess.CompletedProcess[str]],
) -> None:
    folder, result = built
    assert result.returncode == 0, result.stdout + result.stderr
    site = folder / "site"
    extra = machine_terms(ROOT)
    scanned = [p for p in sorted(site.rglob("*")) if p.suffix in BUILT_SUFFIXES]
    assert scanned, "the built site holds no HTML, JSON or XML file to scan"
    problems: list[str] = []
    for path in scanned:
        text = path.read_text(encoding="utf-8", errors="replace")
        problems += text_problems(path.relative_to(site).as_posix(), text, extra)
    assert not problems, "\n".join(problems)


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # Hooks are off for this throwaway repo only: the audit is the scan, a global hook must not
    # decide a test.
    no_hooks = repo.parent / "no-hooks"
    no_hooks.mkdir(exist_ok=True)
    git_exe = shutil.which("git") or "git"
    return subprocess.run(  # noqa: S603 - fixed argv, no shell
        [
            git_exe,
            "-c",
            f"core.hooksPath={no_hooks}",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=docs-test",
            "-c",
            "user.email=docs-test@example.com",
            *args,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=clean_env(),
    )


def test_release_audit_reports_no_error_on_source_and_built_site(
    built: tuple[Path, subprocess.CompletedProcess[str]], tmp_path: Path
) -> None:
    audit = next((s for s in AUDIT_SCRIPTS if s.is_file()), None)
    if audit is None:
        pytest.skip("the release audit script is not in this checkout")
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    folder, result = built
    assert result.returncode == 0, result.stdout + result.stderr

    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copy(folder / "zensical.toml", repo / "zensical.toml")
    shutil.copytree(folder / SITE_DIR, repo / SITE_DIR)
    shutil.copytree(folder / "site", repo / "site")
    for args in (("init", "-q"), ("add", "."), ("commit", "-q", "-m", "docs")):
        step = git(repo, *args)
        assert step.returncode == 0, f"git {' '.join(args)}: {step.stderr}"

    deny = [arg for term in machine_terms(ROOT) for arg in ("--deny", term)]
    audited = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, str(audit), "--ref", "HEAD", *deny],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=clean_env(),
    )
    assert audited.returncode == 0, audited.stdout + audited.stderr


def test_a_broken_link_fails_the_build(tmp_path: Path) -> None:
    folder = copy_site(tmp_path / "broken")
    index = folder / SITE_DIR / "index.md"
    index.write_text(index.read_text(encoding="utf-8") + "\n[gone](missing-page.md)\n")
    result = build(folder)
    assert result.returncode != 0, "a missing link target must fail the strict build"
    output = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout + result.stderr)
    assert "index.md" in output
    assert "missing-page.md" in output
