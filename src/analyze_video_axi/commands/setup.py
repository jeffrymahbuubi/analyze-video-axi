"""`setup`: opt-in SessionStart hooks (Claude Code, Codex) and the bundled Agent Skill.

Writes only where the user points it: project scope (the current directory) by default, the user's
home with `--scope user`. It never edits `~/.codex/config.toml`; it prints what to add instead.
"""

import argparse
import sys
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

from analyze_video_axi import hooks
from analyze_video_axi.contracts import CliError, Payload

SUMMARY = "Install the SessionStart hook (Claude Code, Codex) and the bundled Agent Skill"

AGENTS = ("claude", "codex")
SKILL_NAME = "analyze-video-axi"
CODEX_NOTE = (
    "Codex also needs `[features]` with `hooks = true` in ~/.codex/config.toml; "
    "setup does not edit that file, add it yourself"
)


_EXAMPLES = """\
examples:
  analyze-video-axi setup --agent claude
  analyze-video-axi setup --skill
  analyze-video-axi setup --agent claude,codex --scope user
"""


def configure(parser: argparse.ArgumentParser) -> None:
    parser.epilog = _EXAMPLES
    parser.add_argument(
        "--agent",
        action="append",
        metavar="NAMES",
        help="Install the SessionStart hook for: claude, codex (comma separated or repeated)",
    )
    parser.add_argument(
        "--scope",
        choices=("project", "user"),
        default="project",
        help="project = current directory, user = your home directory",
    )
    parser.add_argument(
        "--skill", action="store_true", help="Copy the bundled Agent Skill into the skills folder"
    )
    parser.add_argument(
        "--skill-dir",
        metavar="DIR",
        help="Skills folder (default: .claude/skills in the scope's root)",
    )


def _agents(raw: list[str] | None) -> list[str]:
    names: list[str] = []
    for item in raw or []:
        for name in item.split(","):
            name = name.strip().lower()
            if not name:
                continue
            if name == "opencode":
                raise CliError(
                    "opencode is not supported yet",
                    help=["Run `analyze-video-axi setup --agent claude,codex` or `setup --skill`"],
                    code=2,
                )
            if name not in AGENTS:
                raise CliError(
                    f"unknown agent {name!r}; valid: {', '.join(AGENTS)}",
                    help=["Run `analyze-video-axi setup --agent claude,codex`"],
                    code=2,
                )
            if name not in names:
                names.append(name)
    return names


def _settings_path(agent: str, root: Path) -> Path:
    if agent == "claude":
        return root / ".claude" / "settings.json"
    return root / ".codex" / "hooks.json"


def _install_hook(agent: str, root: Path, command: str) -> dict[str, str]:
    path = _settings_path(agent, root)
    settings = hooks.read_settings(path)
    updated, changed = hooks.update_session_start(settings, command)
    if not changed:
        action = "already installed"
    else:
        hooks.write_settings(path, updated)
        action = "updated" if hooks.has_our_hook(settings) else "installed"
    return {"target": f"{agent} hook", "path": str(path), "action": action}


def _walk(node: Traversable, prefix: str = "") -> list[tuple[str, bytes]]:
    found: list[tuple[str, bytes]] = []
    for child in sorted(node.iterdir(), key=lambda c: c.name):
        rel = f"{prefix}{child.name}"
        if child.is_dir():
            found += _walk(child, rel + "/")
        elif child.name.endswith(".md"):
            found.append((rel, child.read_bytes()))
    return found


def bundled_skill() -> list[tuple[str, bytes]]:
    """The skill files as `(relative path, bytes)`, read from the installed package."""
    return _walk(files("analyze_video_axi") / "skill")


def _install_skill(skill_dir: Path) -> dict[str, str]:
    target = skill_dir / SKILL_NAME
    changed = created = False
    for rel, blob in bundled_skill():
        dest = target / rel
        if dest.exists():
            if dest.read_bytes() == blob:
                continue
            changed = True
        else:
            created = True
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
    action = "already installed"
    if created or changed:
        action = "installed" if created and not changed else "updated"
    return {"target": "skill", "path": str(target), "action": action}


def run(args: argparse.Namespace) -> Payload:
    agents = _agents(args.agent)
    if not agents and not args.skill:
        raise CliError(
            "setup needs --agent <claude,codex> or --skill",
            help=[
                "Run `analyze-video-axi setup --agent claude` to add the SessionStart hook",
                "Run `analyze-video-axi setup --skill` to install the Agent Skill instead",
            ],
            code=2,
        )
    root = Path.home() if args.scope == "user" else Path.cwd()
    rows: list[dict[str, str]] = []
    help_lines: list[str] = []
    if agents:
        command = hooks.hook_command(sys.argv[0])
        for agent in agents:
            rows.append(_install_hook(agent, root, command))
        if "codex" in agents:
            help_lines.append(CODEX_NOTE)
    if args.skill:
        skill_dir = Path(args.skill_dir) if args.skill_dir else root / ".claude" / "skills"
        rows.append(_install_skill(skill_dir))
        help_lines.append("Run `analyze-video-axi export <job> --out <dir>` after indexing a video")
    data: dict[str, Any] = {"scope": args.scope, "changes": rows}
    return Payload(data=data, rows_key="changes", total=len(rows), help=help_lines)
