"""SessionStart hook configuration for Claude Code and Codex (same JSON shape for both).

Pure functions on plain dicts plus small file helpers. Nothing here runs at import time and nothing
touches a file unless a caller asks.
"""

import copy
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from analyze_video_axi.contracts import CliError

PROG = "analyze-video-axi"
HOOK_ARGS = "home --here --quiet-empty"
HOOK_TIMEOUT = 10

Which = Callable[[str], str | None]


def hook_command(argv0: str, which: Which | None = None) -> str:
    """The command string of the hook.

    The bare program name when it resolves, on PATH, to the running executable (`argv0`); otherwise
    the absolute path of the running executable, quoted when it holds spaces.
    """
    exe = Path(argv0).resolve()
    if exe.suffix == ".py":  # `python -m analyze_video_axi` or a script run: no console script
        return f"{_quote(sys.executable)} {_quote(str(exe))} {HOOK_ARGS}"
    found = (which or shutil.which)(PROG)
    if found:
        resolved = Path(found).resolve()
        if resolved == exe or resolved == exe.with_suffix(resolved.suffix):
            return f"{PROG} {HOOK_ARGS}"
    return f"{_quote(str(exe))} {HOOK_ARGS}"


def _quote(path: str) -> str:
    return f'"{path}"' if " " in path else path


def is_our_hook(command: str) -> bool:
    return command.strip().endswith(HOOK_ARGS)


def has_our_hook(settings: dict[str, Any]) -> bool:
    """True when `settings` already holds a SessionStart hook of ours."""
    hooks = settings.get("hooks")
    if not isinstance(hooks, dict):
        return False
    groups = cast(dict[str, Any], hooks).get("SessionStart")
    if not isinstance(groups, list):
        return False
    for group in cast(list[Any], groups):
        inner = cast(dict[str, Any], group).get("hooks") if isinstance(group, dict) else None
        if not isinstance(inner, list):
            continue
        for entry in cast(list[Any], inner):
            if isinstance(entry, dict):
                command = cast(dict[str, Any], entry).get("command")
                if isinstance(command, str) and is_our_hook(command):
                    return True
    return False


def _malformed(what: str) -> CliError:
    return CliError(
        f"cannot update hooks: {what} has an unexpected shape",
        help=["Fix or remove that entry by hand, then run `analyze-video-axi setup` again"],
    )


def update_session_start(settings: dict[str, Any], command: str) -> tuple[dict[str, Any], bool]:
    """Return `(settings, changed)` with one SessionStart command hook running `command`.

    The input is not modified. An existing hook of ours (same trailing arguments) gets its command
    updated in place; duplicates are dropped; every other key and hook is left alone.
    """
    result = copy.deepcopy(settings)
    hooks = result.setdefault("hooks", {})
    if not isinstance(hooks, dict):
        raise _malformed("`hooks`")
    groups = cast(dict[str, Any], hooks).setdefault("SessionStart", [])
    if not isinstance(groups, list):
        raise _malformed("`hooks.SessionStart`")

    changed = False
    seen = False
    emptied: list[Any] = []
    for group in cast(list[Any], groups):
        if not isinstance(group, dict):
            continue
        inner = cast(dict[str, Any], group).get("hooks")
        if not isinstance(inner, list):
            continue
        entries = cast(list[Any], inner)
        kept: list[Any] = []
        for entry in entries:
            ours = (
                isinstance(entry, dict)
                and isinstance(cast(dict[str, Any], entry).get("command"), str)
                and is_our_hook(cast(str, cast(dict[str, Any], entry)["command"]))
            )
            if not ours:
                kept.append(entry)
            elif seen:
                changed = True  # a duplicate of our hook: drop it
            else:
                seen = True
                hook = cast(dict[str, Any], entry)
                if hook["command"] != command:
                    hook["command"] = command
                    changed = True
                kept.append(hook)
        if len(kept) != len(entries):
            cast(dict[str, Any], group)["hooks"] = kept
            if not kept:
                emptied.append(group)
    if emptied:  # groups that held only a duplicate of our hook
        groups = [g for g in cast(list[Any], groups) if not any(g is e for e in emptied)]
        hooks["SessionStart"] = groups
    if not seen:
        cast(list[Any], groups).append(
            {
                "matcher": "",
                "hooks": [{"type": "command", "command": command, "timeout": HOOK_TIMEOUT}],
            }
        )
        changed = True
    return result, changed


def read_settings(path: Path) -> dict[str, Any]:
    """Load a settings JSON file; `{}` when absent. A file that is not a JSON object is an error."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliError(
            f"cannot read {path}: {exc}",
            help=["Fix the file by hand, then run `analyze-video-axi setup` again"],
        ) from exc
    if not isinstance(data, dict):
        raise CliError(
            f"{path} does not hold a JSON object",
            help=["Fix the file by hand, then run `analyze-video-axi setup` again"],
        )
    return cast(dict[str, Any], data)


def write_settings(path: Path, settings: dict[str, Any]) -> None:
    """Write `settings` as 2-space JSON via a temp file in the same folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
