"""Session hook and skill install scenarios; every test runs in tmp dirs (HOME and cwd patched)."""

import argparse
import copy
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from analyze_video_axi import hooks
from analyze_video_axi.commands import setup
from analyze_video_axi.contracts import CliError

BARE = f"{hooks.PROG} {hooks.HOOK_ARGS}"


def no_which(name: str) -> str | None:
    return None


class Sandbox:
    def __init__(self, root: Path) -> None:
        self.home = root / "userhome"
        self.project = root / "project"
        self.bin = root / "bin"
        self.home.mkdir()
        self.project.mkdir()
        self.bin.mkdir()

    def exe(self, folder: str = "a") -> Path:
        path = self.bin / folder / "analyze-video-axi"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        return path


@pytest.fixture
def box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Sandbox]:
    sandbox = Sandbox(tmp_path)
    monkeypatch.setenv("HOME", str(sandbox.home))
    monkeypatch.setenv("USERPROFILE", str(sandbox.home))
    monkeypatch.chdir(sandbox.project)
    monkeypatch.setattr(sys, "argv", [str(sandbox.exe()), "setup"])
    monkeypatch.setattr("shutil.which", no_which)
    assert Path.home() == sandbox.home  # the real ~/.claude and ~/.codex are out of reach
    yield sandbox


def run_setup(*argv: str) -> dict[str, Any]:
    parser = argparse.ArgumentParser()
    setup.configure(parser)
    return setup.run(parser.parse_args(list(argv))).data


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def session_hooks(settings: dict[str, Any]) -> list[dict[str, Any]]:
    return [h for g in settings["hooks"]["SessionStart"] for h in g["hooks"]]


# --- hook install --------------------------------------------------------------------------------


def test_first_install_leaves_other_settings_alone(box: Sandbox) -> None:
    path = box.project / ".claude" / "settings.json"
    path.parent.mkdir()
    original: dict[str, Any] = {
        "permissions": {"allow": ["Bash(ls:*)"]},
        "model": "opus",
        "hooks": {
            "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "x"}]}]
        },
    }
    path.write_text(json.dumps(original), encoding="utf-8")
    data = run_setup("--agent", "claude")
    assert data["changes"][0]["action"] == "installed"
    settings = load(path)
    assert len(session_hooks(settings)) == 1
    hook = session_hooks(settings)[0]
    assert hook["type"] == "command" and hook["timeout"] == 10
    assert hook["command"].endswith(hooks.HOOK_ARGS)
    assert settings["hooks"]["SessionStart"][0]["matcher"] == ""
    for key in ("permissions", "model"):
        assert settings[key] == original[key]
    assert settings["hooks"]["PreToolUse"] == original["hooks"]["PreToolUse"]
    assert not (box.home / ".claude").exists()


def test_first_install_creates_missing_file(box: Sandbox) -> None:
    run_setup("--agent", "claude")
    settings = load(box.project / ".claude" / "settings.json")
    assert len(session_hooks(settings)) == 1


def test_repeated_install_changes_nothing(box: Sandbox) -> None:
    run_setup("--agent", "claude,codex")
    paths = [box.project / ".claude" / "settings.json", box.project / ".codex" / "hooks.json"]
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
    data = run_setup("--agent", "claude,codex")
    assert [r["action"] for r in data["changes"]] == ["already installed", "already installed"]
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths] == before


def test_executable_moved_updates_in_place(box: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    path = box.project / ".claude" / "settings.json"
    run_setup("--agent", "claude")
    old = session_hooks(load(path))[0]["command"]
    assert str(box.exe("a")) in old
    monkeypatch.setattr(sys, "argv", [str(box.exe("b")), "setup"])
    data = run_setup("--agent", "claude")
    assert data["changes"][0]["action"] == "updated"
    new = session_hooks(load(path))
    assert len(new) == 1
    assert str(box.exe("b")) in new[0]["command"]
    assert new[0]["command"] != old


def test_bare_name_when_it_resolves_to_the_running_executable(
    box: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    exe = box.exe("a")

    def which(name: str) -> str | None:
        return str(exe) if name == hooks.PROG else None

    monkeypatch.setattr("shutil.which", which)
    run_setup("--agent", "claude")
    command = session_hooks(load(box.project / ".claude" / "settings.json"))[0]["command"]
    assert command == BARE


def test_absolute_path_with_spaces_is_quoted() -> None:
    command = hooks.hook_command("C:/Program Files/tool/analyze-video-axi.exe", no_which)
    assert command.startswith('"') and command.endswith(f'" {hooks.HOOK_ARGS}')


def test_codex_hook_and_config_note(box: Sandbox) -> None:
    out = run_setup("--agent", "codex")
    assert out["changes"][0]["target"] == "codex hook"
    settings = load(box.project / ".codex" / "hooks.json")
    assert len(session_hooks(settings)) == 1
    payload = setup.run(_ns(agent=["codex"]))
    assert any("hooks = true" in line and "config.toml" in line for line in payload.help)
    assert not (box.home / ".codex").exists()
    assert not (box.project / ".codex" / "config.toml").exists()


def test_user_scope_writes_into_home(box: Sandbox) -> None:
    run_setup("--agent", "claude", "--scope", "user")
    assert len(session_hooks(load(box.home / ".claude" / "settings.json"))) == 1
    assert not (box.project / ".claude").exists()


def _ns(**kwargs: Any) -> argparse.Namespace:
    base: dict[str, Any] = {"agent": None, "scope": "project", "skill": False, "skill_dir": None}
    return argparse.Namespace(**(base | kwargs))


@pytest.mark.parametrize(
    "argv",
    [[], ["--scope", "user"], ["--agent", "vim"], ["--agent", "opencode"]],
)
def test_usage_errors(box: Sandbox, argv: list[str]) -> None:
    with pytest.raises(CliError) as exc:
        run_setup(*argv)
    assert exc.value.code == 2
    assert exc.value.help
    assert not any(box.project.iterdir())


def test_malformed_settings_are_not_overwritten(box: Sandbox) -> None:
    path = box.project / ".claude" / "settings.json"
    path.parent.mkdir()
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CliError) as exc:
        run_setup("--agent", "claude")
    assert exc.value.code == 1
    assert path.read_text(encoding="utf-8") == "{not json"


# --- pure hook update ----------------------------------------------------------------------------


def test_update_session_start_is_pure_and_idempotent() -> None:
    settings: dict[str, Any] = {"model": "opus"}
    snapshot = copy.deepcopy(settings)
    updated, changed = hooks.update_session_start(settings, BARE)
    assert changed and settings == snapshot
    again, changed_again = hooks.update_session_start(updated, BARE)
    assert not changed_again and again == updated


def test_update_keeps_foreign_hooks_and_drops_duplicates() -> None:
    settings = {
        "hooks": {
            "SessionStart": [
                {"matcher": "", "hooks": [{"type": "command", "command": "echo hi"}]},
                {"matcher": "", "hooks": [{"type": "command", "command": f"/old/{BARE}"}]},
                {"matcher": "", "hooks": [{"type": "command", "command": f"/older/{BARE}"}]},
            ]
        }
    }
    updated, changed = hooks.update_session_start(settings, BARE)
    assert changed
    commands = [h["command"] for g in updated["hooks"]["SessionStart"] for h in g["hooks"]]
    assert commands == ["echo hi", BARE]
    assert len(updated["hooks"]["SessionStart"]) == 2


def test_update_rejects_malformed_hooks() -> None:
    with pytest.raises(CliError):
        hooks.update_session_start({"hooks": []}, BARE)
    with pytest.raises(CliError):
        hooks.update_session_start({"hooks": {"SessionStart": {}}}, BARE)


# --- skill install -------------------------------------------------------------------------------


def test_skill_install(box: Sandbox) -> None:
    data = run_setup("--skill")
    assert data["changes"][0]["action"] == "installed"
    skill = box.project / ".claude" / "skills" / "analyze-video-axi" / "SKILL.md"
    text = skill.read_text(encoding="utf-8")
    front = re.match(r"---\nname: analyze-video-axi\ndescription: (.+)\n---\n", text)
    assert front and front.group(1).strip()
    workflow = skill.parent / "references" / "workshop-to-knowledge.md"
    assert workflow.exists()
    assert "references/workshop-to-knowledge.md" in text
    assert "`analyze-video-axi index" in text and "`analyze-video-axi export" in text


def test_skill_install_twice_is_a_noop(box: Sandbox) -> None:
    run_setup("--skill")
    folder = box.project / ".claude" / "skills" / "analyze-video-axi"
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    before = [(p, p.read_bytes(), p.stat().st_mtime_ns) for p in files]
    data = run_setup("--skill")
    assert data["changes"][0]["action"] == "already installed"
    assert [(p, p.read_bytes(), p.stat().st_mtime_ns) for p in files] == before


def test_skill_install_repairs_a_changed_file(box: Sandbox) -> None:
    run_setup("--skill")
    skill = box.project / ".claude" / "skills" / "analyze-video-axi" / "SKILL.md"
    skill.write_text("stale", encoding="utf-8")
    data = run_setup("--skill")
    assert data["changes"][0]["action"] == "updated"
    assert skill.read_text(encoding="utf-8").startswith("---\nname: analyze-video-axi")


def test_skill_dir_override_and_user_scope(box: Sandbox) -> None:
    custom = box.project / "agent-skills"
    run_setup("--skill", "--skill-dir", str(custom))
    assert (custom / "analyze-video-axi" / "SKILL.md").exists()
    assert not (box.project / ".claude").exists()
    run_setup("--skill", "--scope", "user")
    assert (box.home / ".claude" / "skills" / "analyze-video-axi" / "SKILL.md").exists()


def test_hook_and_skill_together(box: Sandbox) -> None:
    data = run_setup("--agent", "claude", "--skill")
    assert [r["target"] for r in data["changes"]] == ["claude hook", "skill"]
