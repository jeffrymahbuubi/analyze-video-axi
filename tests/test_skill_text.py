"""The bundled skill text describes the lean export pack and the quoting and privacy rules."""

import re

import pytest

from analyze_video_axi.commands.setup import bundled_skill

FRAME_CHECK = "analyze-video-axi frame <job> --at"


@pytest.fixture(scope="module")
def skill_files() -> dict[str, str]:
    # A Windows checkout may hold CRLF line endings; the tests read plain newlines.
    return {rel: blob.decode("utf-8").replace("\r\n", "\n") for rel, blob in bundled_skill()}


@pytest.fixture(scope="module")
def workflow(skill_files: dict[str, str]) -> str:
    return skill_files["references/workshop-to-knowledge.md"]


@pytest.fixture(scope="module")
def skill(skill_files: dict[str, str]) -> str:
    return skill_files["SKILL.md"]


def _step(workflow: str, number: int) -> str:
    """The text of `## <number>. ...` up to the next `## ` heading."""
    match = re.search(rf"^## {number}\. .*?(?=^## |\Z)", workflow, re.DOTALL | re.MULTILINE)
    assert match, f"step {number} not found"
    return match.group(0)


def test_workflow_describes_the_lean_pack(workflow: str) -> None:
    pack = _step(workflow, 2)
    assert "--full" in pack
    assert "no new lines" in pack
    assert "verify before quoting" in pack
    assert "relative" in pack
    assert "absolute image path" not in workflow


def test_workflow_checks_the_screen_before_quoting(workflow: str) -> None:
    notes = _step(workflow, 3)
    assert "verify before quoting" in notes.lower()
    assert FRAME_CHECK in notes
    assert "--crop x,y,w,h" in notes
    assert "|| exit 0" in notes and "&& exit 0" in notes
    assert "e-mail" in notes


def test_workflow_leaves_private_names_out(workflow: str) -> None:
    notes = _step(workflow, 3)
    assert "private" in notes and "attendee" in notes
    assert "private" in _step(workflow, 4)


def test_skill_md_tells_to_verify_and_names_full(skill: str) -> None:
    assert FRAME_CHECK in skill
    assert "--full" in skill
    reading = skill.split("## Reading the output", 1)[1].split("\n## ", 1)[0]
    assert FRAME_CHECK in reading
    notes = skill.split("## Turning a video into knowledge notes or a skill", 1)[1]
    assert "once per part" in notes and "export --full" in notes


def test_skill_md_frontmatter_is_unchanged(skill: str) -> None:
    front = re.match(r"---\nname: analyze-video-axi\ndescription: (.+)\n---\n", skill)
    assert front and front.group(1).startswith("Understand a local video file")


def test_workflow_names_code_on_slides_and_repeated_slides(workflow: str, skill: str) -> None:
    assert "looks like code or commands" in _step(workflow, 2)
    notes = _step(workflow, 3)
    assert "several frames" in notes and "differ" in notes
    assert "copied from the pack" in notes
    assert "whole-second time" in skill
