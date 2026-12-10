"""`looks_like_code` and the `verify before quoting` label on slides and pages that show code."""

import argparse
from pathlib import Path

import pytest

from analyze_video_axi.commands import export
from analyze_video_axi.contracts import Job, Payload, write_json
from analyze_video_axi.screen_text import looks_like_code
from helpers import make_job

NOTE = "(verify before quoting)"

CODE_LINES = [
    "$ composer check",
    "npx knip --production",
    'git log -S "events.seen" --oneline',
    "if (events.seen(event.id)) {",
    "}",
    '"hooks": [',
    "npm install && npm test",
    "console.warn(`[tombstone] ${id} still runs`)",
    "Expense::query()",
    "->where('team_id', $id)",
    "cd broadsheet",
    "  npm install",
    "Out of sync? git reset --hard step-03",
    "npx -y knip --no-progress >&2 || exit 2",
]
PROSE_LINES = [
    "Leave a tombstone",
    "> Keep it simple. No abstractions until we actually need them.",
    "• Node 22.12 or newer (run node -v to check)",
    "trustpilot.com/review/unlearn.dev",
    "Make the smallest change that fixes it",
    "Git",
    "git",
    "A - B",
    "read -> parse -> emit",
    "# phpstan.neon",
    "Unused files (3)",
    "Upgrade to Raycast v2",
    "server/jobs/loader.ts:16-22",
    '"Isn\'t That Code Dead?" · Velocity 2014',
    "Tip: git is a tool",
    "",
]


@pytest.mark.parametrize("line", CODE_LINES)
def test_a_line_with_a_sign_of_code_counts(line: str) -> None:
    assert looks_like_code(line)


@pytest.mark.parametrize("line", PROSE_LINES)
def test_a_prose_line_does_not_count(line: str) -> None:
    assert not looks_like_code(line)


def test_one_code_line_among_prose_is_enough() -> None:
    assert looks_like_code("Get set up\nYou need a terminal\nand a clone\ncd broadsheet")


def test_a_text_of_prose_lines_only_does_not_count() -> None:
    assert not looks_like_code("Git\nA code editor\nMake the smallest change that fixes it")


# --- the label in a pack -------------------------------------------------------------------------

PROSE = "Agenda\nGoals for the day\nWhat we build\nHow we work"
SIX = ["Steps", "one", "two", "three", "four", "five"]
COMMAND = "Find the line\ngit log -S events --oneline"


def run(job: Job, out: Path, *args: str) -> Payload:
    parser = argparse.ArgumentParser()
    export.configure(parser)
    return export.run(parser.parse_args([job.id, "--out", str(out), *args]))


def set_frames(job: Job, **changes: tuple[str, str]) -> None:
    """Give frames (by `t<ms>`) a (kind, text): `set_frames(job, t60000=("slide", "x"))`."""
    data = job.load_frames()
    for frame in data["frames"]:
        key = f"t{frame['ms']}"
        if key in changes:
            frame["kind"], frame["text"] = changes[key]
    write_json(job.path("frames"), data)


def entries(out: Path) -> dict[str, str]:
    """Frame entries of part 1 by their `[t=...]` time."""
    text = (out / "parts" / "01.md").read_text(encoding="utf-8")
    return {block.split(" ", 1)[0]: block for block in text.split("\n#### ")[1:]}


def label(block: str) -> str:
    return next(ln for ln in block.splitlines() if ln.startswith("- On-screen text"))


def test_slide_with_a_command_is_labelled_and_a_prose_slide_is_not(
    home: Path, tmp_path: Path
) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(job, t60000=("slide", PROSE), t90000=("slide", COMMAND))
    out = tmp_path / "pack"
    run(job, out)
    found = entries(out)
    assert label(found["[t=0:01:00]"]) == "- On-screen text:"
    assert label(found["[t=0:01:30]"]) == f"- On-screen text {NOTE}:"


def test_replaced_line_form_carries_the_label_when_the_new_line_is_code(
    home: Path, tmp_path: Path
) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(
        job,
        t60000=("slide", "\n".join(SIX)),
        t90000=("slide", "\n".join([*SIX[:-1], '"hooks": ['])),
    )
    out = tmp_path / "pack"
    run(job, out)
    head = label(entries(out)["[t=0:01:30]"])
    assert head == f"- On-screen text {NOTE}, 1 new line (the rest: see [t=0:01:00]):"


def test_replaced_line_form_without_code_has_no_label(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(
        job,
        t60000=("slide", "\n".join(SIX)),
        t90000=("slide", "\n".join([*SIX[:-1], "six"])),
    )
    out = tmp_path / "pack"
    run(job, out)
    head = label(entries(out)["[t=0:01:30]"])
    assert head == "- On-screen text, 1 new line (the rest: see [t=0:01:00]):"


def test_pointer_only_entry_has_no_label(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(job, t60000=("slide", COMMAND), t90000=("slide", COMMAND))
    out = tmp_path / "pack"
    run(job, out)
    found = entries(out)
    assert label(found["[t=0:01:00]"]) == f"- On-screen text {NOTE}:"
    assert label(found["[t=0:01:30]"]) == "- On-screen text: no new lines (see [t=0:01:00])"
    assert NOTE not in found["[t=0:01:30]"]


def test_full_pack_labels_the_command_slide_only(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(job, t60000=("slide", PROSE), t90000=("slide", COMMAND))
    out = tmp_path / "pack"
    run(job, out, "--full")
    found = entries(out)
    assert label(found["[t=0:01:00]"]) == "- On-screen text:"
    assert label(found["[t=0:01:30]"]) == f"- On-screen text {NOTE}:"


def test_popup_lines_over_prose_do_not_label_a_browser_frame(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    popup = [
        "Search for apps and commands...",
        "Upgrade to Raycast v2",
        "Suggestions",
        "Commands",
        "Install Browser Extension",
        "Upgrade",
        "Actions",
    ]
    set_frames(job, t240000=("browser", "\n".join([*popup, "Parser reference", "Read the docs"])))
    out = tmp_path / "pack"
    run(job, out)
    block = entries(out)["[t=0:04:00]"]
    assert "Launcher popup" in block
    assert label(block) == "- On-screen text:"
