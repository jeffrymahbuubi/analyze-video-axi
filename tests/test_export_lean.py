"""Lean export pack: text printed once per part, relative images, verify labels, --full."""

import argparse
import re
from pathlib import Path

from analyze_video_axi.commands import export
from analyze_video_axi.contracts import Job, Payload, Scene, write_json
from helpers import JOB_ID, make_job

FRAME_CHECK = f"analyze-video-axi frame {JOB_ID} --at"


def run(job: Job, out: Path, *args: str) -> Payload:
    parser = argparse.ArgumentParser()
    export.configure(parser)
    return export.run(parser.parse_args([job.id, "--out", str(out), *args]))


def set_frames(job: Job, **changes: tuple[str, str]) -> None:
    """Give frames (by `t<ms>`) a (kind, text): `set_frames(job, t120000=("code", "x"))`."""
    data = job.load_frames()
    for frame in data["frames"]:
        key = f"t{frame['ms']}"
        if key in changes:
            frame["kind"], frame["text"] = changes[key]
    write_json(job.path("frames"), data)


def entries(text: str) -> dict[str, str]:
    """Frame entries of a part file by their `[t=...]` time."""
    found: dict[str, str] = {}
    for block in text.split("\n#### ")[1:]:
        found[block.split(" ", 1)[0]] = block
    return found


def part(out: Path, n: int = 1) -> str:
    return (out / "parts" / f"{n:02d}.md").read_text(encoding="utf-8")


def skeleton(text: str) -> list[str]:
    """Scene headings, frame headings and transcript paragraphs of a part file."""
    return [ln for ln in text.splitlines() if ln.startswith(("## ", "#### ", "[t="))]


def times(text: str) -> set[str]:
    return set(re.findall(r"\[t=\d+:\d\d:\d\d\]", text))


# --- on-screen text forms ------------------------------------------------------------------------


def test_slide_build_up_shows_every_row(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    rows = ["Stop it", "row 1 | a", "row 2 | b", "row 3 | c", "row 4 | d"]
    set_frames(
        job,
        t60000=("slide", "\n".join(rows[:2])),
        t90000=("slide", "\n".join(rows[:3])),
        t240000=("slide", "\n".join(rows[:4])),
        t330000=("slide", "\n".join(rows)),
    )
    out = tmp_path / "pack"
    run(job, out)
    found = entries(part(out))
    for key, count in (
        ("[t=0:01:00]", 2),
        ("[t=0:01:30]", 3),
        ("[t=0:04:00]", 4),
        ("[t=0:05:30]", 5),
    ):
        block = found[key]
        assert "- On-screen text:\n" in block
        assert "no new lines" not in block and "new line" not in block
        for row in rows[:count]:
            assert row in block
    assert all(row in found["[t=0:05:30]"] for row in rows)


def test_repeated_screen_shows_a_pointer_and_no_block(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    text = "$ pytest\n3 passed in 0.12s"
    set_frames(job, t150000=("terminal", text), t420000=("terminal", text.upper()))
    out = tmp_path / "pack"
    run(job, out)
    found = entries(part(out))
    assert "- On-screen text: no new lines (see [t=0:02:30])\n" in found["[t=0:07:00]"]
    assert "```" not in found["[t=0:07:00]"]
    assert "- On-screen text (verify before quoting):" in found["[t=0:02:30]"]


def test_terminal_with_new_lines(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    old = [f"output {i}" for i in range(20)]
    set_frames(
        job,
        t150000=("terminal", "\n".join(old)),
        t240000=("terminal", "\n".join([*old, "fresh 1", "fresh 2"])),
        t330000=("terminal", "\n".join([*old, "fresh 1", "fresh 2", "fresh `3`"])),
    )
    out = tmp_path / "pack"
    run(job, out)
    found = entries(part(out))
    second = found["[t=0:04:00]"]
    head = "- On-screen text (verify before quoting), 2 new lines (the rest: see [t=0:02:30]):"
    assert head in second
    assert "```text\nfresh 1\nfresh 2\n```" in second
    assert "output 3" not in second
    third = found["[t=0:05:30]"]
    assert "(verify before quoting), 1 new line (the rest: see [t=0:02:30]):" in third
    assert "1 new lines" not in third
    assert "```text\nfresh `3`\n```" in third


def test_fence_of_new_lines_is_longer_than_backticks_inside(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    old = [f"output {i}" for i in range(20)]
    set_frames(
        job,
        t150000=("terminal", "\n".join(old)),
        t240000=("terminal", "\n".join([*old, "echo ```fenced```"])),
    )
    out = tmp_path / "pack"
    run(job, out)
    block = entries(part(out))["[t=0:04:00]"]
    assert "````text\necho ```fenced```\n````" in block


def test_screen_repeated_in_the_next_part_is_whole_again(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    text = "$ pytest\n3 passed"
    set_frames(job, t150000=("terminal", text), t420000=("terminal", text))
    scenes: list[Scene] = [
        {
            "n": 1,
            "start_ms": 60_000,
            "end_ms": 400_000,
            "kind": "slide",
            "title": "One",
            "summary": "s1",
            "frames": [60_000, 150_000],
            "status": "ok",
        },
        {
            "n": 2,
            "start_ms": 420_000,
            "end_ms": 700_000,
            "kind": "code",
            "title": "Two",
            "summary": "s2",
            "frames": [420_000],
            "status": "ok",
        },
    ]
    write_json(job.path("scenes"), {"scenes": scenes})
    out = tmp_path / "pack"
    assert run(job, out).data["parts"] == 2
    assert "```text\n$ pytest\n3 passed\n```" in part(out, 1)
    second = part(out, 2)
    assert "```text\n$ pytest\n3 passed\n```" in second
    assert "no new lines" not in second


def test_labels_by_kind(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    out = tmp_path / "pack"
    run(job, out)
    found = entries(part(out))
    assert "- On-screen text (verify before quoting):" in found["[t=0:02:00]"]  # code
    assert "- On-screen text (verify before quoting):" in found["[t=0:02:30]"]  # terminal
    assert "- On-screen text:\n" in found["[t=0:01:00]"]  # slide
    assert "- On-screen text:\n" in found["[t=0:04:00]"]  # browser
    assert "- On-screen text:\n" in found["[t=0:05:30]"]  # diagram
    for key in ("[t=0:01:00]", "[t=0:04:00]", "[t=0:05:30]"):
        assert "verify before quoting" not in found[key]


def test_description_and_motion_only_without_text(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    out = tmp_path / "pack"
    run(job, out)
    found = entries(part(out))
    for key, block in found.items():
        if key == "[t=0:08:30]":  # webcam: no on-screen text
            assert "- Description: A webcam showing presenter on webcam." in block
            assert "On-screen text" not in block
        else:
            assert "- Description:" not in block and "- Motion:" not in block


def test_frame_without_text_keeps_motion(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    data = job.load_frames()
    frame = next(f for f in data["frames"] if f["ms"] == 510_000)
    frame["motion"] = "someone waves"
    write_json(job.path("frames"), data)
    out = tmp_path / "pack"
    run(job, out)
    assert "- Motion: someone waves" in entries(part(out))["[t=0:08:30]"]


# --- images and header lines ---------------------------------------------------------------------


def test_image_paths_are_relative_to_the_folder_named_once(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    out = tmp_path / "pack"
    run(job, out)
    text = part(out)
    (line,) = [ln for ln in text.splitlines() if ln.startswith("Frame images:")]
    match = re.fullmatch(r"Frame images: each `Image:` path is relative to (.+)/", line)
    assert match
    folder = Path(match.group(1))
    assert folder == job.dir.resolve()
    images = re.findall(r"^- Image: (.+)$", text, flags=re.MULTILINE)
    assert len(images) == 8
    for image in images:
        assert not Path(image).is_absolute()
        assert (folder / image).is_file()
    index = (out / "index.md").read_text(encoding="utf-8")
    assert f"- Frame images: each `Image:` path in a part is relative to {match.group(1)}/" in index


def test_not_described_frame_keeps_heading_and_relative_image(home: Path, tmp_path: Path) -> None:
    job = make_job(home, status="partial", n_scenes=1)
    out = tmp_path / "pack"
    run(job, out)
    block = entries(part(out))["[t=0:08:30]"]
    assert block.startswith("[t=0:08:30] not described (status failed)")
    assert "- Image: frames/t00510000.jpg" in block
    assert (job.dir / "frames/t00510000.jpg").is_file()


def test_part_and_index_say_how_to_check_text(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    out = tmp_path / "pack"
    run(job, out)
    for text in (part(out), (out / "index.md").read_text(encoding="utf-8")):
        assert FRAME_CHECK in text
        assert "--crop x,y,w,h" in text
        assert "local model" in text and "can be wrong" in text
        assert '"verify before quoting"' in text
    assert "was already printed in this part" in part(out)
    assert "`export --full` prints everything" in (out / "index.md").read_text(encoding="utf-8")


def test_help_lines(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    out = tmp_path / "pack"
    help_lines = run(job, out).help
    assert help_lines[0].startswith("Read ") and help_lines[1].startswith(
        "Run `analyze-video-axi setup"
    )
    assert help_lines[2] == (
        f"Check code and commands on the screen before quoting them: `{FRAME_CHECK} <time>`"
    )
    assert help_lines[3].startswith(f"Run `analyze-video-axi export {JOB_ID} --out ")
    assert help_lines[3].endswith(" --full` for every frame's description, motion and whole text")
    assert len(help_lines) == 4
    full_help = run(job, tmp_path / "full", "--full").help
    assert len(full_help) == 3 and not any("--full" in h for h in full_help)


# --- --full --------------------------------------------------------------------------------------


def lean_and_full(home: Path, tmp_path: Path) -> tuple[Path, Path, Job]:
    job = make_job(home, n_scenes=1)
    text = "$ pytest\n3 passed"
    set_frames(
        job,
        t150000=("terminal", text),
        t420000=("terminal", text),
        t240000=("terminal", "\n".join(f"log {i}" for i in range(20))),
        t330000=("terminal", "\n".join([*(f"log {i}" for i in range(20)), "extra"])),
    )
    lean, full = tmp_path / "lean", tmp_path / "full"
    run(job, lean)
    run(job, full, "--full")
    return lean, full, job


def test_lean_pack_holds_pointers_and_new_lines(home: Path, tmp_path: Path) -> None:
    lean, _, _ = lean_and_full(home, tmp_path)
    text = part(lean)
    assert "no new lines (see [t=0:02:30])" in text
    assert "1 new line (the rest: see [t=0:04:00])" in text


def test_full_pack_has_everything_and_no_pointers(home: Path, tmp_path: Path) -> None:
    _, full, _ = lean_and_full(home, tmp_path)
    text = part(full)
    assert "new line" not in text and "no new lines" not in text
    found = entries(text)
    assert len(found) == 8
    for block in found.values():
        assert "- Description:" in block
    assert "- Motion: typing a function body" in found["[t=0:02:00]"]
    assert text.count("```text\n$ pytest\n3 passed\n```") == 2
    assert "was already printed in this part" not in text
    assert "was already printed" not in text
    index = (full / "index.md").read_text(encoding="utf-8")
    assert "Repeated on-screen text is printed once per part" not in index
    assert FRAME_CHECK in text and FRAME_CHECK in index
    assert "- On-screen text (verify before quoting):" in found["[t=0:02:00]"]


def test_same_citations_with_and_without_full(home: Path, tmp_path: Path) -> None:
    lean, full, _ = lean_and_full(home, tmp_path)
    a, b = part(lean), part(full)
    assert skeleton(a) == skeleton(b)
    assert times(b) <= times(a)


def test_full_into_a_folder_with_the_lean_pack_rewrites_it(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    out = tmp_path / "pack"
    first = run(job, out)
    lean = (out / "parts" / "01.md").read_bytes()
    second = run(job, out, "--full")
    assert first.data["status"] == "written" and second.data["status"] == "written"
    assert (out / "parts" / "01.md").read_bytes() != lean
    back = run(job, out)
    assert back.data["status"] == "written"
    assert (out / "parts" / "01.md").read_bytes() == lean
    assert run(job, out).data["status"] == "already up to date"


def test_lean_pack_is_smaller_than_full(home: Path, tmp_path: Path) -> None:
    lean, full, _ = lean_and_full(home, tmp_path)
    assert len(part(lean)) < len(part(full))


# --- launcher popup ------------------------------------------------------------------------------

POPUP_FIRST = "Search for apps and commands..."


def popup_text(*content: str, apps: int = 3) -> str:
    """A launcher popup (`apps` + 7 non-blank lines) followed by the content lines."""
    popup = [
        POPUP_FIRST,
        "Upgrade to Raycast v2",
        "Suggestions",
        *(f"App {i}" for i in range(apps)),
        "Commands",
        "Install Browser Extension",
        "Browser",
        "Actions",
    ]
    return "\n".join([*popup, *content])


def test_popup_frame_counts_the_lines_left_out(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(job, t150000=("terminal", popup_text("$ git cherry-pick step-11", "done")))
    out = tmp_path / "pack"
    run(job, out)
    block = entries(part(out))["[t=0:02:30]"]
    assert block.index("- Image: ") < block.index("- Launcher popup: 10 lines of on-screen text")
    assert "- Launcher popup: 10 lines of on-screen text left out\n" in block
    assert "```text\n$ git cherry-pick step-11\ndone\n```" in block
    for line in (POPUP_FIRST, "Suggestions", "App 0", "Actions", "Raycast"):
        assert line not in block
    assert "- On-screen text (verify before quoting):" in block


def test_one_line_is_singular(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(job, t60000=("slide", f"{POPUP_FIRST}\nGoals"))
    out = tmp_path / "pack"
    run(job, out)
    block = entries(part(out))["[t=0:01:00]"]
    assert "- Launcher popup: 1 line of on-screen text left out\n" in block
    assert "1 lines" not in block
    assert "```text\nGoals\n```" in block


def test_popup_only_frame_shows_heading_image_and_the_note(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(job, t60000=("slide", popup_text()))
    out = tmp_path / "pack"
    run(job, out)
    block = entries(part(out))["[t=0:01:00]"]
    assert block.startswith("[t=0:01:00] slide: ")
    assert "- Image: frames/t00060000.jpg\n" in block
    assert "- Launcher popup: 10 lines of on-screen text left out" in block
    for absent in ("Description", "Motion", "On-screen text", "```"):
        assert absent not in block


def test_later_frame_repeating_the_content_under_the_popup_has_no_new_lines(
    home: Path, tmp_path: Path
) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(
        job,
        t150000=("terminal", "$ pytest\n3 passed"),
        t420000=("terminal", popup_text("$ pytest", "3 passed")),
    )
    out = tmp_path / "pack"
    run(job, out)
    block = entries(part(out))["[t=0:07:00]"]
    assert "- On-screen text: no new lines (see [t=0:02:30])" in block
    assert "- Launcher popup: 10 lines of on-screen text left out" in block
    assert "```" not in block


def test_full_keeps_the_popup_and_no_note(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(job, t150000=("terminal", popup_text("$ ls")), t60000=("slide", popup_text()))
    out = tmp_path / "pack"
    run(job, out, "--full")
    text = part(out)
    assert "Launcher popup" not in text
    found = entries(text)
    assert f"```text\n{popup_text('$ ls')}\n```" in found["[t=0:02:30]"]
    assert "- Description:" in found["[t=0:01:00]"]


def test_frame_without_the_first_line_is_unchanged(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    lookalike = "Slack\nSuggestions\nActions"
    set_frames(job, t60000=("slide", lookalike))
    plain, full = tmp_path / "plain", tmp_path / "full"
    run(job, plain)
    block = entries(part(plain))["[t=0:01:00]"]
    assert "Launcher popup" not in block
    assert f"```text\n{lookalike}\n```" in block
    run(job, full, "--full")
    assert entries(part(full))["[t=0:01:00]"].endswith(f"```text\n{lookalike}\n```\n")


def test_popup_never_changes_headings_transcript_or_markers(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    plain = tmp_path / "plain"
    run(job, plain)
    set_frames(
        job,
        t60000=("slide", popup_text()),
        t150000=("terminal", popup_text("$ pytest")),
        t240000=("browser", popup_text("localhost", apps=0)),
    )
    popped = tmp_path / "popped"
    run(job, popped)
    assert skeleton(part(plain)) == skeleton(part(popped))
    assert times(part(plain)) == times(part(popped))
    assert (plain / "index.md").read_text(encoding="utf-8") == (popped / "index.md").read_text(
        encoding="utf-8"
    )


def test_exporting_a_popup_job_twice_is_up_to_date(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(job, t150000=("terminal", popup_text("$ ls")))
    out = tmp_path / "pack"
    assert run(job, out).data["status"] == "written"
    assert run(job, out).data["status"] == "already up to date"


# --- one replaced line ---------------------------------------------------------------------------


def test_slide_with_one_replaced_line_shows_one_new_line(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    base = [f"point {i}" for i in range(7)]
    set_frames(
        job,
        t60000=("slide", "\n".join([*base, "# phpstan.neon"])),
        t90000=("slide", "\n".join([*base, "# onpstan-neon"])),
    )
    out = tmp_path / "pack"
    run(job, out)
    block = entries(part(out))["[t=0:01:30]"]
    assert "- On-screen text, 1 new line (the rest: see [t=0:01:00]):" in block
    assert "verify before quoting" not in block
    assert "```text\n# onpstan-neon\n```" in block
    assert "point 3" not in block


def test_short_slide_with_one_replaced_line_is_whole(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    set_frames(job, t60000=("slide", "a\nb\nc\nd"), t90000=("slide", "a\nb\nc\ne"))
    out = tmp_path / "pack"
    run(job, out)
    block = entries(part(out))["[t=0:01:30]"]
    assert "- On-screen text:\n" in block
    assert "```text\na\nb\nc\ne\n```" in block
