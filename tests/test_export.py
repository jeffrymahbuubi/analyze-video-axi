"""Knowledge-export scenarios: source pack layout, citations, determinism, refusals."""

import argparse
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from analyze_video_axi import pack_files
from analyze_video_axi.commands import export
from analyze_video_axi.contracts import CliError, Job, Scene, Segment, write_json
from helpers import make_job

TIME = r"\[t=\d+:\d\d:\d\d\]"


def run_export(job: Job, out: Path | None, *args: str) -> dict[str, Any]:
    parser = argparse.ArgumentParser()
    export.configure(parser)
    argv = [job.id] + (["--out", str(out)] if out is not None else []) + list(args)
    payload = export.run(parser.parse_args(argv))
    return payload.data


def tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def scene_dict(n: int, start: int, end: int, frames: list[int]) -> Scene:
    return {
        "n": n,
        "start_ms": start,
        "end_ms": end,
        "kind": "slide",
        "title": f"Scene title {n}",
        "summary": f"Summary {n}",
        "frames": frames,
        "status": "ok",
    }


def part_range(text: str) -> tuple[int, int]:
    match = re.search(r"Time range: \[t=(\d+):(\d\d):(\d\d)\] to \[t=(\d+):(\d\d):(\d\d)\]", text)
    assert match
    h1, m1, s1, h2, m2, s2 = (int(g) for g in match.groups())
    return h1 * 3600 + m1 * 60 + s1, h2 * 3600 + m2 * 60 + s2


# --- Markdown source pack ------------------------------------------------------------------------


def test_workshop_export(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    out = tmp_path / "notes-src"
    data = run_export(job, out)
    assert data["status"] == "written"
    assert data["parts"] == 1
    assert data["tokens"] > 0
    assert {r["file"] for r in data["files"]} == {"index.md", "parts/01.md"}
    index = (out / "index.md").read_text(encoding="utf-8")
    assert "parts/01.md" in index
    for title in ("Workshop goals and agenda", "Test run", "Refactored parser"):
        assert title in index  # a scene takes the title of its first frame
    assert "[t=0:01:00] to [t=0:10:00]" in index
    for part in (out / "parts").glob("*.md"):
        start, end = part_range(part.read_text(encoding="utf-8"))
        assert end - start <= 600


def test_parts_split_at_ten_minutes(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    frame_ms = [f["ms"] for f in job.load_frames()["frames"]]
    # six 4-minute scenes: two fit in a part (8 min), three would not (12 min)
    scenes = [
        scene_dict(n, 60_000 + (n - 1) * 240_000, 60_000 + n * 240_000, frame_ms)
        for n in range(1, 7)
    ]
    write_json(job.path("scenes"), {"scenes": scenes})
    out = tmp_path / "pack"
    data = run_export(job, out)
    assert data["parts"] == 3
    for part in sorted((out / "parts").glob("*.md")):
        start, end = part_range(part.read_text(encoding="utf-8"))
        assert end - start == 480


def test_part_never_spans_dead_air(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=8)  # scene starts 60, 90, 120, 150, 240, 330, 420, 510 s
    dead = job.load_deadair()
    dead["dead"].append({"start_ms": 125_000, "end_ms": 135_000, "reason": "silence"})
    write_json(job.path("deadair"), dead)
    out = tmp_path / "pack"
    data = run_export(job, out)
    assert data["parts"] == 2
    first = (out / "parts" / "01.md").read_text(encoding="utf-8")
    second = (out / "parts" / "02.md").read_text(encoding="utf-8")
    assert "## Scene 3:" in first and "## Scene 4:" not in first
    assert "## Scene 4:" in second


def test_job_not_fully_indexed(home: Path, tmp_path: Path) -> None:
    job = make_job(home, status="running")
    out = tmp_path / "pack"
    with pytest.raises(CliError) as exc:
        run_export(job, out)
    assert exc.value.code == 1
    assert "scenes" in exc.value.message
    assert exc.value.help
    assert not out.exists()


def test_out_is_required(home: Path) -> None:
    job = make_job(home)
    with pytest.raises(CliError) as exc:
        run_export(job, None)
    assert exc.value.code == 2


# --- part content --------------------------------------------------------------------------------


def test_citation_markers(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=8)
    out = tmp_path / "pack"
    run_export(job, out)
    text = "\n".join(p.read_text(encoding="utf-8") for p in sorted((out / "parts").glob("*.md")))
    headings = [line for line in text.splitlines() if line.startswith("## Scene ")]
    frames = [line for line in text.splitlines() if line.startswith("#### ")]
    assert len(headings) == 8
    assert len(frames) == 8  # unique frames only: the duplicate at 105 s is not listed
    for line in headings + frames:
        assert re.search(TIME, line), line
    assert "[t=0:01:00]" in text and "[t=0:08:30]" in text


def test_frame_entries_hold_all_fields(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    out = tmp_path / "pack"
    run_export(job, out)
    text = (out / "parts" / "01.md").read_text(encoding="utf-8")
    assert "#### [t=0:02:00] code: Parser module" in text
    assert "def parse(line):" in text
    assert "- Image: frames/t00120000.jpg" in text
    assert (job.dir / "frames/t00120000.jpg").exists()
    assert "- Motion: typing a function body" not in text  # a frame with text has no motion line
    assert "- Description: A webcam showing presenter on webcam." in text  # no text: described


def test_transcript_and_sounds(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    out = tmp_path / "pack"
    run_export(job, out)
    text = (out / "parts" / "01.md").read_text(encoding="utf-8")
    assert "[t=0:01:00] Welcome to the workshop." in text
    assert "Applause (score 0.62" in text and "[t=0:03:20] Applause" in text
    assert "[t=0:06:40] Music" in text


def test_transcript_marker_at_least_every_minute(home: Path, tmp_path: Path) -> None:
    job = make_job(home, n_scenes=1)
    segments: list[Segment] = [
        {"start_ms": 60_000 + 10_000 * i, "end_ms": 70_000 + 10_000 * i, "text": f"sentence {i}."}
        for i in range(30)
    ]
    write_json(job.path("transcript"), {"segments": segments})
    out = tmp_path / "pack"
    run_export(job, out)
    text = (out / "parts" / "01.md").read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if re.match(TIME, ln) and "sentence" in ln]
    starts = [
        int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        for ln in lines
        if (m := re.match(r"\[t=(\d+):(\d\d):(\d\d)\]", ln))
    ]
    assert len(starts) >= 5
    assert all(b - a <= 60 for a, b in itertools.pairwise(starts))
    assert all(f"sentence {i}." in text for i in range(30))


def test_text_is_not_truncated(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    frames = job.load_frames()
    long_text = "line with ``` fence\n" + "x" * 6000
    target = next(f for f in frames["frames"] if f["ms"] == 120_000)
    target["text"] = long_text
    webcam = next(f for f in frames["frames"] if f["ms"] == 510_000)
    webcam["description"] = "d" * 4000
    write_json(job.path("frames"), frames)
    out = tmp_path / "pack"
    run_export(job, out)
    text = (out / "parts" / "01.md").read_text(encoding="utf-8")
    assert long_text in text
    assert "d" * 4000 in text
    assert "(truncated," not in text
    assert "````text" in text  # fence longer than the backticks inside the text


# --- deterministic and repeatable ----------------------------------------------------------------


def test_repeated_export(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    out = tmp_path / "pack"
    first = run_export(job, out)
    before = tree(out)
    mtimes = {p: (out / p).stat().st_mtime_ns for p in before}
    second = run_export(job, out)
    assert first["status"] == "written"
    assert second["status"] == "already up to date"
    assert second["written"] == 0
    assert tree(out) == before
    assert {p: (out / p).stat().st_mtime_ns for p in before} == mtimes


def test_export_is_byte_identical_across_folders(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    run_export(job, tmp_path / "a")
    run_export(job, tmp_path / "b")
    assert tree(tmp_path / "a") == tree(tmp_path / "b")


def test_marker_has_no_time_and_records_hashes(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    out = tmp_path / "pack"
    run_export(job, out)
    marker = json.loads((out / pack_files.MARKER).read_text(encoding="utf-8"))
    assert marker["job"] == job.id
    assert set(marker["files"]) == {"index.md", "parts/01.md"}
    assert not re.search(r"20\d\d-\d\d-\d\d", json.dumps(marker))


def test_reexport_after_change_updates_and_removes_stale_parts(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    frame_ms = [f["ms"] for f in job.load_frames()["frames"]]
    many = [
        scene_dict(n, 60_000 + (n - 1) * 240_000, 60_000 + n * 240_000, frame_ms)
        for n in range(1, 7)
    ]
    write_json(job.path("scenes"), {"scenes": many})
    out = tmp_path / "pack"
    run_export(job, out)
    assert (out / "parts" / "03.md").exists()
    write_json(job.path("scenes"), {"scenes": many[:2]})
    data = run_export(job, out)
    assert data["status"] == "written"
    assert not (out / "parts" / "03.md").exists()
    assert (out / "parts" / "01.md").exists()


def test_foreign_folder(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    out = tmp_path / "docs"
    out.mkdir()
    (out / "mine.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(CliError) as exc:
        run_export(job, out)
    assert exc.value.code == 1
    assert any("--force" in h for h in exc.value.help)
    assert tree(out) == {"mine.txt": b"keep"}


def test_force_writes_into_foreign_folder_and_keeps_other_files(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    out = tmp_path / "docs"
    out.mkdir()
    (out / "mine.txt").write_text("keep", encoding="utf-8")
    run_export(job, out, "--force")
    assert (out / "mine.txt").read_text(encoding="utf-8") == "keep"
    assert (out / "index.md").exists()


def test_pack_of_another_job_is_refused(home: Path, tmp_path: Path) -> None:
    first = make_job(home)
    other = make_job(home, job_id="aaaa111122223333", created_at="2026-12-02T10:00:00+00:00")
    out = tmp_path / "pack"
    run_export(first, out)
    before = tree(out)
    with pytest.raises(CliError) as exc:
        run_export(other, out)
    assert exc.value.code == 1
    assert tree(out) == before


def test_hand_edited_pack_file_is_refused(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    out = tmp_path / "pack"
    run_export(job, out)
    (out / "index.md").write_text("edited", encoding="utf-8")
    with pytest.raises(CliError):
        run_export(job, out)
    assert (out / "index.md").read_text(encoding="utf-8") == "edited"
    run_export(job, out, "--force")
    assert (out / "index.md").read_text(encoding="utf-8") != "edited"


def test_out_that_is_a_file_is_refused(home: Path, tmp_path: Path) -> None:
    job = make_job(home)
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(CliError):
        run_export(job, target)


# --- no synthesis, bundled workflow --------------------------------------------------------------


def test_offline_export_imports_no_model_library() -> None:
    code = (
        "import sys, analyze_video_axi.commands.export;"
        "bad = [m for m in ('torch', 'transformers') if m in sys.modules];"
        "sys.exit(1 if bad else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603
    assert result.returncode == 0


def test_workflow_states_notes_before_skill() -> None:
    from analyze_video_axi.commands.setup import bundled_skill

    files = dict(bundled_skill())
    workflow = files["references/workshop-to-knowledge.md"].decode("utf-8")
    assert "never directly from the index" in workflow
    assert "[t=H:MM:SS]" in workflow
    assert "Human review before install" in workflow
    assert "only when the user asks" in workflow.lower() or "only when asked" in workflow.lower()
    skill = files["SKILL.md"].decode("utf-8")
    assert "references/workshop-to-knowledge.md" in skill
    assert "analyze-video-axi index" in skill and "analyze-video-axi export" in skill
