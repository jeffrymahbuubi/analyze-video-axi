"""`export <job> --out <dir>`: write a deterministic Markdown source pack of an indexed video.

The pack holds only indexed data and layout: `index.md`, one file per part under `parts/`, and a
marker file that records the job id and a hash of every file. Nothing is synthesised here and no
model is used; the agent session writes the knowledge notes from the pack.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from analyze_video_axi import store
from analyze_video_axi.contracts import (
    CliError,
    DeadRange,
    Frame,
    Job,
    Payload,
    Scene,
    Segment,
    SoundEvent,
    est_tokens,
    fmt_time,
)
from analyze_video_axi.pack_files import write_pack
from analyze_video_axi.screen_text import (
    CODE_KINDS,
    TextPlan,
    looks_like_code,
    plan_texts,
    strip_launcher,
)

SUMMARY = "Write a Markdown source pack (index plus parts of at most 10 minutes) for note writing"

MAX_PART_MS = 600_000
PARAGRAPH_MS = 60_000

_EXAMPLES = """\
examples:
  analyze-video-axi export <job> --out notes-src
  analyze-video-axi export <job> --out notes-src --full
"""


def configure(parser: argparse.ArgumentParser) -> None:
    parser.epilog = _EXAMPLES
    parser.add_argument("job", help="Job id or a unique prefix of at least 4 characters")
    parser.add_argument("--out", metavar="DIR", help="Folder to write the pack into (required)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Write into a non-empty folder that holds something other than this job's pack",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "Print every frame's description, motion and whole on-screen text (a much larger pack)"
        ),
    )


# --- pack content --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    n: int
    scenes: list[Scene]

    @property
    def start_ms(self) -> int:
        return self.scenes[0]["start_ms"]

    @property
    def end_ms(self) -> int:
        return self.scenes[-1]["end_ms"]


def _t(ms: int) -> str:
    return f"[t={fmt_time(ms)}]"


def split_parts(scenes: list[Scene], dead: list[DeadRange]) -> list[list[Scene]]:
    """Group consecutive scenes into runs of at most 10 minutes that never span a dead-air range."""
    groups: list[list[Scene]] = []
    for scene in sorted(scenes, key=lambda s: s["start_ms"]):
        if groups:
            current = groups[-1]
            prev = current[-1]
            too_long = scene["end_ms"] - current[0]["start_ms"] > MAX_PART_MS
            dead_between = any(
                d["end_ms"] > prev["start_ms"] and d["start_ms"] < scene["start_ms"] for d in dead
            )
            if not too_long and not dead_between:
                current.append(scene)
                continue
        groups.append([scene])
    return groups


def _fence(text: str) -> str:
    longest = run = 0
    for char in text:
        run = run + 1 if char == "`" else 0
        longest = max(longest, run)
    return "`" * max(3, longest + 1)


def _owner(scenes: list[Scene], ms: int) -> int:
    """Index of the last scene starting at or before `ms` (the first scene when none does)."""
    owner = 0
    for i, scene in enumerate(scenes):
        if scene["start_ms"] <= ms:
            owner = i
        else:
            break
    return owner


def _transcript_paragraphs(segments: list[Segment]) -> list[str]:
    """Paragraphs that start with a time marker and span at most 60 s (a longer segment aside)."""
    paragraphs: list[str] = []
    start = 0
    parts: list[str] = []
    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue
        if parts and seg["end_ms"] - start > PARAGRAPH_MS:
            paragraphs.append(f"{_t(start)} {' '.join(parts)}")
            parts = []
        if not parts:
            start = seg["start_ms"]
        parts.append(text)
    if parts:
        paragraphs.append(f"{_t(start)} {' '.join(parts)}")
    return paragraphs


def _text_lines(frame: Frame, plan: TextPlan | None) -> list[str]:
    """The on-screen text of a frame: whole, its new lines with a pointer, or a pointer only."""
    text = frame["text"]
    code = frame["kind"] in CODE_KINDS or looks_like_code(text)
    verify = " (verify before quoting)" if code else ""
    if plan is None or plan.mode == "whole":
        fence = _fence(text)
        return [f"- On-screen text{verify}:", "", fence + "text", text, fence]
    ref = _t(cast(int, plan.ref_ms))
    if plan.mode == "same":
        return [f"- On-screen text: no new lines (see {ref})"]
    body = "\n".join(plan.new_lines)
    fence = _fence(body)
    count = len(plan.new_lines)
    noun = "1 new line" if count == 1 else f"{count} new lines"
    head = f"- On-screen text{verify}, {noun} (the rest: see {ref}):"
    return [head, "", fence + "text", body, fence]


def _frame_lines(frame: Frame, plan: TextPlan | None, cut: int, *, full: bool) -> list[str]:
    if frame["status"] != "ok":
        head = f"#### {_t(frame['ms'])} not described (status {frame['status']})"
        return [head, "", f"- Image: {frame['file']}", ""]
    lines = [f"#### {_t(frame['ms'])} {frame['kind']}: {frame['title']}", ""]
    has_text = bool(frame["text"].strip())
    # a frame whose text was all launcher popup: its description and motion describe the popup
    if full or not (has_text or cut):
        lines.append(f"- Description: {frame['description']}")
        if frame["motion"]:
            lines.append(f"- Motion: {frame['motion']}")
    lines.append(f"- Image: {frame['file']}")
    if cut:
        noun = "1 line" if cut == 1 else f"{cut} lines"
        lines.append(f"- Launcher popup: {noun} of on-screen text left out")
    if has_text:
        lines += _text_lines(frame, None if full else plan)
    lines.append("")
    return lines


def _strip_popups(frames: dict[int, Frame]) -> dict[int, int]:
    """Cut the launcher popup out of each frame's text, in place; ms -> non-blank lines cut."""
    cuts: dict[int, int] = {}
    for ms, frame in frames.items():
        frame["text"], cut = strip_launcher(frame["text"])
        if cut:
            cuts[ms] = cut
    return cuts


def _unique_frames(scene: Scene, frames: dict[int, Frame]) -> list[Frame]:
    unique = [
        frames[ms] for ms in scene["frames"] if ms in frames and frames[ms]["duplicate_of"] is None
    ]
    return sorted(unique, key=lambda f: f["ms"])


def _part_plans(part: Part, frames: dict[int, Frame]) -> dict[int, TextPlan]:
    """Text plan of every described frame with text of a part, in the order the file prints them."""
    sequence: list[tuple[int, str, str]] = []
    listed: set[int] = set()
    for scene in part.scenes:
        for frame in _unique_frames(scene, frames):
            if frame["ms"] in listed or frame["status"] != "ok" or not frame["text"].strip():
                continue
            listed.add(frame["ms"])
            sequence.append((frame["ms"], frame["kind"], frame["text"]))
    return plan_texts(sequence)


def _scene_lines(
    scene: Scene,
    frames: dict[int, Frame],
    segments: list[Segment],
    events: list[SoundEvent],
    plans: dict[int, TextPlan],
    cuts: dict[int, int],
    *,
    full: bool,
) -> list[str]:
    span = f"{fmt_time(scene['start_ms'])} to {fmt_time(scene['end_ms'])}"
    lines = [
        f"## Scene {scene['n']}: {scene['title']} {_t(scene['start_ms'])}",
        "",
        f"Time: {span} | Kind: {scene['kind']}",
        "",
        scene["summary"] or "(no summary)",
        "",
        "### Transcript",
        "",
    ]
    paragraphs = _transcript_paragraphs(segments)
    for paragraph in paragraphs or ["(no speech in this scene)"]:
        lines += [paragraph, ""]
    lines += ["### Frames", ""]
    unique = _unique_frames(scene, frames)
    if not unique:
        lines += ["(no frames in this scene)", ""]
    for frame in unique:
        lines += _frame_lines(frame, plans.get(frame["ms"]), cuts.get(frame["ms"], 0), full=full)
    if events:
        lines += ["### Sounds", ""]
        lines += [
            f"- {_t(e['start_ms'])} {e['label']} "
            f"(score {e['score']:.2f}, until {fmt_time(e['end_ms'])})"
            for e in events
        ]
        lines.append("")
    return lines


def _job_dir(job: Job) -> str:
    return job.dir.resolve().as_posix()


_PART_VERIFY = (
    "On-screen text is read from the picture by a local model and can be wrong, most of all in "
    "code and commands (an operator, a quote, an address). Before quoting text marked "
    '"verify before quoting", check it on the screen: `analyze-video-axi frame {id} --at <time>` '
    "(add `--crop x,y,w,h` to zoom in)."
)
_PART_REPEATS = (
    "A frame whose on-screen text was already printed in this part shows only its new lines and "
    "the frame to look at; `export --full` prints everything."
)
_INDEX_VERIFY = (
    "- Check before quoting: on-screen text is read by a local model and can be wrong, most of "
    'all in code and commands. Check text marked "verify before quoting" with '
    "`analyze-video-axi frame {id} --at <time>` (add `--crop x,y,w,h` to zoom in)"
)
_INDEX_REPEATS = (
    "- Repeated on-screen text is printed once per part; `export --full` prints everything"
)


def _part_file(
    part: Part,
    total: int,
    job: Job,
    filename: str,
    frames: dict[int, Frame],
    owned: dict[int, tuple[list[Segment], list[SoundEvent]]],
    cuts: dict[int, int],
    *,
    full: bool,
) -> str:
    span = f"{_t(part.start_ms)} to {_t(part.end_ms)}"
    lines = [
        f"# Part {part.n} of {total}: {filename}",
        "",
        f"Time range: {span}",
        "Cite sources in notes with the [t=H:MM:SS] markers below.",
        f"Frame images: each `Image:` path is relative to {_job_dir(job)}/",
        _PART_VERIFY.format(id=job.id),
    ]
    if not full:
        lines.append(_PART_REPEATS)
    lines.append("")
    plans = {} if full else _part_plans(part, frames)
    for scene in part.scenes:
        segments, events = owned.get(scene["n"], ([], []))
        lines += _scene_lines(scene, frames, segments, events, plans, cuts, full=full)
    return "\n".join(lines).rstrip("\n") + "\n"


def _index_file(
    job: Job,
    filename: str,
    duration_ms: int,
    parts: list[Part],
    names: list[str],
    dead: int,
    *,
    full: bool,
) -> str:
    lines = [
        f"# Source pack: {filename}",
        "",
        f"- Job: {job.id}",
        f"- Duration: {fmt_time(duration_ms)}",
        f"- Parts: {len(parts)}",
        f"- Dead-air ranges skipped: {dead}",
        "- Citation format: [t=H:MM:SS] is a position in the original video file",
        f"- Frame images: each `Image:` path in a part is relative to {_job_dir(job)}/",
        _INDEX_VERIFY.format(id=job.id),
    ]
    if not full:
        lines.append(_INDEX_REPEATS)
    lines += [
        "",
        "## Parts",
        "",
    ]
    for part, name in zip(parts, names, strict=True):
        length = fmt_time(part.end_ms - part.start_ms)
        lines += [
            f"### Part {part.n}: {name}",
            "",
            f"- Time: {_t(part.start_ms)} to {_t(part.end_ms)} (length {length})",
            "- Scenes:",
        ]
        lines += [f"  - Scene {s['n']} {_t(s['start_ms'])} {s['title']}" for s in part.scenes]
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_pack(job: Job, *, full: bool = False) -> dict[str, str]:
    """Return `{relative path: text}` for index.md and every part of an indexed job."""
    manifest = job.manifest()
    state = manifest["stages"].get("scenes")
    status = state["status"] if state else "unknown"
    if status != "done":
        raise CliError(
            f"scenes stage is {status}; the job is not fully indexed",
            help=[
                f"Run `analyze-video-axi show {job.id}` to see the state of every stage",
                "Run `analyze-video-axi index <video>` to resume the job, then export again",
            ],
        )
    scenes = job.load_scenes()["scenes"]
    if not scenes:
        raise CliError(
            "the job has no scenes to export",
            help=[f"Run `analyze-video-axi show {job.id}` to see the state of every stage"],
        )
    frames = {f["ms"]: f for f in job.load_frames()["frames"]}
    cuts = _strip_popups(frames) if not full else {}
    dead = job.load_deadair()["dead"] if job.path("deadair").exists() else []
    transcript = job.load_transcript()["segments"] if job.path("transcript").exists() else []
    sounds = job.load_sounds()["events"] if job.path("sounds").exists() else []

    ordered = sorted(scenes, key=lambda s: s["start_ms"])
    owned: dict[int, tuple[list[Segment], list[SoundEvent]]] = {s["n"]: ([], []) for s in ordered}
    for seg in sorted(transcript, key=lambda s: s["start_ms"]):
        owned[ordered[_owner(ordered, seg["start_ms"])]["n"]][0].append(seg)
    for event in sorted(sounds, key=lambda e: e["start_ms"]):
        owned[ordered[_owner(ordered, event["start_ms"])]["n"]][1].append(event)

    groups = split_parts(ordered, dead)
    parts = [Part(i, group) for i, group in enumerate(groups, start=1)]
    width = max(2, len(str(len(parts))))
    names = [f"parts/{p.n:0{width}d}.md" for p in parts]

    duration = manifest["media"]["duration_ms"] if manifest["media"] else ordered[-1]["end_ms"]
    pack = {
        "index.md": _index_file(
            job, manifest["source"]["filename"], duration, parts, names, len(dead), full=full
        )
    }
    for part, name in zip(parts, names, strict=True):
        pack[name] = _part_file(part, len(parts), job, name, frames, owned, cuts, full=full)
    return pack


def run(args: argparse.Namespace) -> Payload:
    if not args.out:
        raise CliError(
            "export needs --out <dir>",
            help=[f"Run `analyze-video-axi export {args.job} --out <dir>`"],
            code=2,
        )
    job = store.open_job(args.job)
    full = bool(args.full)
    pack = build_pack(job, full=full)  # fails before anything is written
    out = Path(args.out).resolve()
    written = write_pack(out, job.id, pack, force=bool(args.force))
    rows = [{"file": rel, "tokens": est_tokens(text)} for rel, text in pack.items()]
    total_tokens = est_tokens("".join(pack.values()))
    n_parts = len(pack) - 1
    status = "written" if written else "already up to date"
    data: dict[str, Any] = {
        "job": job.id,
        "out": str(out),
        "status": status,
        "parts": n_parts,
        "written": len(written),
        "tokens": total_tokens,
        "files": rows,
    }
    help_lines = [
        f"Read {(out / 'index.md').as_posix()} first, then one part file at a time",
        "Run `analyze-video-axi setup --skill` for the workflow that turns a pack into notes",
        "Check code and commands on the screen before quoting them: "
        f"`analyze-video-axi frame {job.id} --at <time>`",
    ]
    if not full:
        help_lines.append(
            f"Run `analyze-video-axi export {job.id} --out {out.as_posix()} --full` "
            "for every frame's description, motion and whole text"
        )
    return Payload(data=data, rows_key="files", total=len(rows), help=help_lines)
