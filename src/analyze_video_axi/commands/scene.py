"""`scene <job> <n>`: one scene in detail (frames, transcript text, sound events)."""

import argparse
from typing import Any

from analyze_video_axi.commands.scenes import (
    CLI,
    fmt_dur,
    frames_of_scene,
    image_path,
    scene_by_number,
)
from analyze_video_axi.contracts import (
    DETAIL_TEXT_LIMIT,
    CliError,
    Job,
    Payload,
    fmt_time,
    overlaps,
    truncate,
)
from analyze_video_axi.store import open_job

SUMMARY = "Show one scene: summary, frames with image paths, transcript and sound events"
_EPILOG = f"""\
examples:
  {CLI} scene <job> 12
  {CLI} scene <job> 12 --full
"""


def configure(parser: argparse.ArgumentParser) -> None:
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = _EPILOG
    parser.add_argument("job", help="job id or a unique prefix of it (see `jobs`)")
    parser.add_argument("n", type=int, help="scene number, from 1 (see `scenes`)")
    parser.add_argument(
        "--full",
        action="store_true",
        help=f"do not truncate text at {DETAIL_TEXT_LIMIT} characters (the budget still applies)",
    )


def _transcript_text(job: Job, lo: int, hi: int) -> str:
    try:
        segments = job.load_transcript()["segments"]
    except CliError as exc:
        return f"(not available: {exc.message})"
    text = " ".join(
        s["text"].strip() for s in segments if overlaps(s["start_ms"], s["end_ms"], lo, hi)
    )
    return text or "(no speech in this scene)"


def run(args: argparse.Namespace) -> Payload:
    full: bool = args.full
    job = open_job(args.job)
    scene = scene_by_number(job, args.n)
    lo, hi = scene["start_ms"], scene["end_ms"]
    limit = None if full else DETAIL_TEXT_LIMIT

    frames = frames_of_scene(scene, job.load_frames())
    frame_rows = [
        {
            "t": fmt_time(f["ms"]),
            "kind": f["kind"],
            "title": f["title"],
            "motion": f["motion"],
            "path": image_path(job, f),
        }
        for f in frames
    ]

    transcript = _transcript_text(job, lo, hi)
    shown_transcript = truncate(transcript, limit)
    summary = truncate(scene["summary"], limit)

    try:
        events = job.load_sounds()["events"]
    except CliError:
        events = []
    sound_rows = [
        {
            "start": fmt_time(e["start_ms"]),
            "end": fmt_time(e["end_ms"]),
            "label": e["label"],
            "score": round(e["score"], 2),
        }
        for e in events
        if overlaps(e["start_ms"], e["end_ms"], lo, hi)
    ]

    data: dict[str, Any] = {
        "job": job.id,
        "source": str(job.path("scenes")),
        "scene": scene["n"],
        "start": fmt_time(lo),
        "end": fmt_time(hi),
        "dur": fmt_dur(hi - lo),
        "kind": scene["kind"],
        "title": scene["title"],
        "summary": summary,
        "frames": frame_rows,
        "transcript": shown_transcript,
        "sounds": sound_rows,
    }

    help_lines: list[str] = []
    if shown_transcript != transcript or summary != scene["summary"]:
        help_lines.append(
            f"Run `{CLI} scene {job.id} {scene['n']} --full` for the untruncated text"
        )
    return Payload(data=data, help=help_lines)
