"""`search <job> <query>`: find words across speech, on-screen text, visuals, sounds and scenes."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from analyze_video_axi.commands.transcript import (
    BIN,
    add_list_flags,
    lenient_scenes,
    paging_help,
    quote,
    read_paging,
    scene_at,
)
from analyze_video_axi.contracts import CliError, Job, Payload, fmt_time
from analyze_video_axi.store import open_job

SUMMARY = "Search speech, on-screen text, visuals, sounds and scene titles"
SOURCES = ("speech", "text", "visual", "sound", "scene")
DEFAULT_LIMIT = 20
SNIPPET_MAX = 200

_EXAMPLES = """\
examples:
  analyze-video-axi search <job> retry
  analyze-video-axi search <job> "parse function" --in speech,text
  analyze-video-axi search <job> applause --in sound --limit 5
"""


@dataclass(frozen=True)
class _Entry:
    ms: int
    match: str  # the text the query words must occur in
    shown: str  # the text the snippet is cut from
    scene: int | None = None  # set when the entry is itself a scene


def configure(parser: argparse.ArgumentParser) -> None:
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = _EXAMPLES
    parser.add_argument("job", help="job id or a unique prefix of at least 4 characters")
    parser.add_argument("query", nargs="+", help="words to find; every word must occur (any case)")
    parser.add_argument(
        "--in",
        dest="sources",
        metavar="A,B",
        help=f"restrict the sources, any of: {', '.join(SOURCES)} (default: all)",
    )
    add_list_flags(parser, DEFAULT_LIMIT, ())


def run(args: argparse.Namespace) -> Payload:
    words = [w.casefold() for q in args.query for w in str(q).split()]
    if not words:
        raise CliError("the query is empty", help=[f"Use `{BIN} search <job> <words>`"], code=2)
    limit, offset = read_paging(args)
    selected = _read_sources(args.sources)

    job = open_job(args.job)
    scenes = lenient_scenes(job)
    hits: list[tuple[int, int, str, int | None, str]] = []  # (ms, source rank, source, scene, text)
    counts: dict[str, int] = {}
    unavailable: list[str] = []
    first_error: CliError | None = None
    for source in selected:
        try:
            entries = _LOADERS[source](job)
        except CliError as exc:
            first_error = first_error or exc
            unavailable.append(f"{source}: {exc.message}")
            continue
        found = [e for e in entries if all(w in e.match.casefold() for w in words)]
        counts[source] = len(found)
        for entry in found:
            scene = entry.scene if entry.scene is not None else scene_at(scenes, entry.ms)
            snippet = _snippet(entry.shown, words[0])
            hits.append((entry.ms, SOURCES.index(source), source, scene, snippet))
    if not counts and first_error is not None:
        raise first_error
    hits.sort(key=lambda h: (h[0], h[1]))

    query = " ".join(str(q) for q in args.query)
    data: dict[str, Any] = {"job": job.id, "query": query, "matches": counts}
    if unavailable:
        data["unavailable"] = unavailable
    if not hits:
        data["note"] = (
            f"0 matches found for {query!r} in job {job.id} (searched: {', '.join(counts)})"
        )
        return Payload(
            data=data, total=0, help=[f"Run `{BIN} scenes {job.id}` to browse the scenes"]
        )

    page = hits[offset : offset + limit]
    data["hits"] = [
        {"t": fmt_time(ms), "in": source, "scene": scene or "", "snippet": snippet}
        for ms, _, source, scene, snippet in page
    ]

    base = f"{BIN} search {job.id} {quote(query)}"
    if args.sources:
        base += f" --in {args.sources}"
    help_lines = paging_help(base, offset, len(page), len(hits), "hits")
    first_ms, _, _, first_scene, _ = page[0]
    if first_scene is not None:
        help_lines.append(
            f"Run `{BIN} scene {job.id} {first_scene}` for the scene of the first hit"
        )
    help_lines.append(
        f"Run `{BIN} transcript {job.id} --from {fmt_time(max(first_ms - 30_000, 0))}"
        f" --to {fmt_time(first_ms + 90_000)}` for the speech around the first hit"
    )
    return Payload(data=data, rows_key="hits", total=len(hits), offset=offset, help=help_lines)


def _read_sources(raw: str | None) -> list[str]:
    if not raw:
        return list(SOURCES)
    names = [n.strip().lower() for n in raw.split(",") if n.strip()]
    unknown = [n for n in names if n not in SOURCES]
    if unknown or not names:
        raise CliError(
            f"unknown source {', '.join(unknown) or raw!r}",
            help=[f"Valid --in sources: {', '.join(SOURCES)}"],
            code=2,
        )
    return [s for s in SOURCES if s in names]


def _snippet(text: str, word: str) -> str:
    """At most `SNIPPET_MAX` chars of `text` (whitespace collapsed) around the first query word."""
    flat = " ".join(text.split())
    if len(flat) <= SNIPPET_MAX:
        return flat
    folded = flat.casefold()
    index = max(folded.find(word), 0) if len(folded) == len(flat) else 0
    start = max(0, index - 60)
    end = min(len(flat), start + SNIPPET_MAX)
    start = max(0, end - SNIPPET_MAX)
    body = flat[start:end]
    if start > 0 and index - start >= 3:
        body = "..." + body[3:]
    if end < len(flat):
        body = body[:-3] + "..."
    return body


# --- sources -------------------------------------------------------------------------------------


def _speech(job: Job) -> list[_Entry]:
    return [_Entry(s["start_ms"], s["text"], s["text"]) for s in job.load_transcript()["segments"]]


def _on_screen_text(job: Job) -> list[_Entry]:
    frames = job.load_frames()["frames"]
    return [
        _Entry(f["ms"], f["text"], f["text"])
        for f in frames
        if f["duplicate_of"] is None and f["text"]
    ]


def _visual(job: Job) -> list[_Entry]:
    entries: list[_Entry] = []
    for frame in job.load_frames()["frames"]:
        text = " ".join(part for part in (frame["description"], frame["motion"]) if part)
        if frame["duplicate_of"] is None and text:
            entries.append(_Entry(frame["ms"], text, text))
    return entries


def _sound(job: Job) -> list[_Entry]:
    return [
        _Entry(e["start_ms"], e["label"], f"{e['label']} ({e['score']:.2f})")
        for e in job.load_sounds()["events"]
    ]


def _scene(job: Job) -> list[_Entry]:
    entries: list[_Entry] = []
    for scene in job.load_scenes()["scenes"]:
        text = f"{scene['title']}: {scene['summary']}" if scene["summary"] else scene["title"]
        entries.append(_Entry(scene["start_ms"], text, text, scene["n"]))
    return entries


_LOADERS: dict[str, Callable[[Job], list[_Entry]]] = {
    "speech": _speech,
    "text": _on_screen_text,
    "visual": _visual,
    "sound": _sound,
    "scene": _scene,
}
