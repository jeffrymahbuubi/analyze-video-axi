"""Describe stage: one vision-model call per chunk of unique keyframes.

Each answer holds kind, title, description, on-screen text and motion. Frames go in chunks of
`BATCH_SIZE` (1 on the CPU); frames.json is saved after every chunk. The frames still to do are
taken smallest keyframe file first (`batch_order`): a call lasts as long as its longest answer and
file size follows the amount of text. frames.json itself stays in time order.

Descriptions come from the pixels alone, and the prompt says so (`GROUNDING`): the model must not
guess what is not on screen (what produced it, what a counter stands for, the language of code that
no file name or status bar names), writes "unreadable" for what is too small to read, and names a
file or page only by the active tab or the window title (the first runs invented such context).
`bench/faith.py` measures the effect; the wording is a constant and the answer shape stays as is.

A keyframe with `same_as` shows a screen described earlier and is not sent to the model: the
sources come first, then `stages/reuse.py` copies kind, title, description and text, with an empty
motion (such a frame has no active interval). If its source failed, the frame is described itself.

When the interval after a keyframe shows activity, up to 6 evenly spaced low-resolution strip
frames join the keyframe in its call so the model can say what changes. Model output is untrusted
text: it is parsed defensively and never executed.

Two prompt variants exist, chosen by the job's model (`models.VLM_CHOICES`): `p2c` (the 4B model;
its strings never change) and `p3` (the opt-in 8B). They differ only in the motion rule of the
interval prompt. The 8B copies the first image into `motion` unless the rule forbids the empty
string, and then answers "no visible change"; the code stores that as an empty motion (ADR 0004).

An answer that is flawed but usable (invalid backslash escapes, stray characters after the object,
or cut off inside the text by the loop guard or the answer limit) is salvaged by the parser and
stored as `ok`; only an answer without a usable kind, title and description is asked again, and
fails when the second answer is just as unusable.
"""

import json
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from analyze_video_axi import backends, models
from analyze_video_axi.contracts import (
    KINDS,
    CliError,
    Frame,
    Frames,
    Job,
    StageContext,
    StageResult,
)
from analyze_video_axi.media.dedup import ACTIVITY_MIN
from analyze_video_axi.stages import reuse

MAX_STRIP_FRAMES = 6
BATCH_SIZE = 8  # frames per model call on a GPU
BATCH_MAX = 16  # largest accepted override; keeps a re-described slice within 25 frames
BATCH_ENV = "ANALYZE_VIDEO_AXI_DESCRIBE_BATCH"
# TEXT_LIMIT is 4000 chars (~1000 tokens): with 384 a full code screen was cut off mid-answer.
MAX_NEW_TOKENS = 1024
TITLE_LIMIT = 80
DESCRIPTION_LIMIT = 1500
TEXT_LIMIT = 4000
MOTION_LIMIT = 300
TEXT_CUT_MARK = "[text cut off]"  # last line of a text that was cut off (loop or token limit)
TRIM_MAX_PERIOD = 1200  # longest repeating unit (characters) trimmed: a block of code lines
TRIM_MIN_REPEATS = 3  # a repeated tail needs at least this many periods...
TRIM_MIN_RUN = 24  # ...and at least this many characters
TRIM_LONG_PERIOD = 64  # characters: from this period on, two periods plus TRIM_MIN_RUN are enough

_DECODER = json.JSONDecoder(strict=False)  # strict=False: raw line breaks inside a string are ok
# A valid JSON escape pair (kept as it is) or a stray backslash (doubled).
_ESCAPE = re.compile(r'(\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))|\\')
_KEY = re.compile(r'\s*,?\s*"(\w+)"\s*:\s*')
_STRIP_NAME = re.compile(r"^s(\d{8})\.jpg$")
_Item = tuple[Frame, list[Path], str]  # frame, images to send, prompt

# Part of both prompts, after their first sentence: the model reports only what the pixels show.
GROUNDING = (
    "Report only what is on screen: never guess what produced it (such as a CI system), what a "
    "number means, or a language no file name shows.\n"
)


def _shape(motion_rule: str) -> str:
    """The answer format. `motion` comes before the long `text` so it is never crowded out."""
    return (
        'Answer with one JSON object and nothing else, in this shape: {"kind": "...", '
        '"title": "...", "description": "...", "motion": "...", "text": "..."}\n'
        "- kind: the main content of the screen, exactly one of: " + ", ".join(KINDS) + ". "
        "Ignore a small webcam box; a slide shown in a browser is slide.\n"
        "- title: at most 8 words; name a file or page only by the active tab or window title.\n"
        "- description: two or three sentences on what is visible, names and numbers as shown.\n"
        + motion_rule
        + "- text: the readable on-screen text, copied exactly (code identifiers, commands, "
        "headings), as ONE JSON string (not a list) with each line separated by \\n. Empty "
        "string if none.\n"
    )


_PROMPT_KEYFRAME = (
    "You see one keyframe of a screen recording.\n"
    + GROUNDING
    + _shape('- motion: always an empty string "".\n')
)
_MOTION_DEFAULT = (
    "- motion: one sentence on what changes across the later frames, naming any new slide, "
    "window, file or output as shown there. Never say nothing changes if a later frame "
    'differs; "" only if all later frames look the same.\n'
)
# The 8B variant: the empty string is not offered, so the model looks at every later frame.
_MOTION_REQUIRED = (
    "- motion: one or two sentences, never empty, on what happens across the later frames: "
    "how the last later frame differs from the first image, and any other slide, window, "
    "file, page or new command output shown on the way (name it exactly as shown there), "
    "or code being typed or the page scrolling. The screen changed in this interval, so "
    'look at every later frame; write "no visible change" only if all of them look exactly '
    "like the first image.\n"
)
NO_CHANGE = "no visible change"  # this motion answer is stored as ""


def _interval_prompt(motion_rule: str) -> str:
    return (
        "You see one keyframe of a screen recording (the first image), followed by @N@ later "
        "low-resolution frames from the time until the next keyframe, in time order.\n"
        + GROUNDING
        + "Describe the first image only for kind, title, description and text.\n"
        + _shape(motion_rule)
    )


_PROMPT_INTERVAL = _interval_prompt(_MOTION_DEFAULT)
_PROMPT_INTERVAL_REQUIRED = _interval_prompt(_MOTION_REQUIRED)
PROMPT_DEFAULT = "p2c"
PROMPT_MOTION_REQUIRED = "p3"
PROMPTS = (PROMPT_DEFAULT, PROMPT_MOTION_REQUIRED)
_RETRY_NOTE = (
    "\nYour previous answer was not valid JSON. Reply with the JSON object only: no markdown, no "
    "explanation, every value a single string with quotes and line breaks escaped."
)


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip()


def _as_text(value: Any) -> str | None:
    """A string field; a list of strings is joined by newlines; anything else is invalid."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        items = cast(list[Any], value)
        if all(isinstance(item, str) for item in items):
            return "\n".join(cast(list[str], items))
    return None


def _double_stray(match: re.Match[str]) -> str:
    return match.group(1) or "\\\\"


def _read_fields(text: str) -> tuple[dict[str, Any], bool]:
    """The leading `"key": value` pairs of an object that is not closed (`text` starts at `{`).

    Stops at the first key or value that does not decode. A `text` value cut inside its string is
    kept as the partial string, without its trailing repeated run. The flag says that the text is
    cut off (it is not when the `text` value decoded completely).
    """
    data: dict[str, Any] = {}
    pos = 1
    complete = False
    while match := _KEY.match(text, pos):
        key = match.group(1)
        try:
            data[key], pos = _DECODER.raw_decode(text, match.end())
            complete = complete or key == "text"
        except ValueError:
            if key == "text" and text.startswith('"', match.end()):
                try:  # after the escape repair the rest cannot end in half an escape
                    partial: str = json.loads('"' + text[match.end() + 1 :] + '"', strict=False)
                except ValueError:
                    break
                data["text"] = _trim_repeat(partial)
            break
    return data, not complete


def _trim_repeat(text: str) -> str:
    """Cut the repeated run at the end of `text` down to one period (a loop the model fell into).

    A run counts when it has at least TRIM_MIN_REPEATS periods and TRIM_MIN_RUN characters, or,
    for a period of at least TRIM_LONG_PERIOD characters, two periods and TRIM_MIN_RUN characters
    (the loop guard stops a long block after two copies and a part of a third). The run also
    covers the characters in front of it that happen to match, so the cut may fall inside a word;
    it then moves on to the next whitespace if that is within one period.
    """
    keep, kept_period = len(text), 0
    longest = max(len(text) // TRIM_MIN_REPEATS, (len(text) - TRIM_MIN_RUN) // 2)
    for period in range(1, min(TRIM_MAX_PERIOD, longest) + 1):
        start = len(text) - period
        while start > 0 and text[start - 1] == text[start - 1 + period]:
            start -= 1
        copies = TRIM_MIN_REPEATS * period
        if period >= TRIM_LONG_PERIOD:
            copies = min(copies, 2 * period + TRIM_MIN_RUN)
        if len(text) - start >= max(copies, TRIM_MIN_RUN) and start + period < keep:
            keep, kept_period = start + period, period
    if keep < len(text) and not (text[keep - 1].isspace() or text[keep].isspace()):
        for end in range(keep, min(len(text), keep + kept_period)):
            if text[end].isspace():
                return text[:end]
    return text[:keep]


def _read_object(raw: str) -> tuple[dict[str, Any], bool] | None:
    """The first object of a model answer, read leniently, and whether its text is cut off."""
    start = raw.find("{")
    if start < 0:
        return None
    body = raw[start:]
    repaired = _ESCAPE.sub(_double_stray, body)
    for candidate in (body, repaired):
        try:
            loaded, _ = _DECODER.raw_decode(candidate)
        except ValueError:
            continue
        return (cast(dict[str, Any], loaded), False) if isinstance(loaded, dict) else None
    return _read_fields(repaired)


def answer_complete(raw: str) -> bool:
    """True when the first object of `raw` decodes whole (as it is or after the escape repair)."""
    start = raw.find("{")
    if start < 0:
        return False
    body = raw[start:]
    for candidate in (body, _ESCAPE.sub(_double_stray, body)):
        try:
            loaded, _ = _DECODER.raw_decode(candidate)
        except ValueError:
            continue
        return isinstance(loaded, dict)
    return False


def parse_description(raw: str) -> dict[str, str] | None:
    """Parse a model answer into the five fields, or None when kind, title or description fail.

    The object is read from the first `{`; text after it is ignored, invalid backslash escapes
    and raw line breaks inside a string are accepted. An object that is not closed keeps its
    complete leading fields; a text cut off inside its string loses its trailing repeated run and
    ends with the line `TEXT_CUT_MARK` (that line alone when no text was written).

    `kind` outside `KINDS` becomes `other`; `title` is cut to 80 chars. `kind`, `title` and
    `description` are required strings; `text` and `motion` default to an empty string.
    """
    read = _read_object(raw)
    if read is None:
        return None
    data, cut = read
    kind = data.get("kind")
    title = data.get("title")
    description = data.get("description")
    if not (isinstance(kind, str) and isinstance(title, str) and isinstance(description, str)):
        return None
    text = _as_text(data.get("text", ""))
    motion = _as_text(data.get("motion", ""))
    if text is None or motion is None:
        return None
    kind = kind.strip().lower()
    if cut:
        room = TEXT_LIMIT - len(TEXT_CUT_MARK) - 1
        text = _clip(text, room)
        text = f"{text}\n{TEXT_CUT_MARK}" if text else TEXT_CUT_MARK
    return {
        "kind": kind if kind in KINDS else "other",
        "title": _clip(title, TITLE_LIMIT),
        "description": _clip(description, DESCRIPTION_LIMIT),
        "text": _clip(text, TEXT_LIMIT),
        "motion": _clip(motion, MOTION_LIMIT),
    }


def pick_evenly(items: list[int], count: int) -> list[int]:
    """Up to `count` items spread evenly over the sorted list, keeping first and last."""
    if len(items) <= count:
        return list(items)
    step = (len(items) - 1) / (count - 1)
    return [items[round(i * step)] for i in range(count)]


def _strip_times(strip_dir: Path) -> list[int]:
    """Sorted ms of every strip file, or a `CliError` naming the stage that recreates them."""
    times = sorted(
        int(m.group(1)) for p in strip_dir.glob("s*.jpg") if (m := _STRIP_NAME.match(p.name))
    )
    if not times:
        raise CliError(
            "strip frames are missing (the work files were removed or the frames stage did not "
            "write them)",
            help=["Run `analyze-video-axi index <video> --from-stage frames` to recreate them"],
        )
    return times


def _apply(frame: Frame, fields: dict[str, str]) -> None:
    frame["status"] = "ok"
    frame["kind"] = fields["kind"]
    frame["title"] = fields["title"]
    frame["description"] = fields["description"]
    frame["text"] = fields["text"]
    motion = fields["motion"]
    unchanged = motion.strip().lower().removesuffix(".").strip() == NO_CHANGE
    frame["motion"] = "" if unchanged else motion


def _clear(frame: Frame) -> None:
    frame["status"] = "failed"
    frame["kind"] = ""
    frame["title"] = ""
    frame["description"] = ""
    frame["text"] = ""
    frame["motion"] = ""


def _ask(
    vlm: backends.VlmBackend, items: list[_Item], note: str, spent: dict[int, float]
) -> list[_Item]:
    """One batched call for `items`; stores raw and each frame's share of the call time.

    Returns the items whose answer did not parse (the others are already applied).
    """
    started = time.perf_counter()
    raws = vlm.generate_batch(
        [(prompt + note, images) for _, images, prompt in items], max_new_tokens=MAX_NEW_TOKENS
    )
    share = (time.perf_counter() - started) / len(items)
    bad: list[_Item] = []
    for item, raw in zip(items, raws, strict=True):
        frame, images, _ = item
        spent[frame["ms"]] = spent.get(frame["ms"], 0.0) + share
        frame["raw"] = raw
        fields = parse_description(raw)
        if fields is None:
            bad.append(item)
            continue
        _apply(frame, fields)
        if len(images) == 1:  # no interval images were sent: motion is empty by definition
            frame["motion"] = ""
    return bad


def _describe_chunk(vlm: backends.VlmBackend, items: list[_Item]) -> None:
    """One batched call, then one batched retry (stricter note) for the unparseable answers.

    Salvage comes before the retry: `parse_description` keeps what is usable of a flawed answer,
    so only an answer without a kind, title and description is asked again.
    """
    spent: dict[int, float] = {}
    bad = _ask(vlm, items, "", spent)
    if bad:
        bad = _ask(vlm, bad, _RETRY_NOTE, spent)
    for frame, _, _ in bad:
        _clear(frame)
    for frame, _, _ in items:
        frame["seconds"] = round(spent[frame["ms"]], 3)


def batch_size(ctx: StageContext) -> int:
    """Frames per model call: 1 on the CPU, else `BATCH_ENV` (1 to `BATCH_MAX`), else default."""
    if ctx.options["device"] == "cpu":
        return 1
    value = os.environ.get(BATCH_ENV)
    if value is None or value == "":
        return BATCH_SIZE
    if value.isascii() and value.isdigit() and 1 <= int(value) <= BATCH_MAX:
        return int(value)
    raise CliError(
        f"{BATCH_ENV} must be a whole number from 1 to {BATCH_MAX}, got {value!r}",
        help=[f"Set {BATCH_ENV} to a number from 1 to {BATCH_MAX}, or unset it"],
        code=2,
    )


def prompt_for(image_count: int, variant: str = PROMPT_DEFAULT) -> str:
    """The stage prompt for one keyframe sent as `image_count` images (keyframe + strips).

    `variant` (`PROMPTS`) only changes the motion rule of the interval prompt; one image always
    gets the shared keyframe prompt. An unknown variant is a `ValueError`.
    """
    if variant not in PROMPTS:
        raise ValueError(f"unknown prompt variant {variant!r}: use one of {', '.join(PROMPTS)}")
    if image_count > 1:
        base = _PROMPT_INTERVAL_REQUIRED if variant == PROMPT_MOTION_REQUIRED else _PROMPT_INTERVAL
        return base.replace("@N@", str(image_count - 1))
    return _PROMPT_KEYFRAME


def strip_times_of(job: Job) -> list[int]:
    """Sorted ms of the strip frames of `job`; `CliError` when there are none."""
    return _strip_times(job.strip_path(0).parent)


def interval_strips(frame: Frame, strip_times: Sequence[int]) -> list[int]:
    """ms of the strip frames the stage sends with `frame`; [] when its interval is not active."""
    if frame["activity"] < ACTIVITY_MIN:
        return []
    inside = [t for t in strip_times if frame["ms"] <= t < frame["end_ms"]]
    return pick_evenly(inside, MAX_STRIP_FRAMES)


def describe_items(
    vlm: backends.VlmBackend,
    entries: Sequence[tuple[Frame, Sequence[Path]]],
    *,
    prompt: str = PROMPT_DEFAULT,
) -> None:
    """One batched call plus the retry for frames that need not belong to a job."""
    if entries:
        _describe_chunk(
            vlm, [(f, list(images), prompt_for(len(images), prompt)) for f, images in entries]
        )


def batch_order(job_dir: Path, frames: Sequence[Frame]) -> list[Frame]:
    """`frames` sorted by (size in bytes of job_dir / frame["file"], frame["ms"]).

    A missing file has size 0. Returns a new list; the frames are not copied.
    """

    def key(frame: Frame) -> tuple[int, int]:
        try:
            size = (job_dir / frame["file"]).stat().st_size
        except OSError:
            size = 0
        return size, frame["ms"]

    return sorted(frames, key=key)


def _describe_pass(
    ctx: StageContext, vlm: backends.VlmBackend, doc: Frames, todo: Sequence[Frame], done: int
) -> int:
    """Describe `todo` in chunks, saving after each; returns `done` plus the frames handled."""
    job = ctx.job
    strip_times: list[int] | None = None
    variant = models.vlm_choice(models.vlm_name(ctx.options)).prompt
    total = sum(1 for f in doc["frames"] if f["duplicate_of"] is None)
    size = batch_size(ctx)
    ordered = batch_order(job.dir, todo)
    for first in range(0, len(ordered), size):
        chunk = ordered[first : first + size]
        items: list[_Item] = []
        for frame in chunk:
            path = job.dir / frame["file"]
            images = [path]
            if frame["activity"] >= ACTIVITY_MIN:
                if strip_times is None:
                    strip_times = _strip_times(job.strip_path(0).parent)
                images += [job.strip_path(t) for t in interval_strips(frame, strip_times)]
            if not path.exists():
                _clear(frame)
                frame["raw"] = f"frame file missing: {frame['file']}"
                continue
            items.append((frame, images, prompt_for(len(images), variant)))
        if items:
            _describe_chunk(vlm, items)
        done += len(chunk)
        ctx.progress(done, total)
        job.save("frames", doc)  # a kill loses at most the chunk being described
    return done


def run(ctx: StageContext) -> StageResult:
    job = ctx.job
    doc: Frames = job.load_frames()
    unique = [f for f in doc["frames"] if f["duplicate_of"] is None]
    todo = reuse.first_pass(unique)
    first_round = bool(todo)
    if not todo:  # a kill before the copies were made, or only failed sources left
        todo = reuse.copy_round(job, doc, unique)
    if not todo:
        return StageResult(items=len(unique), failed=0, note="all frames already described")
    batch_size(ctx)  # a bad override stops the stage before the model loads
    vlm = backends.get_vlm(ctx.options["device"], model=models.vlm_name(ctx.options))
    done = sum(1 for f in unique if f["status"] == "ok")
    ctx.progress(done, len(unique))
    try:
        done = _describe_pass(ctx, vlm, doc, todo, done)
        if first_round:  # frames of a failed source are described themselves
            again = reuse.copy_round(job, doc, unique)
            if (final := len(unique) - len(again)) > done:
                ctx.progress(final, len(unique))
            _describe_pass(ctx, vlm, doc, again, final)
    finally:
        job.save("frames", doc)  # keeps finished frames when the model fails midway
        vlm.close()
    failed = sum(1 for f in unique if f["status"] == "failed")
    return StageResult(items=len(unique) - failed, failed=failed, note=reuse.note_of(unique))
