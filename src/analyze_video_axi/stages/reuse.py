"""Answers reused by the describe stage: a frame with `same_as` takes an earlier frame's answer.

The frames stage marks a keyframe that shows a screen already described earlier (`same_as`: ms of
that frame). The describe stage asks the model only for the other frames (`first_pass`), then
copies the answers (`copy_answers`). A frame whose source failed is returned to be described by
the model itself, so one bad source cannot fail many frames.
"""

from collections.abc import Sequence

from analyze_video_axi.contracts import Frame, Frames, Job


def _source_of(frame: Frame, by_ms: dict[int, Frame]) -> Frame | None:
    """The frame in `by_ms` whose answer `frame` holds; None without `same_as` or source."""
    same_as = frame.get("same_as")
    return None if same_as is None else by_ms.get(same_as)


def first_pass(unique: Sequence[Frame]) -> list[Frame]:
    """Frames to describe by the model first: not `ok`, and without a source among `unique`."""
    by_ms = {f["ms"]: f for f in unique}
    return [f for f in unique if f["status"] != "ok" and _source_of(f, by_ms) is None]


def copy_answers(unique: Sequence[Frame]) -> list[Frame]:
    """Copy the answer of the source into each frame that waits for it.

    The copy takes kind, title, description and text; status `ok`, motion `""`, raw `""` (no model
    answer exists for it) and seconds 0.0. A frame whose source is not `ok` is left as it is and
    returned: it must be described itself. Frames that are `ok` are not touched.
    """
    by_ms = {f["ms"]: f for f in unique}
    again: list[Frame] = []
    for frame in unique:
        source = _source_of(frame, by_ms)
        if frame["status"] == "ok" or source is None:
            continue
        if source["status"] != "ok":
            again.append(frame)
            continue
        frame["kind"] = source["kind"]
        frame["title"] = source["title"]
        frame["description"] = source["description"]
        frame["text"] = source["text"]
        frame["status"] = "ok"
        frame["motion"] = ""
        frame["raw"] = ""
        frame["seconds"] = 0.0
    return again


def is_copy(frame: Frame) -> bool:
    """True for a frame that holds a copied answer (no model answer of its own)."""
    return frame.get("same_as") is not None and frame["status"] == "ok" and frame["raw"] == ""


def copy_round(job: Job, doc: Frames, unique: Sequence[Frame]) -> list[Frame]:
    """`copy_answers`, then save `doc` when an answer was copied; returns the frames left."""
    before = sum(1 for f in unique if f["status"] == "ok")
    again = copy_answers(unique)
    if sum(1 for f in unique if f["status"] == "ok") != before:
        job.save("frames", doc)
    return again


def note_of(unique: Sequence[Frame]) -> str:
    """The stage note: how many frames hold a copied answer ("" when none)."""
    copies = sum(1 for f in unique if is_copy(f))
    return f"{copies} frames reuse an earlier answer" if copies else ""
