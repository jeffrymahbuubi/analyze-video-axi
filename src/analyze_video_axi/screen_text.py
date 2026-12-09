"""Decide how a part of the export pack prints each frame's on-screen text.

The text of a frame is compared with the frames before it, line by line, never as a whole block:
a slide that builds up row by row must keep every row in place. Standard library only.
"""

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

CODE_KINDS: tuple[str, ...] = ("code", "terminal")

_QUOTES = {ord(c): "'" for c in "`\"'\u2018\u2019\u201c\u201d\u00b4"}
_DASHES = {cp: "-" for cp in (*range(0x2010, 0x2016), 0x2212)}
_FOLD = {**_QUOTES, **_DASHES}


def line_key(line: str) -> str:
    """Compare-key of a line: equal for readings that differ only in case, spacing, quote or dash.

    Operators, punctuation and digits stay, so `||` and `&&` or `1.5` and `15` stay different.
    A blank line has the key "".
    """
    # translate before NFKC (it turns U+00B4 into a space plus an accent) and after (it maps
    # fullwidth quotes and some dashes to the plain ones)
    text = unicodedata.normalize("NFKC", line.translate(_FOLD)).translate(_FOLD).casefold()
    return "".join(text.split())


@dataclass(frozen=True)
class TextPlan:
    mode: Literal["whole", "new", "same"]
    new_lines: tuple[str, ...]  # mode "new": the lines to print, unchanged, in order; else ()
    ref_ms: int | None  # mode "new"/"same": the frame to point to; "whole": None


def _distinct_lines(text: str) -> list[tuple[str, str]]:
    """(key, line) of each distinct non-blank line, at its first occurrence."""
    found: dict[str, str] = {}
    for line in text.splitlines():
        key = line_key(line)
        if key and key not in found:
            found[key] = line
    return list(found.items())


def plan_texts(frames: Sequence[tuple[int, str, str]]) -> dict[int, TextPlan]:
    """`frames` = (ms, kind, text) of one part's described frames with text, in time order.

    A frame with no new line gets a pointer. A code or terminal frame with fewer than half of its
    distinct lines new gets its new lines only. Every other frame is printed whole. After a frame
    all its lines count as seen, so every line is printed at least once in the part.
    """
    seen: set[str] = set()
    printers: dict[str, list[int]] = {}  # key -> positions of the frames that printed it
    order: list[int] = []  # ms of the frames in the order given
    plans: dict[int, TextPlan] = {}
    for pos, (ms, kind, text) in enumerate(frames):
        order.append(ms)
        keyed = _distinct_lines(text)
        new = [(key, line) for key, line in keyed if key not in seen]
        repeated = [key for key, _ in keyed if key in seen]
        total = len(keyed)
        mode: Literal["whole", "new", "same"]
        if total and not new:
            mode = "same"
        elif new and kind in CODE_KINDS and 2 * len(new) < total:
            mode = "new"
        else:
            mode = "whole"
        ref: int | None = None
        if mode != "whole":
            votes: dict[int, int] = {}
            for key in repeated:
                for owner in printers[key]:
                    votes[owner] = votes.get(owner, 0) + 1
            ref = order[max(votes, key=lambda p: (votes[p], p))]
        new_lines = tuple(line for _, line in new) if mode == "new" else ()
        plans[ms] = TextPlan(mode, new_lines, ref)
        printed = [key for key, _ in new] if mode == "new" else [k for k, _ in keyed]
        if mode == "same":
            printed = []
        for key in printed:
            printers.setdefault(key, []).append(pos)
        seen.update(key for key, _ in keyed)
    return plans
