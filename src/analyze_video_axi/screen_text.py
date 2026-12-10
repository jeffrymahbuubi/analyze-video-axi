"""Decide how a part of the export pack prints each frame's on-screen text.

The text of a frame is compared with the frames before it, line by line, never as a whole block:
a slide that builds up row by row must keep every row in place. Standard library only.
"""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

CODE_KINDS: tuple[str, ...] = ("code", "terminal")
NEAR_MIN_LINES = 6  # a slide needs this many distinct lines to count as "one line replaced"
LAUNCHER_GAP = 6  # unknown lines allowed in a row inside a launcher popup
UPGRADE_MIN = 2  # interface lines that must follow an upgrade line that opens a popup block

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


def launcher_key(line: str) -> str:
    """`line_key` reduced to letters and digits: equal for readings that differ in punctuation."""
    return "".join(ch for ch in line_key(line) if ch.isalnum())


# One sign per pattern, searched in each line (spec: "Text that looks like code or commands").
_CODE_SIGNS = (
    r"^\s*\$ \S",  # shell prompt
    r"(?:^|\s)--[A-Za-z][\w-]+",  # long flag
    r"[{}]",  # brace
    r"&&|\|\||=>|->(?=\w)|::|\$\{|\$\(|>&",  # operator
    r"^\s*[\"'][^\"']+[\"']\s*:",  # quoted key
    r"^\s*(?:npx|npm|pnpm|yarn|git|cd|curl|pip|uv|python3?|node|docker|composer|php|cargo|sudo|brew)"
    r"\s+\S",  # command word with an argument
)
_CODE_SIGN = re.compile("|".join(f"(?:{sign})" for sign in _CODE_SIGNS))


def looks_like_code(text: str) -> bool:
    """True when at least one line of `text` holds a sign of code or of a command."""
    return any(_CODE_SIGN.search(line) for line in text.splitlines())


# (first line, interface lines): the first line is the placeholder of the launcher's search field.
# App names and versions between the interface lines differ per user and are not listed. All
# entries come from the Raycast popup seen in stored jobs. Lines are compared by `launcher_key`.
_LAUNCHERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Search for apps and commands...",
        (
            "Upgrade to Raycast v2",
            "Suggestions",
            "Commands",
            "Command",
            "Application",
            "Applications",
            "Install Browser Extension",
            "Install Browser Extension Browser",
            "Browser",
            "Upgrade",
            "Actions",
        ),
    ),
)
LAUNCHERS = tuple(
    (launcher_key(first), frozenset(launcher_key(line) for line in interface))
    for first, interface in _LAUNCHERS
)
_UPGRADE_LINE = re.compile(r"upgradeto[a-z0-9]+v2")  # `Upgrade to <name> v2`, as a launcher_key


def _block_end(keys: list[str], start: int, interface: frozenset[str]) -> tuple[int, int]:
    """(position of the last interface line, interface lines found) of the block opened at `start`.

    Up to `LAUNCHER_GAP` other non-blank lines in a row may lie between interface lines.
    """
    end, found, gap = start, 0, 0
    for pos in range(start + 1, len(keys)):
        if not keys[pos]:
            continue
        if keys[pos] in interface or _UPGRADE_LINE.fullmatch(keys[pos]):
            end, found, gap = pos, found + 1, 0
        else:
            gap += 1
            if gap > LAUNCHER_GAP:
                break
    return end, found


def strip_launcher(text: str) -> tuple[str, int]:
    """(text without the launcher popup block, non-blank lines left out); (text, 0) without one.

    The block runs from the launcher's known first line, or, when the text has none, from an upgrade
    line (`Upgrade to <name> v2`) that at least `UPGRADE_MIN` interface lines follow, to the last
    interface line of that launcher after it. Up to `LAUNCHER_GAP` other non-blank lines in a row
    may lie between interface lines. Lines are compared without regard to case, spacing or
    punctuation. Lines before and after the block stay unchanged. Blank lines at either end of the
    rest go.
    """
    lines = text.splitlines()
    keys = [launcher_key(line) for line in lines]
    for first, interface in LAUNCHERS:
        if first in keys:
            start = keys.index(first)
            end, _ = _block_end(keys, start, interface)
        else:
            for pos, key in enumerate(keys):
                if not _UPGRADE_LINE.fullmatch(key):
                    continue
                end, found = _block_end(keys, pos, interface)
                if found >= UPGRADE_MIN:
                    start = pos
                    break
            else:
                continue
        left = sum(1 for key in keys[start : end + 1] if key)
        kept = [*lines[:start], *lines[end + 1 :]]
        while kept and not kept[0].strip():
            kept.pop(0)
        while kept and not kept[-1].strip():
            kept.pop()
        return "\n".join(kept), left
    return text, 0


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
    distinct lines new gets its new lines only. Another frame gets its one new line only when it is
    an earlier frame with one line replaced: one new line, at least `NEAR_MIN_LINES` distinct
    lines, and the pointer frame printed all its other lines and as many lines as this frame has.
    Every other frame is printed whole. After a frame all its lines count as seen, so every line
    is printed at least once.
    """
    seen: set[str] = set()
    printers: dict[str, list[int]] = {}  # key -> positions of the frames that printed it
    printed_count: list[int] = []  # distinct lines each frame printed, by position
    order: list[int] = []  # ms of the frames in the order given
    plans: dict[int, TextPlan] = {}
    for ms, kind, text in frames:
        order.append(ms)
        keyed = _distinct_lines(text)
        new = [(key, line) for key, line in keyed if key not in seen]
        repeated = [key for key, _ in keyed if key in seen]
        total = len(keyed)
        votes: dict[int, int] = {}
        for key in repeated:
            for owner in printers[key]:
                votes[owner] = votes.get(owner, 0) + 1
        pointer = max(votes, key=lambda p: (votes[p], p)) if votes else None
        code_few = kind in CODE_KINDS and 2 * len(new) < total
        replaced = (  # an earlier frame with one line swapped (not code or terminal)
            len(new) == 1
            and kind not in CODE_KINDS
            and total >= NEAR_MIN_LINES
            and pointer is not None
            and votes[pointer] == len(repeated)
            and printed_count[pointer] == total
        )
        mode: Literal["whole", "new", "same"]
        if total and not new:
            mode = "same"
        elif new and (code_few or replaced):
            mode = "new"
        else:
            mode = "whole"
        ref = order[pointer] if mode != "whole" and pointer is not None else None
        new_lines = tuple(line for _, line in new) if mode == "new" else ()
        plans[ms] = TextPlan(mode, new_lines, ref)
        if mode == "new":
            printed = [key for key, _ in new]
        elif mode == "whole":
            printed = [key for key, _ in keyed]
        else:
            printed = []
        for key in printed:
            printers.setdefault(key, []).append(len(printed_count))
        printed_count.append(len(printed))
        seen.update(key for key, _ in keyed)
    return plans
