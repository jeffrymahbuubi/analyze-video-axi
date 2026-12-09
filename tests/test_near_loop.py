"""The near-repeat rule of the Qwen3-VL backend: `skeleton`, `near_looping`, `loop_criteria`.

CPU only, no model: texts are built here and `decode` is a fake that maps ids to text. The loop
tests use a helper that finds the first prefix of a text that is flagged, so they hold for any
constants. `\\n` in the texts below is the two characters backslash and n, as in a JSON answer.
"""

import time
from collections.abc import Callable

import torch

from analyze_video_axi.backends.torch import vlm

STRIDE = 16  # characters between two coarse checks of a prefix


def first_flagged(text: str, stride: int = STRIDE, **options: int) -> int | None:
    """Length of the shortest prefix of `text` that `near_looping` flags, else None."""
    previous = 0
    for n in [*range(stride, len(text), stride), len(text)]:
        if vlm.near_looping(text[:n], **options):
            for m in range(previous + 1, n + 1):
                if vlm.near_looping(text[:m], **options):
                    return m
        previous = n
    return None


def never_flagged(text: str, stride: int = 4) -> bool:
    return first_flagged(text, stride) is None


# --- skeleton -------------------------------------------------------------------------------


def test_skeleton_counter_digits_become_zero() -> None:
    assert skeleton_text("--status=71 --status=72") == "- status = 0 - status = 0"


def test_skeleton_deeper_path_keeps_one_round() -> None:
    assert skeleton_text("App\\\\Http\\\\Http\\\\Http\\\\X") == "App \\ Http \\ X"


def test_skeleton_line_numbers() -> None:
    assert skeleton_text("83 \\n84 \\n85") == "0 \\ n 0 \\ n 0"


def test_skeleton_repeated_word_and_numbers() -> None:
    assert skeleton_text("a  a a b") == "a b"
    assert skeleton_text("x: 1.2.3, y: 10") == "x : 0 . 0 , y : 0"


def test_skeleton_empty_and_spacing() -> None:
    assert vlm.skeleton("") == []
    assert vlm.skeleton("  \n\t ") == []
    assert vlm.skeleton("if (a  <  b) {\n x = 1 }") == vlm.skeleton("if(a<b){x=1}")
    assert vlm.skeleton("a_b _ c") == ["a", "_", "b", "_", "c"]


def skeleton_text(text: str) -> str:
    return " ".join(vlm.skeleton(text))


# --- near_looping ---------------------------------------------------------------------------

NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]


def package_lines(k: int) -> str:
    """Eight lines whose path gets `k` copies of `Http` deeper (same names every round)."""
    return "".join(
        f'"App\\\\Resources\\\\{"Http\\\\" * k}{name}\\\\": '
        f'"resources/{"http/" * k}{name.lower()}/",\\n'
        for name in NAMES
    )


def test_growing_path_list_is_flagged_after_two_rounds() -> None:
    rounds = [package_lines(k) for k in range(1, 8)]
    ends = [sum(len(r) for r in rounds[: i + 1]) for i in range(len(rounds))]
    flagged = first_flagged("".join(rounds))
    assert flagged is not None
    assert ends[1] <= flagged < ends[2]


def test_counter_flag_is_called_at_the_frozen_piece_count() -> None:
    text = "".join(f" --status={i}" for i in range(1, 80))
    flagged = first_flagged(text, stride=1)
    assert flagged is not None
    assert len(vlm.skeleton(text[:flagged])) == 4 + vlm.NEAR_WINDOW
    assert not vlm.near_looping("".join(f" --status={i}" for i in range(1, 26)))
    assert not vlm.near_looping(text[: flagged - 1])


def test_indented_json_lines_are_flagged() -> None:
    text = "".join(
        " " * (2 * i) + '"name": "protect-main",\\n' + " " * (2 * i + 2) + '"rules": [\\n'
        for i in range(1, 30)
    )
    assert first_flagged(text) is not None


def test_distinct_calls_and_imports_are_not_flagged() -> None:
    methods = ["index", "show", "store", "update", "destroy", "restore", "archive"]
    calls = "".join(
        f"$this->message('Model{m.title()}', '{m}', "
        f"'Stenant->for(Model{m.title()}::class)->{m}(...)', {n}),\\n"
        for n, m in enumerate(methods, start=3)
    )
    assert never_flagged(calls)
    names = [chr(97 + i // 26) + chr(97 + i % 26) + "item" for i in range(40)]
    assert len(set(names)) == 40
    imports = "".join(f"use App\\\\Models\\\\{name.title()};\\n" for name in names)
    assert never_flagged(imports)
    numbers = "".join(f"{n}\\n" for n in range(68, 95)) + "The values above are plain data."
    assert never_flagged(numbers)


def test_a_block_twice_followed_by_different_text_is_never_flagged() -> None:
    alphabet = "abcdefghij"
    block = " ".join(a + b for a in alphabet for b in alphabet)  # 100 distinct words
    assert len(vlm.skeleton(block)) == 100
    other = " ".join(a + b + "z" for a in alphabet for b in alphabet)
    assert never_flagged(f"{block} {block} {other}")


def test_window_period_and_margin_are_honoured() -> None:
    text = "".join(f" --status={i}" for i in range(1, 80))
    default = first_flagged(text)
    smaller = first_flagged(text, window=64)
    assert default is not None and smaller is not None and smaller < default
    assert first_flagged(text, max_period=3) is None  # the loop has period 4
    assert first_flagged(text, max_period=4) == default

    words = [a + b for a in "abcdefg" for b in "abcdefg"][:40]  # a block of 40 pieces
    long_loop = " ".join(words * 12)
    early = first_flagged(long_loop, window=8, margin=0)
    late = first_flagged(long_loop, window=8, margin=100)
    assert early is not None and late is not None and early < late


def test_short_skeleton_is_not_flagged() -> None:
    assert not vlm.near_looping("")
    assert not vlm.near_looping("a b " * 200)  # collapses to a b: two pieces
    assert not vlm.near_looping("x " * 5, window=2)


def test_near_looping_call_time_is_small() -> None:
    text = "".join(f" --status={i}" for i in range(1, 400))[:4000]
    assert len(vlm.skeleton(text)) > vlm.NEAR_WINDOW
    start = time.perf_counter()
    for _ in range(20):
        vlm.near_looping(text)
    assert (time.perf_counter() - start) / 20 < 0.25  # a generous bound; about 1-5 ms measured


# --- loop_criteria with decode --------------------------------------------------------------

PROMPT = [7, 7, 7, 7]


def flags(result: torch.Tensor) -> list[bool]:
    return [bool(v) for v in result]


def counting_row(count: int) -> list[int]:
    """Ids that decode to ` --status=1 --status=2 ...`: every id one entry number, 1-based."""
    return list(range(1, count + 1))


def fake_decode(calls: list[torch.Tensor]) -> Callable[[torch.Tensor], list[str]]:
    def decode(ids: torch.Tensor) -> list[str]:
        calls.append(ids)
        return [
            "".join(f" --status={int(i)}" if int(i) > 0 else f" tok{-int(i)}" for i in row)
            for row in ids
        ]

    return decode


def distinct_row(n: int) -> list[int]:
    return [-(i + 1) for i in range(n)]  # decodes to ` tok1 tok2 ...`: letters and digits -> tok 0


def test_decode_is_called_only_at_multiples_of_near_every_without_the_prompt() -> None:
    calls: list[torch.Tensor] = []
    criteria = vlm.loop_criteria(len(PROMPT), fake_decode(calls))
    row = counting_row(40)
    for length in range(0, 41):
        input_ids = torch.tensor([PROMPT + row[:length]])
        criteria(input_ids, None)
    assert [c.shape[1] for c in calls] == [16, 32]
    assert all(c.shape[0] == 1 for c in calls)
    assert [[int(i) for i in r] for r in calls[0]] == [row[:16]]  # no prompt tokens


def test_only_the_counting_row_is_flagged() -> None:
    length = 8 * vlm.NEAR_EVERY * 2  # a multiple of NEAR_EVERY, and 33 entries (132 pieces) fit
    count = [(i % 1000) + 1 for i in range(length)]
    other = [-(i + 1) for i in range(length)]
    calls: list[torch.Tensor] = []
    criteria = vlm.loop_criteria(len(PROMPT), fake_decode(calls))
    input_ids = torch.tensor([PROMPT + count, PROMPT + other])
    assert flags(criteria(input_ids, None)) == [True, False]


def test_without_decode_it_equals_looping() -> None:
    loop = [3, 1, 4, 1, 5] * 80
    rows = torch.tensor([PROMPT + loop, PROMPT + list(range(10, 10 + len(loop)))])
    criteria = vlm.loop_criteria(len(PROMPT))
    for length in (0, 1, 50, 200, 399, 400):
        part = rows[:, : len(PROMPT) + length]
        assert flags(criteria(part, None)) == flags(vlm.looping(part[:, len(PROMPT) :]))


def test_an_exact_loop_is_flagged_between_the_checks() -> None:
    calls: list[torch.Tensor] = []
    criteria = vlm.loop_criteria(len(PROMPT), fake_decode(calls))
    loop = [-(i + 1) for i in range(5)] * 100  # period 5, 500 tokens
    length = 5 * 60 + 1  # not a multiple of NEAR_EVERY
    assert length % vlm.NEAR_EVERY != 0
    ids = torch.tensor([PROMPT + [-(i + 1) for i in range(1000, 1000 + 10)] + loop[:length]])
    assert flags(criteria(ids, None)) == [bool(vlm.looping(ids[:, len(PROMPT) :])[0])]
    assert calls == []  # the decode is not used at this length
    long = torch.tensor([PROMPT + loop[:300]])
    assert 300 % vlm.NEAR_EVERY != 0 and flags(criteria(long, None)) == [True]
    assert calls == []
