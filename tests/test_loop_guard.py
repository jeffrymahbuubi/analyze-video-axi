"""The loop guard of the Qwen3-VL backend: `vlm.looping` and `vlm.loop_criteria` (CPU, no model).

Rule: for a period `p` of 1 to `max_period`, the last `need(p) = max(window, p + margin)` tokens
equal the `need(p)` tokens `p` earlier.
"""

import random
from typing import Any

from analyze_video_axi.backends.torch import vlm


def _flags(flagged: Any) -> list[bool]:
    return [bool(item) for item in flagged.tolist()]


def _row(prefix: int, line: list[int], repeats: int) -> list[int]:
    """`prefix` non-repeating tokens (all different, above 1000) then `line` repeated."""
    return list(range(1000, 1000 + prefix)) + line * repeats


def _looping_at(row: list[int]) -> int | None:
    """Least prefix length of `row` for which the guard fires (all prefixes in one call)."""
    import torch

    width = len(row)
    stacked = torch.full((width, width), -1, dtype=torch.long)
    for end in range(1, width + 1):  # left-pad each prefix with distinct negative ids
        stacked[end - 1, width - end :] = torch.tensor(row[:end])
        stacked[end - 1, : width - end] = -torch.arange(2, width - end + 2)
    flags = _flags(vlm.looping(stacked))
    return flags.index(True) + 1 if True in flags else None


def test_constants_follow_the_design() -> None:
    assert (vlm.LOOP_WINDOW, vlm.LOOP_MARGIN, vlm.LOOP_MAX_PERIOD) == (128, 32, 256)


def test_period_five_loop_of_300_tokens_is_flagged() -> None:
    import torch

    row = torch.tensor([_row(0, [11, 12, 13, 14, 15], 60)])
    assert _flags(vlm.looping(row)) == [True]


def test_a_171_token_block_is_flagged_at_two_copies_plus_32_tokens() -> None:
    block = list(range(171))  # the composer.json loop of slice run A6 had this period
    row = _row(50, block, 3)
    first = 50 + 2 * 171 + 32  # prefix, two copies, 32 tokens of the third
    assert _looping_at(row) == first


def test_a_36_token_block_is_flagged_at_36_plus_128_tokens_of_loop() -> None:
    block = list(range(36))  # the terminal loop of slice run A6 had this period
    row = _row(20, block, 7)
    assert _looping_at(row) == 20 + 36 + 128


def test_a_single_repeated_token_is_flagged_at_129_equal_tokens_not_128() -> None:
    import torch

    assert _flags(vlm.looping(torch.full((1, 128), 5))) == [False]
    assert _flags(vlm.looping(torch.full((1, 129), 5))) == [True]


def test_a_100_token_block_twice_then_other_tokens_is_never_flagged() -> None:
    block = list(range(100))
    row = [*_row(30, block, 2), *range(3000, 3300)]
    assert _looping_at(row) is None


def test_four_repeats_of_a_40_token_line_are_not_flagged() -> None:
    import torch

    row = torch.tensor([_row(100, list(range(40)), 4)])  # last 160 tokens repeat, 3 copies after
    assert _flags(vlm.looping(row)) == [False]


def test_a_period_above_the_maximum_is_not_flagged() -> None:
    import torch

    block = list(range(vlm.LOOP_MAX_PERIOD + 1))
    assert _flags(vlm.looping(torch.tensor([_row(0, block, 3)]))) == [False]


def test_only_the_looping_row_of_a_batch_is_flagged() -> None:
    import torch

    rows = torch.tensor(
        [
            list(range(1000, 1300)),  # never repeats
            _row(0, [7, 8, 9], 100),  # period 3
            list(range(2000, 2300)),  # never repeats
        ]
    )
    assert _flags(vlm.looping(rows)) == [False, True, False]


def test_a_row_shorter_than_the_window_is_not_flagged() -> None:
    import torch

    window = vlm.LOOP_WINDOW
    rows = torch.full((2, window), 5)  # all the same token, but only `window` long
    assert _flags(vlm.looping(rows)) == [False, False]
    longer = torch.full((2, window + 1), 5)  # one more token is enough for a period of 1
    assert _flags(vlm.looping(longer)) == [True, True]


def test_an_empty_row_is_not_flagged() -> None:
    import torch

    assert _flags(vlm.looping(torch.zeros((2, 0), dtype=torch.long))) == [False, False]


def test_looping_follows_window_period_and_margin_arguments() -> None:
    import torch

    row = torch.tensor([[1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]])
    assert _flags(vlm.looping(row, window=6, max_period=3, margin=3)) == [True]
    assert _flags(vlm.looping(row, window=6, max_period=2, margin=3)) == [False]  # period 3 > 2
    # need(3) = max(6, 3 + 8) = 11 and the row holds 12 tokens: 11 + 3 > 12, not flagged
    assert _flags(vlm.looping(row, window=6, max_period=3, margin=8)) == [False]
    assert _flags(vlm.looping(row, window=6, max_period=3, margin=6)) == [True]  # need 9, 9 + 3


def _looping_reference(row: list[int], window: int, max_period: int, margin: int) -> bool:
    """The rule of `looping`, one period at a time on a plain list."""
    for period in range(1, max_period + 1):
        need = max(window, period + margin)
        if len(row) >= need + period and row[-need:] == row[-need - period : -period]:
            return True
    return False


def test_vectorized_check_matches_the_plain_rule() -> None:
    import torch

    rng = random.Random(7)  # noqa: S311 - test data, not security
    for margin in (3, 8, 32):
        for _ in range(60):
            period = rng.randint(1, 40)
            block = [rng.randint(0, 3) for _ in range(period)]  # few symbols: many near-misses
            row = [rng.randint(0, 3) for _ in range(rng.randint(0, 30))] + block * 6
            row = row[: rng.randint(40, 120)]
            got = _flags(vlm.looping(torch.tensor([row]), window=12, max_period=24, margin=margin))
            assert got == [_looping_reference(row, 12, 24, margin)], (margin, row)


def test_stopping_criteria_removes_the_prompt() -> None:
    import torch

    prompt = list(range(5000, 5010))  # 10 prompt tokens
    looping_row = prompt + [1, 2, 3, 4, 5] * 60
    plain_row = prompt + list(range(1000, 1300))
    input_ids = torch.tensor([looping_row, plain_row])
    criteria = vlm.loop_criteria(len(prompt))
    stopped = criteria(input_ids, None)
    assert stopped.dtype == torch.bool
    assert tuple(stopped.shape) == (2,)
    assert _flags(stopped) == [True, False]
    # a prompt of repeated tokens must not count: the same rows with no generated tokens yet
    only_prompt = torch.tensor([[7] * 300, [8] * 300])
    assert _flags(vlm.loop_criteria(300)(only_prompt, None)) == [False, False]
