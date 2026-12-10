"""Line keys and the per-part plan of how on-screen text is printed."""

import random

import pytest

from analyze_video_axi.screen_text import (
    CODE_KINDS,
    NEAR_MIN_LINES,
    TextPlan,
    line_key,
    plan_texts,
)

# --- line_key ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("@aLexdotgs", "@alexdotgs"),
        ("    def parse(line):", "def parse(line):"),
        ("def  parse( line ):", "def parse(line):"),
        ("say \u201chello\u201d", 'say "hello"'),
        ("it\u2019s", "it's"),
        ("echo `date`", "echo 'date'"),
        ("a\u00b4b", "a'b"),
        ("step 1\u20132", "step 1-2"),
        ("a \u2212 b", "a - b"),
        ("tab\tseparated", "tab separated"),
    ],
)
def test_same_line_key(a: str, b: str) -> None:
    assert line_key(a) == line_key(b)
    assert line_key(a) != ""


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("test -f x || exit 0", "test -f x && exit 0"),
        ("1.5", "15"),
        ("Level: 7", "Level: 2"),
        ("step-04", "step-05"),
    ],
)
def test_different_line_key(a: str, b: str) -> None:
    assert line_key(a) != line_key(b)


def test_blank_line_has_empty_key() -> None:
    assert line_key("") == ""
    assert line_key("   \t ") == ""


# --- plan_texts ----------------------------------------------------------------------------------


def lines(prefix: str, n: int) -> list[str]:
    return [f"{prefix} line {i}" for i in range(n)]


def test_code_kinds() -> None:
    assert CODE_KINDS == ("code", "terminal")


def test_slide_build_up_is_whole_every_time() -> None:
    rows = ["Header", "row one", "row two", "row three", "row four"]
    frames = [(1000 * n, "slide", "\n".join(rows[: n + 1])) for n in range(1, 5)]
    plans = plan_texts(frames)
    assert [plans[ms].mode for ms, _, _ in frames] == ["whole"] * 4
    assert all(plans[ms].new_lines == () and plans[ms].ref_ms is None for ms, _, _ in frames)


def test_identical_frame_is_same_and_points_to_the_first() -> None:
    text = "\n".join(lines("a", 5))
    plans = plan_texts([(1000, "terminal", text), (2000, "terminal", text)])
    assert plans[1000].mode == "whole"
    assert plans[2000] == TextPlan("same", (), 1000)


def test_noise_only_difference_is_same() -> None:
    plans = plan_texts(
        [(1000, "slide", "Hello World\nit's"), (2000, "slide", "  hello  world\nit\u2019s")]
    )
    assert plans[2000].mode == "same"


def test_terminal_with_two_new_lines_shows_only_them_in_order() -> None:
    old = lines("old", 20)
    new = ["fresh B", "fresh A"]
    text = "\n".join([*old[:10], new[0], *old[10:], new[1]])
    plans = plan_texts([(1000, "terminal", "\n".join(old)), (2000, "terminal", text)])
    assert plans[2000] == TextPlan("new", ("fresh B", "fresh A"), 1000)


def test_new_lines_are_unchanged_text() -> None:
    first = "\n".join(lines("old", 10))
    plans = plan_texts([(1000, "code", first), (2000, "code", first + "\n    Indented NEW")])
    assert plans[2000].new_lines == ("    Indented NEW",)


def test_terminal_with_half_or_more_new_is_whole() -> None:
    old = lines("old", 10)
    new = lines("new", 10)
    plans = plan_texts(
        [(1000, "terminal", "\n".join(old)), (2000, "terminal", "\n".join([*old, *new]))]
    )
    assert plans[2000].mode == "whole"  # 10 of 20 are new: half is whole
    plans = plan_texts(
        [(1000, "code", "\n".join(old)), (2000, "code", "\n".join([*old, *new[:9]]))]
    )
    assert plans[2000].mode == "new"  # 9 of 19 are new: fewer than half


def test_slide_with_one_new_line_among_twenty_is_whole() -> None:
    old = lines("old", 19)
    plans = plan_texts(
        [(1000, "slide", "\n".join(old)), (2000, "slide", "\n".join([*old, "one new"]))]
    )
    assert plans[2000] == TextPlan("whole", (), None)


@pytest.mark.parametrize("kind", ["browser", "diagram", "webcam", "other", ""])
def test_other_kinds_print_whole(kind: str) -> None:
    old = lines("old", 19)
    plans = plan_texts([(1, kind, "\n".join(old)), (2, kind, "\n".join([*old, "one new"]))])
    assert plans[2].mode == "whole"


def test_line_repeated_inside_a_frame_counts_once() -> None:
    # D appears three times (once as `d`) but is one distinct new line among four
    first = "A\nB\nC"
    plans = plan_texts([(1, "terminal", first), (2, "terminal", "A\nB\nC\nD\nD\nd")])
    assert plans[2].new_lines == ("D",)
    plans = plan_texts([(1, "terminal", "A"), (2, "terminal", "A\nA\nA\nB")])
    assert plans[2].mode == "whole"  # distinct lines: A, B => 1 of 2 new


def test_blank_only_text_is_whole() -> None:
    plans = plan_texts([(1, "terminal", "A"), (2, "terminal", "  \n\n\t")])
    assert plans[2] == TextPlan("whole", (), None)


def test_first_frame_is_whole() -> None:
    plans = plan_texts([(5, "terminal", "A\nB")])
    assert plans[5] == TextPlan("whole", (), None)


def test_seen_set_is_per_call() -> None:
    plan_texts([(1, "terminal", "A\nB")])
    assert plan_texts([(1, "terminal", "A\nB")])[1].mode == "whole"


# --- one replaced line ---------------------------------------------------------------------------


def test_near_min_lines() -> None:
    assert NEAR_MIN_LINES == 6


def test_slide_with_one_replaced_line_shows_that_line() -> None:
    old = [*lines("slide", 7), "# phpstan.neon"]
    new = [*lines("slide", 7), "# onpstan-neon"]
    plans = plan_texts([(1000, "slide", "\n".join(old)), (2000, "slide", "\n".join(new))])
    assert plans[1000].mode == "whole"
    assert plans[2000] == TextPlan("new", ("# onpstan-neon",), 1000)


def test_slide_of_four_lines_with_one_replaced_is_whole() -> None:
    plans = plan_texts([(1000, "slide", "a\nb\nc\nd"), (2000, "slide", "a\nb\nc\ne")])
    assert plans[2000] == TextPlan("whole", (), None)


def test_slide_of_exactly_the_minimum_lines_counts() -> None:
    old = lines("row", NEAR_MIN_LINES)
    new = [*old[:-1], "swapped"]
    plans = plan_texts([(1, "slide", "\n".join(old)), (2, "slide", "\n".join(new))])
    assert plans[2] == TextPlan("new", ("swapped",), 1)


def test_one_new_line_whose_others_come_from_two_frames_is_whole() -> None:
    first, second = lines("a", 3), lines("b", 3)
    frames = [
        (1000, "slide", "\n".join(first)),
        (2000, "slide", "\n".join(second)),
        (3000, "slide", "\n".join([*first, *second[:2], "fresh"])),
    ]
    assert plan_texts(frames)[3000] == TextPlan("whole", (), None)


@pytest.mark.parametrize("kind", ["browser", "diagram", "webcam", "other"])
def test_other_kinds_behave_like_slide_for_one_replaced_line(kind: str) -> None:
    old = lines("old", 8)
    new = [*old[:-1], "swapped"]
    plans = plan_texts([(1, kind, "\n".join(old)), (2, kind, "\n".join(new))])
    assert plans[2] == TextPlan("new", ("swapped",), 1)


def test_terminal_keeps_the_half_rule() -> None:
    old = lines("old", 8)
    new = [*old[:-1], "swapped"]
    plans = plan_texts([(1, "terminal", "\n".join(old)), (2, "terminal", "\n".join(new))])
    assert plans[2] == TextPlan("new", ("swapped",), 1)  # 1 of 8 is fewer than half
    plans = plan_texts([(1, "terminal", "a\nb"), (2, "terminal", "a\nc")])
    assert plans[2].mode == "whole"  # 1 of 2 is half


def test_two_replaced_lines_are_whole() -> None:
    old = lines("old", 8)
    new = [*old[:-2], "swapped 1", "swapped 2"]
    plans = plan_texts([(1, "slide", "\n".join(old)), (2, "slide", "\n".join(new))])
    assert plans[2].mode == "whole"


def test_a_later_frame_points_at_the_entry_that_printed_a_replaced_line() -> None:
    old = lines("old", 8)
    swapped = [*old[:-1], "swapped"]
    frames = [(1, "slide", "\n".join(old)), (2, "slide", "\n".join(swapped))]
    frames.append((3, "slide", "swapped"))
    assert plan_texts(frames)[3] == TextPlan("same", (), 2)


# --- pointer choice ------------------------------------------------------------------------------


def test_pointer_names_the_frame_that_printed_more_of_the_lines() -> None:
    five = lines("five", 5)
    two = lines("two", 2)
    frames = [
        (1000, "slide", "\n".join(five)),
        (2000, "slide", "\n".join(two)),
        (3000, "slide", "\n".join([*five, *two])),
    ]
    assert plan_texts(frames)[3000] == TextPlan("same", (), 1000)


def test_pointer_tie_names_the_later_frame() -> None:
    frames = [
        (1000, "slide", "A\nB"),
        (2000, "slide", "C\nD"),
        (3000, "slide", "A\nC"),
    ]
    assert plan_texts(frames)[3000].mode == "same"
    assert plan_texts(frames)[3000].ref_ms == 2000


def test_pointer_never_names_a_same_frame() -> None:
    text = "\n".join(lines("a", 4))
    plans = plan_texts([(1, "terminal", text), (2, "terminal", text), (3, "terminal", text)])
    assert plans[2].ref_ms == 1
    assert plans[3].ref_ms == 1


def test_pointer_at_a_new_lines_frame_for_lines_it_printed() -> None:
    base = lines("base", 10)
    frames = [
        (1000, "terminal", "\n".join(base)),
        (2000, "terminal", "\n".join([*base, "extra 1", "extra 2"])),  # prints 2 new lines
        (3000, "terminal", "extra 1\nextra 2"),  # all lines seen; both printed at 2000 only
    ]
    plans = plan_texts(frames)
    assert plans[2000].mode == "new"
    assert plans[3000] == TextPlan("same", (), 2000)


def test_new_lines_frame_points_at_the_frame_holding_the_repeated_lines() -> None:
    base = lines("base", 10)
    frames = [(1000, "terminal", "\n".join(base)), (2000, "terminal", "\n".join([*base, "x"]))]
    assert plan_texts(frames)[2000].ref_ms == 1000


# --- nothing is lost -----------------------------------------------------------------------------


def test_no_line_is_lost_on_generated_parts() -> None:
    rng = random.Random(20261210)  # noqa: S311
    pool = [f"line {i}" for i in range(14)]
    kinds = ["slide", "code", "terminal", "browser", "webcam"]

    def noisy(line: str) -> str:
        return rng.choice([line, line.upper(), "  " + line, line.replace(" ", "  ")])

    for _ in range(40):
        count = rng.randint(1, 25)
        frames: list[tuple[int, str, str]] = []
        for i in range(count):
            picked = [noisy(rng.choice(pool)) for _ in range(rng.randint(0, 12))]
            if rng.random() < 0.2:
                picked.insert(rng.randint(0, len(picked)), "")
            frames.append((1000 * (i + 1), rng.choice(kinds), "\n".join(picked)))
        plans = plan_texts(frames)
        assert set(plans) == {ms for ms, _, _ in frames}
        printed: set[str] = set()
        earlier: set[int] = set()
        for ms, _, text in frames:
            plan = plans[ms]
            keys = {line_key(ln) for ln in text.splitlines()} - {""}
            if plan.mode == "whole":
                printed |= keys
            elif plan.mode == "new":
                assert plan.new_lines
                printed |= {line_key(ln) for ln in plan.new_lines}
            assert keys <= printed
            if plan.mode == "whole":
                assert plan.ref_ms is None and plan.new_lines == ()
            else:
                assert plan.ref_ms in earlier
            if plan.mode != "same":
                earlier.add(ms)  # a pointer-only frame is never named
