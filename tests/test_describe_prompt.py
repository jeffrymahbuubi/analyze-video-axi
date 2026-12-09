"""Structure of the stage prompts and the helpers shared with the faithfulness evaluation."""

import hashlib
import json
from pathlib import Path

import pytest

from analyze_video_axi.contracts import KINDS, Frame
from analyze_video_axi.media.dedup import ACTIVITY_MIN
from analyze_video_axi.stages import describe
from helpers import FakeVlm


def frame_at(ms: int, end_ms: int = 100_000, activity: float = 0.5) -> Frame:
    return {
        "ms": ms,
        "file": f"frames/t{ms:08d}.jpg",
        "duplicate_of": None,
        "end_ms": end_ms,
        "activity": activity,
        "status": "pending",
        "kind": "",
        "title": "",
        "description": "",
        "text": "",
        "motion": "",
        "raw": "",
        "seconds": 0.0,
    }


def answer(motion: str = "") -> str:
    return json.dumps(
        {
            "kind": "code",
            "title": "A title",
            "description": "A description.",
            "motion": motion,
            "text": "x = 1",
        }
    )


# --- the prompts -----------------------------------------------------------------------------


def test_both_prompts_hold_the_grounding_rules_and_every_kind() -> None:
    for count in (1, 4):
        prompt = describe.prompt_for(count)
        assert describe.GROUNDING in prompt
        assert all(kind in prompt for kind in KINDS)


def test_grounding_follows_the_first_sentence_and_precedes_the_answer_shape() -> None:
    for count in (1, 4):
        prompt = describe.prompt_for(count)
        shape = prompt.index("Answer with one JSON object")
        assert prompt.index("You see one keyframe") < prompt.index(describe.GROUNDING) < shape


def test_motion_comes_before_text_in_the_shape() -> None:
    for count in (1, 4):
        prompt = describe.prompt_for(count)
        assert prompt.index('"motion"') < prompt.index('"text"')
        assert prompt.index("- motion:") < prompt.index("- text:")


def test_interval_prompt_counts_the_later_images() -> None:
    assert "3 later" in describe.prompt_for(4)
    assert "@N@" not in describe.prompt_for(4)


def test_keyframe_prompt_says_motion_is_always_empty() -> None:
    prompt = describe.prompt_for(1)
    assert "motion: always an empty string" in prompt
    assert "later" not in prompt


# --- describe_items --------------------------------------------------------------------------


def test_describe_items_makes_one_batched_call_with_a_prompt_per_image_count() -> None:
    vlm = FakeVlm(lambda prompt, images: answer(motion="scrolls"))
    plain, moving = frame_at(0), frame_at(5000)
    still = [Path("k0.jpg")]
    strips = [Path("k1.jpg"), Path("s1.jpg"), Path("s2.jpg")]

    describe.describe_items(vlm, [(plain, still), (moving, strips)])

    assert vlm.batches == [2]
    assert vlm.prompts == [describe.prompt_for(1), describe.prompt_for(3)]
    assert plain["status"] == moving["status"] == "ok"
    assert plain["motion"] == ""  # sent with one image: empty by definition
    assert moving["motion"] == "scrolls"
    assert plain["raw"] == answer(motion="scrolls")


def test_describe_items_asks_an_unparseable_answer_again_alone() -> None:
    answers = iter(["not json", answer(), answer()])
    vlm = FakeVlm(lambda prompt, images: next(answers))
    first, second = frame_at(0), frame_at(5000)

    describe.describe_items(vlm, [(first, [Path("a.jpg")]), (second, [Path("b.jpg")])])

    assert vlm.batches == [2, 1]
    assert first["status"] == second["status"] == "ok"
    assert "not valid" in vlm.prompts[-1]


def test_describe_items_with_no_entries_makes_no_call() -> None:
    vlm = FakeVlm()
    describe.describe_items(vlm, [])
    assert vlm.batches == []


# --- prompt variants (the 8B motion rule) ----------------------------------------------------


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_the_4b_prompts_are_unchanged() -> None:
    assert sha(describe.prompt_for(1)) == (
        "370fcb4e5ea25248b5f7ec014768936e1381bf4459ad3284104213c6772f8566"
    )
    assert sha(describe.prompt_for(4)) == (
        "77b00060d531b7e250a8785004b85bbd7d31166c9e1c77724494b02428656ba8"
    )


def test_the_default_variant_is_p2c_and_the_keyframe_prompt_is_shared() -> None:
    assert describe.PROMPTS == ("p2c", "p3")
    assert describe.prompt_for(4) == describe.prompt_for(4, "p2c")
    assert describe.prompt_for(1, "p3") == describe.prompt_for(1)


def test_an_unknown_variant_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="p9"):
        describe.prompt_for(4, "p9")
    with pytest.raises(ValueError, match="p9"):
        describe.prompt_for(1, "p9")


def test_p3_interval_prompt_requires_a_motion_sentence() -> None:
    prompt = describe.prompt_for(4, "p3")
    assert "never empty" in prompt
    assert "no visible change" in prompt
    assert "3 later" in prompt
    assert "@N@" not in prompt
    assert describe.GROUNDING in prompt
    assert all(kind in prompt for kind in KINDS)
    assert prompt.index('"motion"') < prompt.index('"text"')
    assert prompt.index("- motion:") < prompt.index("- text:")
    motion_line = next(line for line in prompt.splitlines() if line.startswith("- motion:"))
    assert '""' not in motion_line
    assert prompt != describe.prompt_for(4)


def test_p3_differs_from_p2c_only_in_the_motion_rule() -> None:
    default_rule = describe._MOTION_DEFAULT  # pyright: ignore[reportPrivateUsage]
    required_rule = describe._MOTION_REQUIRED  # pyright: ignore[reportPrivateUsage]
    p2c, p3 = describe.prompt_for(4), describe.prompt_for(4, "p3")
    assert default_rule in p2c
    assert p2c.replace(default_rule, "") == p3.replace(required_rule, "")


# --- "no visible change" is stored as an empty motion ----------------------------------------


@pytest.mark.parametrize(
    "said", ["No visible change.", "no visible change", " NO VISIBLE CHANGE. "]
)
def test_a_no_change_motion_is_stored_empty(said: str) -> None:
    item = frame_at(0)
    describe.describe_items(
        FakeVlm(lambda prompt, images: answer(motion=said)),
        [(item, [Path("a.jpg"), Path("s.jpg")])],
        prompt="p3",
    )
    assert item["status"] == "ok"
    assert item["motion"] == ""


def test_a_motion_that_merely_contains_the_words_is_kept() -> None:
    said = "There is no visible change in the editor, but the terminal prints a new line."
    item = frame_at(0)
    describe.describe_items(
        FakeVlm(lambda prompt, images: answer(motion=said)),
        [(item, [Path("a.jpg"), Path("s.jpg")])],
    )
    assert item["motion"] == said


def test_describe_items_uses_the_prompt_variant_it_is_given() -> None:
    vlm = FakeVlm(lambda prompt, images: answer(motion="scrolls"))
    moving, plain = frame_at(0), frame_at(5000)
    strips = [Path("a.jpg"), Path("s1.jpg"), Path("s2.jpg")]

    describe.describe_items(vlm, [(moving, strips), (plain, [Path("b.jpg")])], prompt="p3")

    assert vlm.prompts == [describe.prompt_for(3, "p3"), describe.prompt_for(1)]
    assert plain["motion"] == ""


# --- interval_strips -------------------------------------------------------------------------


def test_interval_strips_is_empty_below_the_activity_threshold() -> None:
    frame = frame_at(0, activity=ACTIVITY_MIN - 0.01)
    assert describe.interval_strips(frame, [2000, 4000]) == []


def test_interval_strips_takes_six_of_twenty_keeping_first_and_last() -> None:
    times = list(range(1000, 21_000, 1000))  # 20 strip times, all inside [0, 100000)
    picked = describe.interval_strips(frame_at(0), times)
    assert len(picked) == describe.MAX_STRIP_FRAMES == 6
    assert picked[0] == times[0] and picked[-1] == times[-1]
    assert picked == sorted(picked)


def test_interval_strips_leaves_out_times_outside_the_interval() -> None:
    frame = frame_at(10_000, end_ms=20_000)
    times = [8000, 10_000, 12_000, 19_999, 20_000, 22_000]
    assert describe.interval_strips(frame, times) == [10_000, 12_000, 19_999]
