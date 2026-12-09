"""Tests for the scene grouping rule (`group_scenes` in `stages/scenes.py`): no model, no disk."""

from collections.abc import Sequence

from analyze_video_axi.contracts import DeadRange, Frame, Scene
from analyze_video_axi.stages.scenes import group_scenes

S = 1000


def frame(
    ms: int,
    end_ms: int,
    kind: str = "slide",
    *,
    status: str = "ok",
    title: str = "",
    description: str = "",
    duplicate_of: int | None = None,
) -> Frame:
    return {
        "ms": ms,
        "file": f"frames/t{ms:08d}.jpg",
        "duplicate_of": duplicate_of,
        "end_ms": end_ms,
        "activity": 0.0,
        "status": status,
        "kind": kind if status == "ok" else "",
        "title": title or (f"{kind} at {ms // S}s" if status == "ok" else ""),
        "description": description or (f"A {kind}." if status == "ok" else ""),
        "text": "",
        "motion": "",
        "raw": "",
        "seconds": 0.0,
    }


def timeline(spec: Sequence[tuple[str, int]], start: int = 0) -> list[Frame]:
    """One frame per (kind, duration_ms) entry, back to back from `start`."""
    frames: list[Frame] = []
    ms = start
    for kind, duration in spec:
        frames.append(frame(ms, ms + duration, kind))
        ms += duration
    return frames


def summaries(scenes: Sequence[Scene]) -> list[tuple[str, int, int]]:
    return [(s["kind"], s["start_ms"], s["end_ms"]) for s in scenes]


def kinds(scenes: Sequence[Scene]) -> list[str]:
    return [s["kind"] for s in scenes]


# --- group_scenes (pure) ---------------------------------------------------------------------


def test_slides_then_code_gives_slide_and_two_code_scenes() -> None:
    # four minutes of slides, then six minutes of code (frames every minute)
    frames = timeline([("slide", 60 * S)] * 4 + [("code", 60 * S)] * 6)
    scenes = group_scenes(frames, [])
    assert [s["kind"] for s in scenes] == ["slide", "code", "code"]
    assert [s["n"] for s in scenes] == [1, 2, 3]
    assert summaries(scenes) == [
        ("slide", 0, 240 * S),
        ("code", 240 * S, 540 * S),  # 5 minutes: the maximum
        ("code", 540 * S, 600 * S),
    ]
    assert all(s["status"] == "ok" and s["title"] == "" for s in scenes)


def test_kind_change_starts_a_scene() -> None:
    frames = timeline([("slide", 60 * S), ("code", 60 * S), ("terminal", 60 * S)])
    assert [s["kind"] for s in group_scenes(frames, [])] == ["slide", "code", "terminal"]


def test_dead_air_starts_a_scene_even_for_the_same_kind() -> None:
    frames = timeline([("code", 60 * S), ("code", 60 * S)]) + timeline(
        [("code", 60 * S)], start=300 * S
    )
    dead: list[DeadRange] = [{"start_ms": 120 * S, "end_ms": 300 * S, "reason": "silence"}]
    frames[1]["end_ms"] = 300 * S  # the frame's interval spans the dead air
    scenes = group_scenes(frames, dead)
    # the scene before the dead air ends where the dead air starts
    assert summaries(scenes) == [("code", 0, 120 * S), ("code", 300 * S, 360 * S)]


def test_long_scene_splits_at_the_maximum() -> None:
    frames = timeline([("code", 100 * S)] * 7)  # 700 s of code
    scenes = group_scenes(frames, [], max_scene_ms=300 * S)
    assert summaries(scenes) == [
        ("code", 0, 300 * S),
        ("code", 300 * S, 600 * S),
        ("code", 600 * S, 700 * S),
    ]


def test_short_webcam_cut_in_does_not_split_a_scene() -> None:
    frames = timeline(
        [
            ("code", 120 * S),
            ("code", 40 * S),
            ("webcam", 6 * S),
            ("code", 60 * S),
            ("code", 30 * S),
        ]
    )
    scenes = group_scenes(frames, [])
    assert [s["kind"] for s in scenes] == ["code"]
    assert scenes[0]["frames"] == [f["ms"] for f in frames]
    assert (scenes[0]["start_ms"], scenes[0]["end_ms"]) == (0, 256 * S)


def test_a_webcam_view_of_15_s_is_a_scene_of_its_own() -> None:
    frames = timeline([("code", 160 * S), ("webcam", 15 * S), ("code", 90 * S)])
    assert summaries(group_scenes(frames, [])) == [
        ("code", 0, 160 * S),
        ("webcam", 160 * S, 175 * S),
        ("code", 175 * S, 265 * S),
    ]


def test_a_run_of_19_s_and_one_of_exactly_20_s_each_stand_alone() -> None:
    # 20 s is a long run ("shorter than 20 s" is short); 19 s is a stretch of 10 s or more
    for seconds in (19, 20):
        frames = timeline([("code", 120 * S), ("webcam", seconds * S), ("code", 120 * S)])
        assert [s["kind"] for s in group_scenes(frames, [])] == ["code", "webcam", "code"]


def test_a_run_under_the_stretch_minimum_joins_the_previous_scene_of_another_kind() -> None:
    frames = timeline([("slide", 120 * S), ("browser", 9 * S), ("code", 120 * S)])
    scenes = group_scenes(frames, [])
    assert summaries(scenes) == [("slide", 0, 129 * S), ("code", 129 * S, 249 * S)]


def test_a_browser_run_of_10_s_between_slide_and_code_is_its_own_scene() -> None:
    frames = timeline([("slide", 120 * S), ("browser", 10 * S), ("code", 120 * S)])
    scenes = group_scenes(frames, [])
    assert summaries(scenes) == [
        ("slide", 0, 120 * S),
        ("browser", 120 * S, 130 * S),
        ("code", 130 * S, 250 * S),
    ]


def test_first_short_run_joins_the_next_scene() -> None:
    frames = timeline([("webcam", 5 * S), ("slide", 120 * S)])
    scenes = group_scenes(frames, [])
    assert summaries(scenes) == [("slide", 0, 125 * S)]


def test_short_run_right_after_dead_air_joins_the_next_not_the_previous() -> None:
    frames = timeline([("code", 120 * S)]) + timeline(
        [("webcam", 5 * S), ("slide", 100 * S)], 500 * S
    )
    dead: list[DeadRange] = [{"start_ms": 120 * S, "end_ms": 500 * S, "reason": "silence"}]
    frames[0]["end_ms"] = 500 * S
    scenes = group_scenes(frames, dead)
    assert summaries(scenes) == [("code", 0, 120 * S), ("slide", 500 * S, 605 * S)]


def test_a_block_shorter_than_the_minimum_is_kept() -> None:
    scenes = group_scenes(timeline([("slide", 5 * S), ("code", 5 * S)]), [])
    assert len(scenes) == 1
    assert scenes[0]["kind"] == "slide"


def test_failed_frame_takes_the_previous_frames_kind() -> None:
    frames = [
        frame(0, 60 * S, "code"),
        frame(60 * S, 120 * S, status="failed"),
        frame(120 * S, 180 * S, "slide"),
    ]
    scenes = group_scenes(frames, [])
    assert summaries(scenes) == [("code", 0, 120 * S), ("slide", 120 * S, 180 * S)]


def test_first_failed_frame_takes_the_next_kind() -> None:
    frames = [frame(0, 60 * S, status="failed"), frame(60 * S, 120 * S, "terminal")]
    assert [s["kind"] for s in group_scenes(frames, [])] == ["terminal"]


def test_all_failed_frames_give_kind_other() -> None:
    assert [s["kind"] for s in group_scenes([frame(0, 60 * S, status="failed")], [])] == ["other"]


def test_duplicates_do_not_group_but_stay_in_the_scene_frame_list() -> None:
    frames = [
        frame(0, 100 * S, "slide"),
        frame(40 * S, 100 * S, "slide", duplicate_of=0),
        frame(100 * S, 200 * S, "code"),
    ]
    scenes = group_scenes(frames, [])
    assert [s["frames"] for s in scenes] == [[0, 40 * S], [100 * S]]


def test_no_frames_no_scenes() -> None:
    assert group_scenes([], []) == []


# --- short screens: flicker, stretch, cut-in (spec "Short screens in scene grouping") ----------


def test_flicker_inside_a_slide_is_one_slide_scene_from_the_start() -> None:
    frames = timeline([("slide", 25 * S), ("code", 500), ("slide", 25 * S)])
    assert summaries(group_scenes(frames, [])) == [("slide", 0, 50 * S + 500)]


def test_stretch_of_short_screens_is_one_scene_of_the_kind_shown_longest() -> None:
    frames = timeline(
        [
            ("code", 60 * S),
            ("terminal", 6 * S),
            ("browser", 5 * S),
            ("terminal", 4 * S),
            ("slide", 60 * S),
        ]
    )
    assert summaries(group_scenes(frames, [])) == [
        ("code", 0, 60 * S),
        ("terminal", 60 * S, 75 * S),
        ("slide", 75 * S, 135 * S),
    ]


def test_brief_cut_in_starts_no_scene() -> None:
    frames = timeline([("code", 60 * S), ("webcam", 6 * S), ("code", 60 * S)])
    assert summaries(group_scenes(frames, [])) == [("code", 0, 126 * S)]


def test_short_screen_at_the_start_of_the_video_joins_the_scene_that_follows() -> None:
    frames = timeline([("webcam", 9 * S), ("slide", 100 * S)])
    assert summaries(group_scenes(frames, [])) == [("slide", 0, 109 * S)]


def test_short_screen_after_dead_air_joins_the_scene_that_follows() -> None:
    frames = timeline([("code", 120 * S)]) + timeline(
        [("webcam", 9 * S), ("slide", 100 * S)], 500 * S
    )
    frames[0]["end_ms"] = 500 * S
    dead: list[DeadRange] = [{"start_ms": 120 * S, "end_ms": 500 * S, "reason": "silence"}]
    assert summaries(group_scenes(frames, dead)) == [
        ("code", 0, 120 * S),
        ("slide", 500 * S, 609 * S),
    ]


# --- edges of the rule ------------------------------------------------------------------------


def flicker_case(flicker_ms: int) -> list[Frame]:
    # code 30 s, a flicker, code 8.5 s, then slides: the flicker decides whether the 8.5 s join
    return timeline([("code", 30 * S), ("webcam", flicker_ms), ("code", 8_500), ("slide", 60 * S)])


def test_a_flicker_shorter_than_the_limit_is_bridged() -> None:
    scenes = group_scenes(flicker_case(1_900), [])
    assert summaries(scenes) == [("code", 0, 40_400), ("slide", 40_400, 100_400)]


def test_a_flicker_of_exactly_2_s_is_not_bridged() -> None:
    scenes = group_scenes(flicker_case(2_000), [])
    # webcam 2 s + code 8.5 s is a stretch of 10.5 s: a scene of its own, starting at 30 s
    assert summaries(scenes) == [
        ("code", 0, 30 * S),
        ("code", 30 * S, 40_500),
        ("slide", 40_500, 100_500),
    ]


def test_a_flicker_between_two_different_kinds_is_not_bridged() -> None:
    frames = timeline([("code", 30 * S), ("webcam", 1_900), ("terminal", 8_500), ("slide", 60 * S)])
    assert summaries(group_scenes(frames, [])) == [
        ("code", 0, 30 * S),
        ("terminal", 30 * S, 40_400),
        ("slide", 40_400, 100_400),
    ]


def test_flickers_are_decided_in_one_pass_on_the_original_runs() -> None:
    # webcam 0.5 s, slide 0.5 s, webcam 0.5 s: only the slide is bridged (to webcam); the merged
    # 1.5 s webcam run is not bridged again, so the stretch it opens still starts at 30 s
    frames = timeline(
        [
            ("code", 30 * S),
            ("webcam", 500),
            ("slide", 500),
            ("webcam", 500),
            ("code", 8_500),
            ("slide", 60 * S),
        ]
    )
    assert summaries(group_scenes(frames, [])) == [
        ("code", 0, 30 * S),
        ("code", 30 * S, 40 * S),
        ("slide", 40 * S, 100 * S),
    ]


def test_a_stretch_of_exactly_10_s_stands_alone_and_9_9_s_joins() -> None:
    frames = timeline([("code", 60 * S), ("browser", 10 * S), ("slide", 60 * S)])
    assert kinds(group_scenes(frames, [])) == ["code", "browser", "slide"]
    frames = timeline([("code", 60 * S), ("browser", 9_900), ("slide", 60 * S)])
    assert summaries(group_scenes(frames, [])) == [("code", 0, 69_900), ("slide", 69_900, 129_900)]


def test_a_run_of_exactly_20_s_is_long_and_one_of_19_9_s_is_part_of_a_stretch() -> None:
    long_run = timeline(
        [("slide", 60 * S), ("terminal", 20 * S), ("browser", 15 * S), ("code", 60 * S)]
    )
    assert kinds(group_scenes(long_run, [])) == ["slide", "terminal", "browser", "code"]
    short_run = timeline(
        [("slide", 60 * S), ("terminal", 19_900), ("browser", 15 * S), ("code", 60 * S)]
    )
    assert kinds(group_scenes(short_run, [])) == ["slide", "terminal", "code"]


def test_a_tie_in_a_stretch_takes_the_earlier_kind() -> None:
    frames = timeline(
        [("code", 60 * S), ("terminal", 6 * S), ("browser", 6 * S), ("slide", 60 * S)]
    )
    assert kinds(group_scenes(frames, [])) == ["code", "terminal", "slide"]
    frames = timeline(
        [("code", 60 * S), ("browser", 6 * S), ("terminal", 6 * S), ("slide", 60 * S)]
    )
    assert kinds(group_scenes(frames, [])) == ["code", "browser", "slide"]


def test_a_long_run_after_a_stretch_scene_of_the_same_kind_starts_a_new_scene() -> None:
    frames = timeline([("slide", 60 * S), ("code", 8 * S), ("terminal", 5 * S), ("code", 60 * S)])
    assert summaries(group_scenes(frames, [])) == [
        ("slide", 0, 60 * S),
        ("code", 60 * S, 73 * S),
        ("code", 73 * S, 133 * S),
    ]


def test_two_long_runs_of_one_kind_around_a_joined_stretch_are_one_scene() -> None:
    frames = timeline([("code", 60 * S), ("terminal", 4 * S), ("browser", 4 * S), ("code", 60 * S)])
    assert summaries(group_scenes(frames, [])) == [("code", 0, 128 * S)]


def test_a_stretch_scene_longer_than_5_minutes_is_split() -> None:
    frames = timeline([("terminal", 10 * S), ("browser", 10 * S)] * 16)  # 320 s of short runs
    assert summaries(group_scenes(frames, [])) == [
        ("terminal", 0, 300 * S),
        ("terminal", 300 * S, 320 * S),
    ]


def test_a_block_that_is_one_short_stretch_is_one_scene_of_the_longest_kind() -> None:
    scenes = group_scenes(timeline([("webcam", 3 * S), ("terminal", 4 * S)]), [])
    assert summaries(scenes) == [("terminal", 0, 7 * S)]


def test_min_stretch_ms_is_honoured() -> None:
    frames = timeline([("code", 60 * S), ("browser", 15 * S), ("slide", 60 * S)])
    assert kinds(group_scenes(frames, [])) == ["code", "browser", "slide"]
    scenes = group_scenes(frames, [], min_stretch_ms=20 * S)
    assert summaries(scenes) == [("code", 0, 75 * S), ("slide", 75 * S, 135 * S)]


def test_flicker_ms_is_honoured() -> None:
    assert len(group_scenes(flicker_case(2_500), [])) == 3
    assert len(group_scenes(flicker_case(2_500), [], flicker_ms=3_000)) == 2


def test_min_run_ms_is_honoured() -> None:
    frames = timeline([("code", 60 * S), ("browser", 6 * S), ("slide", 60 * S)])
    assert kinds(group_scenes(frames, [])) == ["code", "slide"]
    assert kinds(group_scenes(frames, [], min_run_ms=5 * S)) == ["code", "browser", "slide"]


# --- the benchmark slice (task 2.6) -----------------------------------------------------------

# Kind runs of the stored slice job a462719bf64e6405: (kind, start s, end s).
SLICE_RUNS: list[tuple[str, float, float]] = [
    ("slide", 0.075, 14.475),
    ("code", 14.475, 60.109),
    ("slide", 60.109, 64.942),
    ("code", 64.942, 67.942),
    ("terminal", 67.942, 103.209),
    ("code", 103.209, 104.009),
    ("slide", 104.009, 113.775),
    ("code", 113.775, 114.209),
    ("slide", 114.209, 119.209),
    ("terminal", 119.209, 120.209),
    ("slide", 120.209, 151.842),
    ("code", 151.842, 153.342),
    ("slide", 153.342, 153.709),
    ("browser", 153.709, 154.342),
    ("terminal", 154.342, 155.109),
    ("slide", 155.109, 164.709),
    ("terminal", 164.709, 171.642),
    ("code", 171.642, 249.775),
    ("terminal", 249.775, 251.042),
    ("slide", 251.042, 260.109),
    ("terminal", 260.109, 266.242),
    ("slide", 266.242, 267.842),
    ("terminal", 267.842, 269.642),
    ("code", 269.642, 272.909),
    ("terminal", 272.909, 277.475),
    ("code", 277.475, 278.609),
    ("terminal", 278.609, 280.042),
    ("slide", 280.042, 293.175),
    ("terminal", 293.175, 293.842),
    ("code", 293.842, 297.175),
    ("terminal", 297.175, 297.775),
    ("slide", 297.775, 301.542),
]


def test_the_benchmark_slice_gives_seven_scenes_at_the_golden_boundaries() -> None:
    frames = [frame(round(start * S), round(end * S), kind) for kind, start, end in SLICE_RUNS]
    scenes = group_scenes(frames, [])
    assert [round(s["start_ms"] / S) for s in scenes] == [0, 14, 68, 104, 154, 172, 250]
    assert kinds(scenes) == ["slide", "code", "terminal", "slide", "slide", "code", "slide"]
    assert scenes[0]["start_ms"] == 75
    assert scenes[-1]["end_ms"] == 301_542
    # every frame lands in exactly one scene
    assert sorted(ms for s in scenes for ms in s["frames"]) == [f["ms"] for f in frames]
