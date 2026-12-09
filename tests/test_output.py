"""Rendering of command results: count line, token budget, paging and truncation hints."""

from pathlib import Path
from typing import Any, cast

import toon_format

from analyze_video_axi.contracts import Payload, est_tokens, truncate
from analyze_video_axi.output import MAX_HELP_LINES, render, render_data, render_error

JOB = "3fa9c1d2e4b5a6f7"


def _decode(text: str) -> dict[str, Any]:
    return cast(dict[str, Any], toon_format.loads(text))


def _scene_rows(count: int, *, title: str = "Workshop goals and agenda") -> list[dict[str, Any]]:
    return [
        {"n": n, "start": "0:15:21", "dur": "4:10", "kind": "slide", "title": f"{title} {n}"}
        for n in range(1, count + 1)
    ]


def _list_payload(rows: list[dict[str, Any]], **kwargs: Any) -> Payload:
    return Payload(data={"job": JOB, "scenes": rows}, rows_key="scenes", **kwargs)


def test_count_line_sits_before_the_rows() -> None:
    rows = _scene_rows(3)
    text = render(_list_payload(rows, total=3), argv=["scenes", JOB])
    lines = text.splitlines()
    assert lines[0] == f"job: {JOB}"
    assert lines[1] == "count: 3 of 3 total"
    assert lines[2].startswith("scenes[3]{n,start,dur,kind,title}:")
    decoded = _decode(text)
    assert decoded["scenes"] == rows
    assert "help" not in decoded


def test_total_defaults_to_offset_plus_rows() -> None:
    text = render(_list_payload(_scene_rows(2), offset=5), argv=["scenes", JOB])
    assert "count: 2 of 7 total" in text


def test_empty_list_has_no_count_line_and_no_paging_hint() -> None:
    payload = Payload(data={"message": "0 videos indexed", "jobs": []}, rows_key="jobs", total=0)
    text = render(payload, argv=["jobs"])
    assert "count" not in text
    decoded = _decode(text)
    assert decoded == {"message": "0 videos indexed", "jobs": []}


def test_rows_are_dropped_to_fit_the_budget() -> None:
    rows = _scene_rows(200)
    argv = ["scenes", JOB, "--max-tokens", "500"]
    text = render(_list_payload(rows, total=200), argv=argv, max_tokens=500)
    decoded = _decode(text)
    shown = len(decoded["scenes"])
    assert 0 < shown < 200
    assert decoded["scenes"] == rows[:shown]  # the leading rows
    assert est_tokens(text) <= 500
    assert decoded["count"] == f"{shown} of 200 total"
    expected = f"Run `analyze-video-axi scenes {JOB} --max-tokens 500 --offset {shown}`"
    assert decoded["help"][0].startswith(expected)
    assert f"next {200 - shown} scenes" in decoded["help"][0]


def test_drop_is_maximal() -> None:
    rows = _scene_rows(200)
    text = render(_list_payload(rows, total=200), argv=["scenes", JOB], max_tokens=500)
    shown = len(_decode(text)["scenes"])
    one_more = render(
        _list_payload(rows[: shown + 1], total=200), argv=["scenes", JOB], max_tokens=20000
    )
    assert est_tokens(one_more) > 500


def test_everything_fits_when_the_budget_is_large() -> None:
    rows = _scene_rows(50)
    text = render(_list_payload(rows, total=50), argv=["scenes", JOB], max_tokens=20000)
    assert len(_decode(text)["scenes"]) == 50
    assert "help" not in _decode(text)


def test_paging_hint_replaces_an_existing_offset() -> None:
    rows = _scene_rows(10)
    for argv in (
        ["scenes", JOB, "--limit", "10", "--offset", "10"],
        ["scenes", JOB, "--limit", "10", "--offset=10"],
    ):
        text = render(_list_payload(rows, total=62, offset=10), argv=argv)
        decoded = _decode(text)
        assert decoded["count"] == "10 of 62 total"
        assert decoded["help"][0] == (
            f"Run `analyze-video-axi scenes {JOB} --limit 10 --offset 20` for the next 42 scenes"
        )


def test_no_paging_hint_on_the_last_page() -> None:
    text = render(_list_payload(_scene_rows(2), total=62, offset=60), argv=["scenes", JOB])
    assert "help" not in _decode(text)


def test_one_oversized_row_is_still_shown() -> None:
    rows = [{"n": 1, "title": "x" * 5000}, {"n": 2, "title": "y"}]
    text = render(_list_payload(rows, total=2), argv=["scenes", JOB], max_tokens=500)
    decoded = _decode(text)
    assert len(decoded["scenes"]) == 1
    assert decoded["count"] == "1 of 2 total"


def test_arguments_with_spaces_are_quoted_in_the_hint() -> None:
    text = render(_list_payload(_scene_rows(1), total=5), argv=["search", JOB, "open source"])
    expected = f'Run `analyze-video-axi search {JOB} "open source" --offset 1`'
    assert _decode(text)["help"][0].startswith(expected)


def test_truncated_field_adds_the_full_hint() -> None:
    long_text = truncate("word " * 1100, 1500)
    payload = Payload(data={"scene": 4, "transcript": long_text})
    decoded = _decode(render(payload, argv=["scene", JOB, "4"]))
    assert decoded["transcript"] == long_text
    assert "(truncated, 5500 chars total)" in decoded["transcript"]
    assert decoded["help"] == [
        f"Run `analyze-video-axi scene {JOB} 4 --full` to see the whole text"
    ]


def test_full_hint_is_skipped_when_full_is_already_set() -> None:
    payload = Payload(data={"transcript": truncate("x" * 400, 300)})
    text = render(payload, argv=["scene", JOB, "4", "--full"])
    assert "help" not in _decode(text)


def test_short_field_has_no_full_hint() -> None:
    payload = Payload(data={"scene": 4, "transcript": "a short text"})
    text = render(payload, argv=["scene", JOB, "4"])
    assert "help" not in _decode(text)
    assert "--full" not in text


def test_truncation_inside_a_row_is_found() -> None:
    rows = [{"n": 1, "text": truncate("x" * 400, 300)}]
    text = render(_list_payload(rows, total=1), argv=["frames", JOB])
    assert _decode(text)["help"] == [
        f"Run `analyze-video-axi frames {JOB} --full` to see the whole text"
    ]


def test_command_help_follows_generated_help_and_is_capped() -> None:
    payload = _list_payload(_scene_rows(3), total=9, help=[f"help {i}" for i in range(6)])
    help_lines = _decode(render(payload, argv=["scenes", JOB]))["help"]
    assert len(help_lines) == MAX_HELP_LINES
    assert help_lines[0].startswith("Run `analyze-video-axi scenes")
    assert help_lines[1:] == ["help 0", "help 1", "help 2"]


def test_detail_output_keeps_key_order_and_command_help() -> None:
    payload = Payload(
        data={"job": JOB, "status": "indexed", "disk": "4.2 MB"},
        help=["Run `analyze-video-axi scenes <job>` to list scenes"],
    )
    text = render(payload, argv=["show", JOB])
    assert [line.split(":")[0] for line in text.splitlines()[:3]] == ["job", "status", "disk"]
    assert _decode(text)["help"] == ["Run `analyze-video-axi scenes <job>` to list scenes"]


def test_non_toon_values_are_made_plain() -> None:
    payload = Payload(
        data={"source": Path("a") / "b.mp4", "pair": (1, 2), "nested": {"k": Path("z")}}
    )
    decoded = _decode(render(payload, argv=["show", JOB]))
    assert decoded["source"] == str(Path("a") / "b.mp4")
    assert decoded["pair"] == [1, 2]
    assert decoded["nested"] == {"k": "z"}


def test_awkward_strings_round_trip() -> None:
    rows = [
        {"n": 1, "title": 'quote " and, comma: colon'},
        {"n": 2, "title": "line\nbreak"},
        {"n": 3, "title": ""},
    ]
    assert _decode(render(_list_payload(rows, total=3), argv=["scenes", JOB]))["scenes"] == rows


def test_error_has_message_and_help() -> None:
    text = render_error(
        "no job starts with deadbeef", ["Run `analyze-video-axi jobs` to list jobs"]
    )
    assert _decode(text) == {
        "error": "no job starts with deadbeef",
        "help": ["Run `analyze-video-axi jobs` to list jobs"],
    }


def test_error_without_help_gets_a_default_help_line() -> None:
    decoded = _decode(render_error("boom"))
    assert decoded["error"] == "boom"
    assert len(decoded["help"]) == 1
    assert decoded["help"][0].startswith("Run `analyze-video-axi")


def test_empty_result_without_rows_key_renders_plain_keys() -> None:
    payload = Payload(
        data={"job": JOB, "matches": {"speech": 0, "text": 0}, "note": "0 matches for kubernetes"},
        total=0,
        help=["Run `analyze-video-axi transcript <job>` to read the speech"],
    )
    text = render(payload, argv=["search", JOB, "kubernetes"])
    assert "count" not in text
    decoded = _decode(text)
    assert decoded["matches"] == {"speech": 0, "text": 0}
    assert decoded["note"] == "0 matches for kubernetes"
    assert decoded["help"] == ["Run `analyze-video-axi transcript <job>` to read the speech"]


def test_render_data_decodes() -> None:
    data = {"a": 1, "rows": [{"x": 1, "y": "z"}], "p": Path("q")}
    assert _decode(render_data(data)) == {"a": 1, "rows": [{"x": 1, "y": "z"}], "p": "q"}
