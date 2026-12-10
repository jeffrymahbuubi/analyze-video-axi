"""`strip_launcher`: cut a launcher popup out of a frame's on-screen text, nothing else."""

import pytest

from analyze_video_axi.screen_text import LAUNCHER_GAP, launcher_key, line_key, strip_launcher

FIRST = "Search for apps and commands..."


def popup(*apps: str) -> list[str]:
    """A popup of ten non-blank lines plus the given app names."""
    return [
        FIRST,
        "Upgrade to Raycast v2",
        "Enjoy a new look",
        "v2.1.0",
        "Suggestions",
        *apps,
        "Commands",
        "Install Browser Extension",
        "Browser",
        "Upgrade",
        "Actions",
    ]


def test_popup_over_content_returns_the_content_and_the_count() -> None:
    text = "\n".join([*popup("Slack", "Things"), "$ git cherry-pick step-11", "done"])
    assert strip_launcher(text) == ("$ git cherry-pick step-11\ndone", 12)


def test_five_app_names_between_suggestions_and_commands_are_cut() -> None:
    apps = ["Slack", "Things", "ChatGPT", "Ghosty", "Messages"]
    kept, left = strip_launcher("\n".join([*popup(*apps), "content"]))
    assert kept == "content"
    assert left == 15


def test_seven_unknown_lines_after_the_last_interface_line_are_kept() -> None:
    tail = [f"unknown {i}" for i in range(LAUNCHER_GAP + 1)]
    kept, left = strip_launcher("\n".join([*popup(), *tail]))
    assert kept == "\n".join(tail)
    assert left == 10


def test_unknown_lines_within_the_gap_before_an_interface_line_are_cut() -> None:
    inside = [f"app {i}" for i in range(LAUNCHER_GAP)]
    kept, left = strip_launcher("\n".join([FIRST, *inside, "Actions", "content"]))
    assert kept == "content"
    assert left == 2 + LAUNCHER_GAP


def test_unknown_lines_beyond_the_gap_end_the_search() -> None:
    far = [f"app {i}" for i in range(LAUNCHER_GAP + 1)]
    text = "\n".join([FIRST, "Suggestions", *far, "Actions"])
    kept, left = strip_launcher(text)
    assert left == 2
    assert kept == "\n".join([*far, "Actions"])


def test_blank_lines_inside_the_popup_do_not_end_it_and_are_not_counted() -> None:
    text = "\n".join([FIRST, "", "", "", "", "", "", "", "Suggestions", "  ", "Actions", "", "x"])
    assert strip_launcher(text) == ("x", 3)


def test_a_line_before_the_first_line_is_kept() -> None:
    kept, left = strip_launcher("title\n" + "\n".join([*popup(), "body"]))
    assert kept == "title\nbody"
    assert left == 10


def test_text_without_the_first_line_is_returned_unchanged() -> None:
    text = "Slack\nSuggestions\nActions\n"
    assert strip_launcher(text) == (text, 0)


def test_popup_only_returns_an_empty_text() -> None:
    assert strip_launcher("\n".join(popup("Slack"))) == ("", 11)


def test_the_first_line_in_another_case_or_spacing_still_matches() -> None:
    text = "  SEARCH  for apps and   commands...\nSuggestions\nActions\nbody"
    assert strip_launcher(text) == ("body", 3)


def test_a_content_line_called_actions_after_the_gap_is_kept() -> None:
    later = [f"line {i}" for i in range(LAUNCHER_GAP + 2)]
    kept, left = strip_launcher("\n".join([*popup(), *later, "Actions"]))
    assert left == 10
    assert kept == "\n".join([*later, "Actions"])


def test_the_kept_lines_are_unchanged() -> None:
    text = "\n".join(["    indented", FIRST, "Actions", "  $ ls  "])
    assert strip_launcher(text) == ("    indented\n  $ ls  ", 2)


def test_first_line_alone_is_the_popup() -> None:
    assert strip_launcher(f"{FIRST}\nbody") == ("body", 1)


@pytest.mark.parametrize("text", ["", "\n\n", "just text"])
def test_no_popup_in_plain_text(text: str) -> None:
    assert strip_launcher(text) == (text, 0)


# --- punctuation and the upgrade line -------------------------------------------------------------

PROSE = [f"prose line {i}" for i in range(1, 9)]


def test_popup_read_with_full_stops_and_merged_lines_is_cut() -> None:
    popup_lines = [
        "Search for apps and commands...",
        "Upgrade to Raycast v2",
        "Suggestions.",
        "Slack",
        "Things",
        "ChatGPT",
        "Ghostly",
        "Messages",
        "Install Browser Extension Browser",
        "Upgrade",
        "Actions",
    ]
    text = "\n".join([*popup_lines, "> /is-it-dead renewal"])
    assert strip_launcher(text) == ("> /is-it-dead renewal", 11)


def test_popup_that_starts_with_the_upgrade_line_keeps_the_first_and_last_line() -> None:
    lines = [
        "LIVE - CHECK THE STORY",
        "Upgrade to Reactant v2?",
        "Integrations",
        "Slack",
        "Things",
        "ChatGPT",
        "Onesty",
        "Messages",
        "Install Browser Extension",
        "Upgrade",
        "It skips repeated payment messages.",
    ]
    kept, left = strip_launcher("\n".join(lines))
    assert kept == "LIVE - CHECK THE STORY\nIt skips repeated payment messages."
    assert left == 9


def test_upgrade_line_without_interface_lines_is_content() -> None:
    text = "\n".join(["Upgrade to Vue v2", *PROSE])
    assert strip_launcher(text) == (text, 0)


def test_upgrade_line_with_one_interface_line_is_content() -> None:
    text = "\n".join(["Upgrade to Vue v2", "Upgrade", *PROSE])
    assert strip_launcher(text) == (text, 0)


def test_search_line_without_dots_opens_a_block() -> None:
    text = "SEARCH FOR APPS AND COMMANDS\nSuggestions\nActions\nbody"
    assert strip_launcher(text) == ("body", 3)


def test_search_line_wins_over_an_upgrade_line_above_it() -> None:
    text = "\n".join(["title", "Upgrade to Raycast v2", "Actions", FIRST, "Suggestions", "body"])
    kept, left = strip_launcher(text)
    assert kept == "title\nUpgrade to Raycast v2\nActions\nbody"
    assert left == 2


def test_launcher_key_ignores_punctuation_and_case() -> None:
    assert launcher_key("Suggestions.") == launcher_key("suggestions")
    assert launcher_key("Upgrade to Reactant v2?") == "upgradetoreactantv2"


def test_line_key_keeps_punctuation() -> None:
    assert line_key("a.b") != line_key("ab")
