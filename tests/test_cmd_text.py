"""Text lookups: `transcript`, `sounds` and `search` called as pure functions on a synthetic job."""

import argparse
from pathlib import Path
from typing import Any

import pytest

from analyze_video_axi.commands import search, sounds, transcript
from analyze_video_axi.contracts import CliError, Payload
from helpers import JOB_ID, SOUND_EVENTS, TRANSCRIPT_TEXTS, make_job


def call(module: Any, *argv: str) -> Payload:
    parser = argparse.ArgumentParser()
    module.configure(parser)
    return module.run(parser.parse_args(list(argv)))


def usage_error(module: Any, *argv: str) -> CliError:
    with pytest.raises(CliError) as caught:
        call(module, *argv)
    assert caught.value.code == 2
    return caught.value


# --- transcript -----------------------------------------------------------------------------------


def test_transcript_time_window(home: Path) -> None:
    """Time window: only overlapping segments, in time order."""
    make_job(home)
    result = call(transcript, JOB_ID, "--from", "0:02:30", "--to", "0:04:00")
    rows = result.data["segments"]
    assert [r["text"] for r in rows] == TRANSCRIPT_TEXTS[2:4]
    assert [r["start"] for r in rows] == ["0:02:30", "0:03:15"]
    assert result.total == 2
    assert result.rows_key == "segments"


def test_transcript_equivalent_time_formats(home: Path) -> None:
    make_job(home)
    variants = [("0:02:30", "0:04:00"), ("2:30", "4:00"), ("150", "240"), ("150s", "240s")]
    texts = [
        [r["text"] for r in call(transcript, JOB_ID, "--from", a, "--to", b).data["segments"]]
        for a, b in variants
    ]
    assert all(t == texts[0] for t in texts)


def test_transcript_no_speech_in_dead_air(home: Path) -> None:
    """No speech in the window: says 0 segments and that the window is skipped dead air."""
    make_job(home)
    result = call(transcript, JOB_ID, "--from", "0:00:10", "--to", "0:00:50")
    assert "segments" not in result.data
    assert result.total == 0
    assert result.exit_code == 0
    note = result.data["note"]
    assert "0 segments" in note
    assert "dead air" in note
    assert "0:00:00-0:01:00" in note


def test_transcript_gap_outside_dead_air_has_no_dead_air_note(home: Path) -> None:
    make_job(home)
    result = call(transcript, JOB_ID, "--from", "101", "--to", "104")  # between segments 0 and 1
    assert "0 segments" in result.data["note"]
    assert "dead air" not in result.data["note"]


def test_transcript_pointer(home: Path) -> None:
    """Transcript pointer: `source` is the absolute path of transcript.json."""
    job = make_job(home)
    source = Path(call(transcript, JOB_ID).data["source"])
    assert source.is_absolute()
    assert source == job.dir / "transcript.json"
    assert source.exists()


def test_transcript_by_scene(home: Path) -> None:
    make_job(home)  # scene 1 spans 60000..150000
    result = call(transcript, JOB_ID, "--scene", "1")
    assert result.data["scene"] == 1
    assert [r["text"] for r in result.data["segments"]] == TRANSCRIPT_TEXTS[:2]


def test_transcript_scene_out_of_range(home: Path) -> None:
    make_job(home)
    with pytest.raises(CliError) as caught:
        call(transcript, JOB_ID, "--scene", "99")
    assert caught.value.code == 1
    assert "1 to 3" in caught.value.message


def test_transcript_paging_and_fields(home: Path) -> None:
    job = make_job(home)
    result = call(transcript, JOB_ID, "--limit", "5", "--offset", "5", "--fields", "end,scene")
    rows = result.data["segments"]
    assert [r["text"] for r in rows] == TRANSCRIPT_TEXTS[5:10]
    assert result.total == 12
    assert result.offset == 5
    assert set(rows[0]) == {"start", "end", "scene", "text"}
    assert rows[0]["end"] == "0:05:25"  # 60000 + 45000 * 5 + 40000 = 325 s
    assert rows[0]["scene"] == 2
    assert any("--offset 10" in line and job.id in line for line in result.help)


def test_transcript_truncates_long_text_and_full_lifts_it(home: Path) -> None:
    job = make_job(home)
    long_text = "word " * 200
    segments = job.load_transcript()["segments"]
    segments[0]["text"] = long_text
    job.save("transcript", {"segments": segments})
    short = call(transcript, JOB_ID, "--limit", "1")
    assert "chars total" in short.data["segments"][0]["text"]
    assert any("--full" in line for line in short.help)
    full = call(transcript, JOB_ID, "--limit", "1", "--full")
    assert full.data["segments"][0]["text"] == long_text
    assert not any("--full" in line for line in full.help)


def test_transcript_usage_errors(home: Path) -> None:
    make_job(home)
    assert "invalid time" in usage_error(transcript, JOB_ID, "--from", "abc").message
    assert "Valid --fields" in usage_error(transcript, JOB_ID, "--fields", "bogus").help[0]
    usage_error(transcript, JOB_ID, "--scene", "1", "--from", "0:01:00")
    usage_error(transcript, JOB_ID, "--from", "0:05:00", "--to", "0:01:00")
    usage_error(transcript, JOB_ID, "--limit", "0")


def test_transcript_missing_artifact(home: Path) -> None:
    job = make_job(home)
    job.path("transcript").unlink()
    with pytest.raises(CliError) as caught:
        call(transcript, JOB_ID)
    assert "transcript.json" in caught.value.message


# --- sounds ---------------------------------------------------------------------------------------


def test_sounds_lists_events(home: Path) -> None:
    job = make_job(home)
    result = call(sounds, JOB_ID)
    assert result.data["events"] == [
        {"start": "0:03:20", "end": "0:03:30", "label": "Applause", "score": 0.62},
        {"start": "0:06:40", "end": "0:06:50", "label": "Music", "score": 0.41},
    ]
    assert result.total == 2
    assert result.rows_key == "events"
    assert Path(result.data["source"]) == job.dir / "sounds.json"


def test_sounds_filters(home: Path) -> None:
    make_job(home)
    by_label = call(sounds, JOB_ID, "--label", "APPLAUSE")
    assert [e["label"] for e in by_label.data["events"]] == ["Applause"]
    by_window = call(sounds, JOB_ID, "--from", "5:00")
    assert [e["label"] for e in by_window.data["events"]] == ["Music"]
    no_match = call(sounds, JOB_ID, "--label", "dog")
    assert "events" not in no_match.data
    assert "0 sound events match" in no_match.data["note"]
    assert no_match.exit_code == 0


def test_sounds_no_events(home: Path) -> None:
    """No events: states that 0 non-speech sound events were detected."""
    job = make_job(home)
    job.save("sounds", {"window_s": 10.0, "threshold": 0.30, "events": []})
    result = call(sounds, JOB_ID)
    assert "0 non-speech sound events were detected" in result.data["note"]
    assert result.total == 0
    assert result.exit_code == 0


def test_sounds_scene_field_and_usage(home: Path) -> None:
    make_job(home)
    result = call(sounds, JOB_ID, "--fields", "scene")
    assert [e["scene"] for e in result.data["events"]] == [2, 2]
    usage_error(sounds, JOB_ID, "--fields", "bogus")
    usage_error(sounds, JOB_ID, "--to", "abc")


# --- search ---------------------------------------------------------------------------------------


def test_search_term_only_on_screen(home: Path) -> None:
    """Term only on screen: a hit with source `text` at that frame's time."""
    make_job(home)
    result = call(search, JOB_ID, "PARSE(LINE):")
    assert result.data["matches"]["speech"] == 0
    assert result.data["matches"]["text"] == 1
    hits = result.data["hits"]
    assert len(hits) == 1
    assert hits[0]["t"] == "0:02:00"
    assert hits[0]["in"] == "text"
    assert hits[0]["scene"] == 1
    assert "def parse(line):" in hits[0]["snippet"]


def test_search_restricting_sources(home: Path) -> None:
    """Restricting sources: only speech hits and only `speech` in the counts."""
    make_job(home)
    everywhere = call(search, JOB_ID, "parser")
    assert set(everywhere.data["matches"]) == {"speech", "text", "visual", "sound", "scene"}
    assert len({h["in"] for h in everywhere.data["hits"]}) > 1
    result = call(search, JOB_ID, "parser", "--in", "speech")
    assert result.data["matches"] == {"speech": 2}
    assert [h["in"] for h in result.data["hits"]] == ["speech", "speech"]
    assert [h["t"] for h in result.data["hits"]] == ["0:01:45", "0:07:45"]


def test_search_without_matches(home: Path) -> None:
    """Search without matches: definitive empty state, exit 0."""
    make_job(home)
    result = call(search, JOB_ID, "kubernetes")
    assert "hits" not in result.data
    assert result.total == 0
    assert result.exit_code == 0
    assert "0 matches found" in result.data["note"]
    assert "kubernetes" in result.data["note"]
    assert JOB_ID in result.data["note"]
    assert all(count == 0 for count in result.data["matches"].values())


def test_search_every_word_must_occur_in_any_order(home: Path) -> None:
    make_job(home)
    both = call(search, JOB_ID, "diagram", "pipeline", "--in", "speech")
    assert [h["t"] for h in both.data["hits"]] == ["0:07:00"]
    assert call(search, JOB_ID, "diagram kubernetes", "--in", "speech").total == 0


def test_search_hits_in_time_order_with_counts_before_limit(home: Path) -> None:
    make_job(home)
    full = call(search, JOB_ID, "parser", "--limit", "100")
    times = [h["t"] for h in full.data["hits"]]
    assert times == sorted(times, key=lambda t: [int(p) for p in t.split(":")])
    paged = call(search, JOB_ID, "parser", "--limit", "2", "--offset", "1")
    assert len(paged.data["hits"]) == 2
    assert paged.data["hits"] == full.data["hits"][1:3]
    assert paged.total == full.total == len(full.data["hits"])
    assert sum(paged.data["matches"].values()) == paged.total
    assert any("--offset 3" in line for line in paged.help)


def test_search_sound_and_scene_sources(home: Path) -> None:
    make_job(home)
    sound = call(search, JOB_ID, "applause", "--in", "sound")
    assert sound.data["hits"] == [
        {"t": "0:03:20", "in": "sound", "scene": 2, "snippet": "Applause (0.62)"}
    ]
    assert SOUND_EVENTS[0]["label"] == "Applause"
    scene = call(search, JOB_ID, "goals agenda", "--in", "scene")
    assert [(h["in"], h["scene"]) for h in scene.data["hits"]] == [("scene", 1)]


def test_search_snippet_is_capped_around_the_first_word(home: Path) -> None:
    job = make_job(home)
    segments = job.load_transcript()["segments"]
    segments[0]["text"] = "filler " * 80 + "NEEDLE " + "filler " * 80
    job.save("transcript", {"segments": segments})
    hit = call(search, JOB_ID, "needle", "--in", "speech").data["hits"][0]
    assert len(hit["snippet"]) <= 200
    assert "NEEDLE" in hit["snippet"]
    assert hit["snippet"].startswith("...")
    assert hit["snippet"].endswith("...")


def test_search_works_when_later_artifacts_are_absent(home: Path) -> None:
    job = make_job(home)
    job.path("frames").unlink()
    job.path("scenes").unlink()
    result = call(search, JOB_ID, "parser")
    assert set(result.data["matches"]) == {"speech", "sound"}
    assert {h["in"] for h in result.data["hits"]} == {"speech"}
    assert all(h["scene"] == "" for h in result.data["hits"])
    assert [u.split(":")[0] for u in result.data["unavailable"]] == ["text", "visual", "scene"]
    with pytest.raises(CliError) as caught:
        call(search, JOB_ID, "parser", "--in", "text")
    assert "frames.json" in caught.value.message


def test_search_usage_errors(home: Path) -> None:
    make_job(home)
    assert "Valid --in" in usage_error(search, JOB_ID, "x", "--in", "video").help[0]
    usage_error(search, JOB_ID, "   ")
    usage_error(search, JOB_ID, "x", "--limit", "0")
