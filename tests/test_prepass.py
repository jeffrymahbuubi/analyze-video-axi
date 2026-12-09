"""Tests of the pre-pass: probe, dead-air detection and rule, audio extraction (U4)."""

import wave
from collections.abc import Sequence
from pathlib import Path

import pytest

from analyze_video_axi.contracts import (
    AudioIndex,
    CliError,
    DeadRange,
    IndexOptions,
    Job,
    Media,
    Range,
    StageContext,
)
from analyze_video_axi.media.deadair import SETTINGS, kept_ranges, parse_ranges, plan_dead_air
from analyze_video_axi.media.ffmpeg import ffmpeg_bin, run_tool
from analyze_video_axi.media.probe import parse_probe, probe_media
from analyze_video_axi.stages import audio as audio_stage
from analyze_video_axi.stages import deadair as deadair_stage
from analyze_video_axi.stages import probe as probe_stage
from analyze_video_axi.store import create_job
from helpers import make_video

OPTIONS: IndexOptions = {
    "skip_dead_air": True,
    "max_frames": 900,
    "scene_threshold": 0.10,
    "device": "auto",
}

# Measured silence ranges of the raw workshop file (seconds) and its duration.
WORKSHOP_SILENCE_S = [
    (0, 623),
    (639, 921),
    (3424, 3762),
    (7039, 7374),
    (8041, 8057),
    (9385, 9400),
    (10792, 12111.22),
]
WORKSHOP_DURATION_MS = 12_111_220


def _ms(pairs: Sequence[tuple[float, float]]) -> list[list[int]]:
    return [[round(a * 1000), round(b * 1000)] for a, b in pairs]


def _job(tmp_path: Path, video: Path) -> Job:
    return create_job(video, "0123456789abcdef", {**OPTIONS})


def _no_progress(done: int, total: int) -> None:
    del done, total


def _ctx(job: Job, video: Path, options: IndexOptions | None = None) -> StageContext:
    return StageContext(job=job, video=video, options=options or {**OPTIONS}, progress=_no_progress)


# --- parser -----------------------------------------------------------------------------------

SILENCE_LOG = """\
[silencedetect @ 0x1] silence_start: -0.00133
[silencedetect @ 0x1] silence_end: 623.4 | silence_duration: 623.4
[silencedetect @ 0x1] silence_start: 3423.6
frame=  1 fps=0.0 q=-0.0 size=N/A
[silencedetect @ 0x1] silence_end: 3762.95 | silence_duration: 339.3
[silencedetect @ 0x1] silence_start: 10792.1
"""

FREEZE_LOG = """\
[Parsed_freezedetect_1 @ 0x2] lavfi.freezedetect.freeze_start: 5
[Parsed_freezedetect_1 @ 0x2] lavfi.freezedetect.freeze_duration: 22
[Parsed_freezedetect_1 @ 0x2] lavfi.freezedetect.freeze_end: 27
"""


def test_parse_silence_clamps_negative_start_and_closes_open_range() -> None:
    ranges = parse_ranges(SILENCE_LOG, "silence", 12_111_220)
    assert ranges == [[0, 623_400], [3_423_600, 3_762_950], [10_792_100, 12_111_220]]


def test_parse_freeze_lines_ignore_silence_and_duration_lines() -> None:
    assert parse_ranges(FREEZE_LOG + SILENCE_LOG, "freeze", 100_000) == [[5000, 27_000]]


def test_parse_clamps_end_to_duration() -> None:
    log = "silence_start: 90\nsilence_end: 130.5 | silence_duration: 40.5\n"
    assert parse_ranges(log, "silence", 100_000) == [[90_000, 100_000]]


# --- rule: "Workshop recording", "Short pause", "Static slide with narration" -----------------


def _span(dead: list[DeadRange]) -> list[tuple[int, int]]:
    return [(d["start_ms"] // 1000, d["end_ms"] // 1000) for d in dead]


def test_workshop_recording_gives_four_dead_ranges() -> None:
    dead, candidates = plan_dead_air(
        _ms(WORKSHOP_SILENCE_S), [], WORKSHOP_DURATION_MS, has_audio=True
    )
    assert _span(dead) == [(0, 921), (3424, 3762), (7039, 7374), (10792, 12111)]
    assert {d["reason"] for d in dead} == {"silence"}
    assert candidates == []
    kept = kept_ranges(dead, WORKSHOP_DURATION_MS)
    assert [(k["start_ms"] // 1000, k["end_ms"] // 1000) for k in kept] == [
        (921, 3424),
        (3762, 7039),
        (7374, 10792),
    ]


def test_dead_range_ending_just_before_the_end_runs_to_the_end() -> None:
    dead, _ = plan_dead_air(_ms([(100, 199.4)]), [], 200_000, has_audio=True)
    assert dead == [{"start_ms": 100_000, "end_ms": 200_000, "reason": "silence"}]
    assert kept_ranges(dead, 200_000) == [{"start_ms": 0, "end_ms": 100_000}]


def test_short_pause_is_not_dead_air() -> None:
    dead, _ = plan_dead_air(_ms([(100, 116)]), [], 600_000, has_audio=True)
    assert dead == []


def test_two_short_silences_merge_within_gap() -> None:
    # 40 s + 40 s separated by 20 s: merged 100 s >= 60 s, so dead; 30 s apart-or-less merges.
    dead, _ = plan_dead_air(_ms([(0, 40), (60, 100)]), [], 600_000, has_audio=True)
    assert _span(dead) == [(0, 100)]
    far, _ = plan_dead_air(_ms([(0, 40), (80, 100)]), [], 600_000, has_audio=True)
    assert far == []


def test_static_slide_with_narration_is_a_kept_candidate() -> None:
    freeze = _ms([(100, 280)])
    dead, candidates = plan_dead_air([], freeze, 600_000, has_audio=True)
    assert dead == []
    assert candidates == [{"start_ms": 100_000, "end_ms": 280_000, "reason": "freeze"}]
    assert kept_ranges(dead, 600_000) == [{"start_ms": 0, "end_ms": 600_000}]


def test_freeze_inside_dead_air_is_not_a_candidate() -> None:
    silence = _ms([(0, 200)])
    freeze = _ms([(10, 150), (180, 260)])
    dead, candidates = plan_dead_air(silence, freeze, 600_000, has_audio=True)
    assert _span(dead) == [(0, 200)]
    assert candidates == [{"start_ms": 200_000, "end_ms": 260_000, "reason": "freeze"}]


def test_without_audio_frozen_ranges_decide() -> None:
    freeze = _ms([(0, 30), (45, 100), (300, 340)])
    dead, candidates = plan_dead_air([], freeze, 600_000, has_audio=False)
    assert _span(dead) == [(0, 100)]
    assert dead[0]["reason"] == "freeze"
    assert candidates == []


def test_kept_ranges_complement() -> None:
    dead: list[DeadRange] = [
        {"start_ms": 0, "end_ms": 10, "reason": "silence"},
        {"start_ms": 50, "end_ms": 100, "reason": "silence"},
    ]
    assert kept_ranges(dead, 100) == [{"start_ms": 10, "end_ms": 50}]
    assert kept_ranges([], 100) == [{"start_ms": 0, "end_ms": 100}]


# --- probe -----------------------------------------------------------------------------------


def test_probe_clip_with_audio(tmp_path: Path, ffmpeg: str) -> None:
    media = probe_media(make_video(tmp_path / "a.mp4", seconds=12))
    assert media["has_audio"] is True
    assert (media["width"], media["height"]) == (320, 240)
    assert media["fps"] == 10.0
    assert media["video_codec"] == "h264"
    assert 11_800 <= media["duration_ms"] <= 12_300


def test_probe_clip_without_audio(tmp_path: Path, ffmpeg: str) -> None:
    media = probe_media(make_video(tmp_path / "b.mp4", seconds=6, audio=False))
    assert media["has_audio"] is False


def test_probe_audio_only_file_has_no_video_stream(tmp_path: Path, ffmpeg: str) -> None:
    wav = tmp_path / "tone.wav"
    cmd = [ffmpeg_bin(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=d=1", str(wav)]
    run_tool(cmd, timeout=60)
    with pytest.raises(CliError, match="no video stream"):
        probe_media(wav)


def test_probe_missing_and_non_media_files(tmp_path: Path, ffmpeg: str) -> None:
    with pytest.raises(CliError, match="does not exist"):
        probe_media(tmp_path / "nope.mp4")
    junk = tmp_path / "junk.mp4"
    junk.write_text("not a video", encoding="utf-8")
    with pytest.raises(CliError, match="not a readable video"):
        probe_media(junk)


def test_parse_probe_ignores_cover_art() -> None:
    data = {
        "streams": [
            {"codec_type": "video", "disposition": {"attached_pic": 1}, "width": 10, "height": 10},
            {"codec_type": "audio"},
        ],
        "format": {"duration": "3.0"},
    }
    with pytest.raises(CliError, match="no video stream"):
        parse_probe(data, "song.mp3")


def test_probe_stage_returns_media(home: Path, tmp_path: Path, ffmpeg: str) -> None:
    video = make_video(tmp_path / "v.mp4", seconds=6)
    result = probe_stage.run(_ctx(_job(tmp_path, video), video))
    assert result.media is not None
    assert result.media["has_audio"] is True
    assert result.items == 1


# --- deadair stage ---------------------------------------------------------------------------


def test_deadair_detection_on_a_real_clip(home: Path, tmp_path: Path, ffmpeg: str) -> None:
    video = make_video(tmp_path / "v.mp4", seconds=12)
    job = _job(tmp_path, video)
    result = deadair_stage.run(_ctx(job, video))
    doc = job.load_deadair()
    assert doc["dead"] == []  # 4 s of silence is far below 15 s
    assert doc["settings"]["min_dead_s"] == 60.0
    assert doc["kept"] == [{"start_ms": 0, "end_ms": probe_media(video)["duration_ms"]}]
    assert result.items == 0


def _fake_long_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend the file is 10 minutes long with audio; detection returns fixed ranges."""
    media: Media = {
        "duration_ms": 600_000,
        "width": 320,
        "height": 240,
        "fps": 10.0,
        "video_codec": "h264",
        "has_audio": True,
    }

    def fake_detect(_video: Path, _media: Media) -> tuple[list[list[int]], list[list[int]]]:
        return [[0, 70_000]], [[100_000, 130_000]]

    def fake_media(ctx: StageContext) -> Media:
        del ctx
        return media

    monkeypatch.setattr(deadair_stage, "_media", fake_media)
    monkeypatch.setattr(deadair_stage, "detect_ranges", fake_detect)


def test_deadair_stage_skips_dead_range_and_lists_candidate(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    job = _job(tmp_path, video)
    _fake_long_clip(monkeypatch)
    result = deadair_stage.run(_ctx(job, video))
    doc = job.load_deadair()
    assert doc["dead"] == [{"start_ms": 0, "end_ms": 70_000, "reason": "silence"}]
    assert doc["candidates"] == [{"start_ms": 100_000, "end_ms": 130_000, "reason": "freeze"}]
    assert doc["kept"] == [{"start_ms": 70_000, "end_ms": 600_000}]
    assert result.items == 1


def test_no_skip_dead_air_records_ranges_and_keeps_whole_file(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    job = _job(tmp_path, video)
    _fake_long_clip(monkeypatch)
    deadair_stage.run(_ctx(job, video, {**OPTIONS, "skip_dead_air": False}))
    doc = job.load_deadair()
    assert doc["dead"] == [{"start_ms": 0, "end_ms": 70_000, "reason": "silence"}]
    assert doc["kept"] == [{"start_ms": 0, "end_ms": 600_000}]


# --- audio stage -----------------------------------------------------------------------------


def _wav_info(path: Path) -> tuple[int, int, float]:
    with wave.open(str(path), "rb") as handle:
        return (
            handle.getframerate(),
            handle.getnchannels(),
            handle.getnframes() / handle.getframerate(),
        )


def test_audio_one_wav_per_kept_range(home: Path, tmp_path: Path, ffmpeg: str) -> None:
    video = make_video(tmp_path / "v.mp4", seconds=12)
    job = _job(tmp_path, video)
    kept: list[Range] = [{"start_ms": 0, "end_ms": 3000}, {"start_ms": 5000, "end_ms": 9500}]
    job.save(
        "deadair",
        {
            "settings": SETTINGS,
            "silence": [],
            "freeze": [],
            "dead": [],
            "candidates": [],
            "kept": kept,
        },
    )
    result = audio_stage.run(_ctx(job, video))
    index: AudioIndex = job.load_audio()
    assert result.items == 2
    assert index["sample_rate"] == 16000
    assert [w["file"] for w in index["wavs"]] == [
        "work/audio/a00000000.wav",
        "work/audio/a00005000.wav",
    ]
    for wav, item in zip(index["wavs"], kept, strict=True):
        assert (wav["start_ms"], wav["end_ms"]) == (item["start_ms"], item["end_ms"])
        rate, channels, seconds = _wav_info(job.dir / wav["file"])
        assert (rate, channels) == (16000, 1)
        assert seconds == pytest.approx((item["end_ms"] - item["start_ms"]) / 1000, abs=0.1)


def test_audio_skipped_without_audio_stream(home: Path, tmp_path: Path, ffmpeg: str) -> None:
    video = make_video(tmp_path / "silent.mp4", seconds=6, audio=False)
    job = _job(tmp_path, video)
    result = audio_stage.run(_ctx(job, video))
    assert result.skipped is True
    assert job.load_audio() == {"sample_rate": 16000, "wavs": []}
