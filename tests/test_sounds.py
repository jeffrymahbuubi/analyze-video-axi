"""Tests for the sounds stage (U7): event merging, the stage with a fake backend, one GPU test."""

import importlib.util
import math
import os
import struct
import time
import wave
from pathlib import Path

import pytest

from analyze_video_axi import backends
from analyze_video_axi.backends.torch.sound import SAMPLE_RATE, read_wav, split_windows
from analyze_video_axi.contracts import AudioIndex, CliError, IndexOptions, Job, StageContext, Wav
from analyze_video_axi.stages import sounds
from analyze_video_axi.stages.sounds import IGNORE_LABELS, merge_events
from helpers import FakeSound, make_job

CPU_OPTIONS: IndexOptions = {
    "skip_dead_air": True,
    "max_frames": 900,
    "scene_threshold": 0.10,
    "device": "cpu",
}


def write_wav(path: Path, samples: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def make_ctx(job: Job, progress: list[tuple[int, int]] | None = None) -> StageContext:
    seen = progress if progress is not None else []
    return StageContext(
        job=job,
        video=job.dir / "video.mp4",
        options=CPU_OPTIONS,
        progress=lambda done, total: seen.append((done, total)),
    )


def set_audio(job: Job, wavs: list[tuple[int, int]]) -> None:
    """Replace `audio.json` with WAV entries (start_ms, end_ms) and create their files."""
    entries: list[Wav] = []
    for start_ms, end_ms in wavs:
        file = f"work/audio/a{start_ms:08d}.wav"
        write_wav(job.dir / file, [0] * 1600)
        entries.append({"file": file, "start_ms": start_ms, "end_ms": end_ms})
    audio: AudioIndex = {"sample_rate": 16000, "wavs": entries}
    job.save("audio", audio)


def use_backend(monkeypatch: pytest.MonkeyPatch, backend: FakeSound) -> None:
    def factory(device: str) -> FakeSound:
        return backend

    monkeypatch.setattr(backends, "get_sound", factory)


def forbid_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    def factory(device: str) -> FakeSound:
        raise AssertionError("the model must not load")

    monkeypatch.setattr(backends, "get_sound", factory)


# --- merge_events -----------------------------------------------------------------------------


def test_applause_merges_into_one_event() -> None:
    # applause 0:50:00 to 0:50:20 = two 10 s windows starting at 3,000,000 ms
    windows = [[("Applause", 0.55), ("Speech", 0.9)], [("Applause", 0.71)], [("Music", 0.1)]]
    events = merge_events(windows, 3_000_000, 10.0, 0.30, IGNORE_LABELS)
    assert events == [
        {"start_ms": 3_000_000, "end_ms": 3_020_000, "label": "Applause", "score": 0.71}
    ]


def test_speech_only_gives_no_events() -> None:
    windows = [
        [("Speech", 0.95), ("Male speech, man speaking", 0.8), ("Silence", 0.6)],
        [("Speech", 0.9), ("Conversation", 0.5)],
    ]
    assert merge_events(windows, 0, 10.0, 0.30, IGNORE_LABELS) == []


def test_threshold_is_inclusive_and_gap_splits_events() -> None:
    windows = [[("Music", 0.30)], [("Music", 0.29)], [("Music", 0.40)]]
    events = merge_events(windows, 1000, 10.0, 0.30, IGNORE_LABELS)
    assert [(e["start_ms"], e["end_ms"], e["score"]) for e in events] == [
        (1000, 11_000, 0.30),
        (21_000, 31_000, 0.40),
    ]


def test_events_sorted_and_last_window_clamped() -> None:
    windows = [[("Music", 0.5), ("Applause", 0.4)], [("Music", 0.6)]]
    events = merge_events(windows, 0, 10.0, 0.30, IGNORE_LABELS, end_ms=14_500)
    assert [(e["label"], e["start_ms"], e["end_ms"]) for e in events] == [
        ("Applause", 0, 10_000),
        ("Music", 0, 14_500),
    ]


# --- backend helpers (no torch needed) -----------------------------------------------------------


def test_split_windows_drops_a_last_window_shorter_than_one_second(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    write_wav(path, [1000] * (SAMPLE_RATE * 25 + 8000))  # 25.5 s -> 10, 10, 5.5 s
    samples = read_wav(path)
    assert [len(w) / SAMPLE_RATE for w in split_windows(samples, 10.0)] == [10.0, 10.0, 5.5]
    write_wav(path, [1000] * (SAMPLE_RATE * 20 + 8000))  # 20.5 s -> last window 0.5 s is dropped
    assert [len(w) / SAMPLE_RATE for w in split_windows(read_wav(path), 10.0)] == [10.0, 10.0]


def test_read_wav_scales_to_unit_range(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    write_wav(path, [0, 16384, -32768])
    samples = read_wav(path)
    assert samples.tolist() == [0.0, 0.5, -1.0]


def test_read_wav_rejects_other_sample_rates(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x00\x00" * 8000)
    with pytest.raises(CliError):
        read_wav(path)


# --- stage with FakeSound ------------------------------------------------------------------------


def test_stage_writes_events_and_closes_backend_once(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    set_audio(job, [(3_000_000, 3_040_000)])
    fake_sound = FakeSound([[("Applause", 0.5)], [("Applause", 0.7)], [("Speech", 0.9)]])
    use_backend(monkeypatch, fake_sound)
    progress: list[tuple[int, int]] = []

    result = sounds.run(make_ctx(job, progress))

    assert result.items == 1 and not result.skipped
    assert fake_sound.close_calls == 1
    assert fake_sound.calls[0][1:] == (10.0, 5)
    assert progress == [(1, 1)]
    doc = job.load_sounds()
    assert doc["window_s"] == 10.0 and doc["threshold"] == 0.30
    assert doc["events"] == [
        {"start_ms": 3_000_000, "end_ms": 3_020_000, "label": "Applause", "score": 0.7}
    ]


def test_events_start_inside_kept_ranges_only(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = make_job(home)  # dead air 0..60000, kept 60000..600000
    deadair = job.load_deadair()
    fake_sound = FakeSound([[("Music", 0.8)], [("Music", 0.6)], [("Music", 0.5)]])
    use_backend(monkeypatch, fake_sound)

    sounds.run(make_ctx(job))

    dead = deadair["dead"][0]
    events = job.load_sounds()["events"]
    assert events and all(e["start_ms"] >= dead["end_ms"] for e in events)
    assert events[0]["start_ms"] == deadair["kept"][0]["start_ms"]
    # the one WAV is 0.1 s of audio in the fixture, but the range is 540 s: clamp to the range
    assert events[-1]["end_ms"] <= deadair["kept"][0]["end_ms"]


def test_each_wav_is_offset_by_its_start_and_ranges_do_not_merge(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    set_audio(job, [(60_000, 70_000), (200_000, 210_000)])
    fake_sound = FakeSound([[("Music", 0.8)]])
    use_backend(monkeypatch, fake_sound)

    sounds.run(make_ctx(job))

    events = job.load_sounds()["events"]
    assert [(e["start_ms"], e["end_ms"]) for e in events] == [(60_000, 70_000), (200_000, 210_000)]
    assert fake_sound.close_calls == 1


def test_speech_only_stage_is_done_with_zero_events(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    fake_sound = FakeSound([[("Speech", 0.97)], [("Speech", 0.9), ("Silence", 0.4)]])
    use_backend(monkeypatch, fake_sound)

    result = sounds.run(make_ctx(job))

    assert not result.skipped and result.items == 0
    assert job.load_sounds()["events"] == []


def test_no_audio_stream_is_skipped_without_loading_a_model(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    manifest = job.manifest()
    assert manifest["media"] is not None
    manifest["media"]["has_audio"] = False
    job.save_manifest(manifest)

    forbid_backend(monkeypatch)

    result = sounds.run(make_ctx(job))

    assert result.skipped


def test_empty_audio_index_is_skipped(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = make_job(home)
    job.save("audio", {"sample_rate": 16000, "wavs": []})
    forbid_backend(monkeypatch)

    assert sounds.run(make_ctx(job)).skipped


def test_missing_work_file_names_from_stage_audio(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    for wav in (job.dir / "work" / "audio").glob("*.wav"):
        wav.unlink()
    forbid_backend(monkeypatch)

    with pytest.raises(CliError) as err:
        sounds.run(make_ctx(job))

    assert any("--from-stage audio" in line for line in err.value.help)


def test_backend_closed_when_classify_fails(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = make_job(home)
    fake_sound = FakeSound(error=RuntimeError("boom"))
    use_backend(monkeypatch, fake_sound)

    with pytest.raises(RuntimeError):
        sounds.run(make_ctx(job))

    assert fake_sound.close_calls == 1


# --- GPU test ----------------------------------------------------------------------------------


@pytest.mark.gpu
def test_ast_classifies_generated_audio_on_gpu(
    tmp_path: Path, ffmpeg: str, capsys: pytest.CaptureFixture[str]
) -> None:
    import torch
    from transformers.utils.import_utils import is_speech_available

    from analyze_video_axi.backends.torch import runtime
    from analyze_video_axi.media.ffmpeg import run_tool

    wav_path = tmp_path / "tone.wav"
    tone = [
        int(8000 * math.sin(2 * math.pi * 440 * i / SAMPLE_RATE)) for i in range(SAMPLE_RATE * 10)
    ]
    write_wav(wav_path, tone + [0] * (SAMPLE_RATE * 10))

    started = time.perf_counter()
    backend = backends.get_sound("auto")
    loaded = time.perf_counter() - started
    try:
        started = time.perf_counter()
        windows = backend.classify(wav_path, window_s=10.0, top_k=5)
        seconds = time.perf_counter() - started
        assert len(windows) == 2
        assert all(len(w) == 5 for w in windows)
        assert all(0.0 <= s <= 1.0 for w in windows for _, s in w)

        slice_path = Path(os.environ.get("ANALYZE_VIDEO_AXI_SLICE", ""))
        slice_windows: list[list[tuple[str, float]]] = []
        if slice_path.is_file():
            slice_wav = tmp_path / "slice60.wav"
            run_tool(
                [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(slice_path),
                    "-t",
                    "60",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(slice_wav),
                ],
                timeout=120,
            )
            slice_windows = backend.classify(slice_wav, window_s=10.0, top_k=5)
        peak = runtime.vram_peak_mb()
    finally:
        backend.close()

    torchaudio_installed = importlib.util.find_spec("torchaudio") is not None
    with capsys.disabled():
        print(f"\ncuda={torch.cuda.is_available()} load={loaded:.1f}s classify(20s)={seconds:.2f}s")
        speech = is_speech_available()
        print(f"torchaudio installed={torchaudio_installed} transformers speech_available={speech}")
        print(f"tone window labels: {windows[0]}")
        print(f"silence window labels: {windows[1]}")
        for i, labels in enumerate(slice_windows):
            print(f"slice window {i}: {labels}")
        print(f"vram peak: {peak} MB")
    assert not torchaudio_installed  # the numpy feature path was used


def test_stage_passes_the_raw_device_option_to_the_backend(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(home)
    seen: list[str] = []

    def factory(device: str) -> FakeSound:
        seen.append(device)
        return FakeSound()

    monkeypatch.setattr(backends, "get_sound", factory)
    ctx = make_ctx(job)
    ctx.options["device"] = "auto"

    sounds.run(ctx)

    assert seen == ["auto"]
