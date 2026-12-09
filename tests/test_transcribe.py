import itertools
import os
import time
import wave
from pathlib import Path
from typing import Any

import pytest

from analyze_video_axi import backends
from analyze_video_axi.backends.torch import asr as asr_module
from analyze_video_axi.contracts import (
    AudioIndex,
    CliError,
    IndexOptions,
    Job,
    Segment,
    StageContext,
    Wav,
)
from analyze_video_axi.stages import transcribe
from helpers import FakeAsr, make_job

SLICE = Path(__file__).resolve().parents[1] / "resources" / "slice-0033-0038.mp4"
OPTIONS: IndexOptions = {
    "skip_dead_air": True,
    "max_frames": 900,
    "scene_threshold": 0.10,
    "device": "auto",
}


def seg(start_ms: int, end_ms: int, text: str) -> Segment:
    return {"start_ms": start_ms, "end_ms": end_ms, "text": text}


def write_wav(path: Path, seconds: float = 0.1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * int(16000 * seconds))


def set_audio(job: Job, ranges: list[tuple[int, int]], *, write_files: bool = True) -> None:
    wavs: list[Wav] = []
    for start, end in ranges:
        rel = f"work/audio/a{start:08d}.wav"
        if write_files:
            write_wav(job.dir / rel)
        wavs.append({"file": rel, "start_ms": start, "end_ms": end})
    audio: AudioIndex = {"sample_rate": 16000, "wavs": wavs}
    job.save("audio", audio)


def make_ctx(job: Job, progress: list[tuple[int, int]] | None = None) -> StageContext:
    calls = progress if progress is not None else []
    return StageContext(
        job=job,
        video=job.dir / "video.mp4",
        options=OPTIONS,
        progress=lambda done, total: calls.append((done, total)),
    )


def use_fake(monkeypatch: pytest.MonkeyPatch, fake: FakeAsr) -> list[str]:
    devices: list[str] = []

    def get_asr(device: str) -> FakeAsr:
        devices.append(device)
        return fake

    monkeypatch.setattr(backends, "get_asr", get_asr)
    return devices


def test_timestamps_after_a_break_are_source_time(home: Path, monkeypatch: pytest.MonkeyPatch):
    job = make_job(home)
    set_audio(job, [(3_900_000, 3_960_000)])  # kept range starts at 1:05:00 after a break
    fake = FakeAsr([seg(0, 2_000, "after the break")])
    use_fake(monkeypatch, fake)

    result = transcribe.run(make_ctx(job))

    assert result.items == 1 and not result.skipped
    assert job.load_transcript()["segments"] == [seg(3_900_000, 3_902_000, "after the break")]
    assert fake.calls == [job.dir / "work/audio/a03900000.wav"]


def test_video_without_audio_is_skipped(home: Path, monkeypatch: pytest.MonkeyPatch):
    job = make_job(home)
    set_audio(job, [])
    devices = use_fake(monkeypatch, FakeAsr())

    result = transcribe.run(make_ctx(job))

    assert result.skipped and result.items == 0
    assert devices == []  # the model is never loaded
    assert job.load_transcript() == {"segments": []}


def test_segments_are_shifted_filtered_clamped_and_sorted(
    home: Path, monkeypatch: pytest.MonkeyPatch
):
    job = make_job(home)
    set_audio(job, [(10_000, 20_000), (50_000, 70_000)])
    # Same fake answer for both wavs, relative to each wav's start.
    fake = FakeAsr(
        [
            seg(5_000, 6_000, "  late  "),
            seg(1_000, 2_000, "early"),
            seg(3_000, 4_000, "   "),  # empty text: dropped
            seg(9_000, 15_000, "runs past the range"),  # end clamped to the range end
            seg(12_000, 13_000, "starts past the range"),  # dropped for the 10 s range
        ]
    )
    use_fake(monkeypatch, fake)

    result = transcribe.run(make_ctx(job))

    texts = [(s["start_ms"], s["end_ms"], s["text"]) for s in job.load_transcript()["segments"]]
    assert texts == [
        (11_000, 12_000, "early"),
        (15_000, 16_000, "late"),
        (19_000, 20_000, "runs past the range"),
        (51_000, 52_000, "early"),
        (55_000, 56_000, "late"),
        (59_000, 65_000, "runs past the range"),
        (62_000, 63_000, "starts past the range"),
    ]
    assert result.items == 7


def test_backend_is_closed_once_and_progress_is_reported(
    home: Path, monkeypatch: pytest.MonkeyPatch
):
    job = make_job(home)
    set_audio(job, [(0, 10_000), (20_000, 30_000)])
    fake = FakeAsr([seg(0, 1_000, "hello")])
    devices = use_fake(monkeypatch, fake)
    progress: list[tuple[int, int]] = []

    transcribe.run(make_ctx(job, progress))

    assert fake.close_calls == 1
    assert devices == ["auto"]
    assert progress == [(0, 2), (1, 2), (2, 2)]


def test_backend_is_closed_when_transcription_fails(home: Path, monkeypatch: pytest.MonkeyPatch):
    job = make_job(home)
    set_audio(job, [(0, 10_000)])
    fake = FakeAsr(error=RuntimeError("boom"))
    use_fake(monkeypatch, fake)
    before = job.path("transcript").read_text(encoding="utf-8")

    with pytest.raises(RuntimeError, match="boom"):
        transcribe.run(make_ctx(job))

    assert fake.close_calls == 1
    assert job.path("transcript").read_text(encoding="utf-8") == before  # nothing half-written


def test_missing_work_files_name_the_stage_to_rerun(home: Path, monkeypatch: pytest.MonkeyPatch):
    job = make_job(home)
    set_audio(job, [(0, 10_000)], write_files=False)
    devices = use_fake(monkeypatch, FakeAsr())

    with pytest.raises(CliError) as err:
        transcribe.run(make_ctx(job))

    assert any("--from-stage audio" in line for line in err.value.help)
    assert devices == []


def test_stage_without_audio_artifact_fails(home: Path, monkeypatch: pytest.MonkeyPatch):
    job = make_job(home)
    job.path("audio").unlink()
    use_fake(monkeypatch, FakeAsr())

    with pytest.raises(CliError, match=r"audio\.json"):
        transcribe.run(make_ctx(job))


# --- TorchAsr result handling, without a model -------------------------------------------------


class FakePipe:
    def __init__(self, outputs: list[Any]) -> None:
        self.outputs = outputs
        self.calls: list[dict[str, Any]] = []

    def __call__(self, audio: Any, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def torch_asr(pipe: FakePipe, device: str = "cpu") -> asr_module.TorchAsr:
    asr = object.__new__(asr_module.TorchAsr)
    asr._device = device  # pyright: ignore[reportPrivateUsage]
    asr._pipe = pipe  # pyright: ignore[reportPrivateUsage]
    return asr


def test_read_wav_converts_pcm_to_float(tmp_path: Path):
    path = tmp_path / "a.wav"
    write_wav(path, seconds=0.5)
    audio = asr_module.read_wav(path)
    assert audio.dtype.name == "float32" and audio.shape == (8000,) and not audio.any()


def test_read_wav_rejects_other_formats(tmp_path: Path):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(b"\x00\x00" * 4)
    with pytest.raises(CliError, match="16 kHz mono"):
        asr_module.read_wav(path)


def test_torch_asr_builds_clamped_non_overlapping_segments(tmp_path: Path):
    path = tmp_path / "a.wav"
    write_wav(path, seconds=10)
    pipe = FakePipe(
        [
            {
                "text": "x",
                "chunks": [
                    {"text": " one ", "timestamp": (0.0, 3.02)},
                    {"text": "  ", "timestamp": (3.0, 4.0)},
                    {"text": "two", "timestamp": (3.0, 6.0)},  # overlaps "one" by 20 ms
                    {"text": "three", "timestamp": (9.5, None)},  # open end: until the wav ends
                    {"text": "four", "timestamp": (11.0, 12.0)},  # past the end: clamped
                ],
            }
        ]
    )

    segments = torch_asr(pipe).transcribe(path)

    assert segments == [
        seg(0, 3_020, "one"),
        seg(3_020, 6_000, "two"),
        seg(9_500, 10_000, "three"),
        seg(10_000, 10_000, "four"),
    ]
    assert pipe.calls[0]["return_timestamps"] is True


def test_torch_asr_retries_once_after_cuda_out_of_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import torch

    path = tmp_path / "a.wav"
    write_wav(path, seconds=2)
    monkeypatch.setattr(asr_module, "OOM_PAUSE_S", 0.0)
    ok = {"text": "x", "chunks": [{"text": "hi", "timestamp": (0.0, 1.0)}]}
    pipe = FakePipe([torch.cuda.OutOfMemoryError("out of memory"), ok])
    assert torch_asr(pipe, "cuda").transcribe(path) == [seg(0, 1_000, "hi")]

    pipe = FakePipe([torch.cuda.OutOfMemoryError("a"), torch.cuda.OutOfMemoryError("b")])
    with pytest.raises(torch.cuda.OutOfMemoryError):
        torch_asr(pipe, "cuda").transcribe(path)
    assert len(pipe.calls) == 2


# --- real model ---------------------------------------------------------------------------------


@pytest.mark.gpu
def test_torch_asr_on_slice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """60 s of the benchmark slice through the real distil-large-v3.5 on the GPU.

    A 60 s clip is longer than Whisper's 30 s window, so this settles the long-form risk: the
    segments must be non-empty, monotonic and non-overlapping, and cover the whole clip.
    """
    import torch

    from analyze_video_axi.media.ffmpeg import ffmpeg_bin, run_tool

    if not SLICE.exists():
        pytest.skip(f"benchmark slice not found: {SLICE}")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    models = os.environ.get("ANALYZE_VIDEO_AXI_MODELS")
    if not models:
        pytest.skip("ANALYZE_VIDEO_AXI_MODELS is not set")
    monkeypatch.setenv("ANALYZE_VIDEO_AXI_MODELS", models)

    wav = tmp_path / "clip.wav"
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-ss", "100", "-t", "60"]
    cmd += ["-i", str(SLICE), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)]
    run_tool(cmd, timeout=120)

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    asr = backends.get_asr("cuda")
    loaded = time.perf_counter()
    segments = asr.transcribe(wav)
    done = time.perf_counter()
    peak_mb = torch.cuda.max_memory_allocated() // 2**20
    asr.close()
    in_use_mb = torch.cuda.memory_reserved() // 2**20

    print(
        f"\nload {loaded - started:.1f} s, transcribe {done - loaded:.1f} s for 60 s of audio, "
        f"peak {peak_mb} MB, after close {in_use_mb} MB, {len(segments)} segments"
    )
    for s in segments[:3]:
        print(s)

    assert segments and all(s["text"] for s in segments)
    for a, b in itertools.pairwise(segments):
        assert a["start_ms"] <= a["end_ms"] <= b["start_ms"] <= b["end_ms"]
    assert segments[-1]["end_ms"] <= 60_000
    assert segments[-1]["end_ms"] >= 50_000  # speech runs to the end of the clip
    assert any(s["start_ms"] > 30_000 for s in segments)  # past the first 30 s window
    assert in_use_mb < 500
