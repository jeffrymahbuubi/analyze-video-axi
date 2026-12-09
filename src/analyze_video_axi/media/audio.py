"""Audio extraction: one 16 kHz mono 16-bit WAV per kept range."""

from collections.abc import Callable, Sequence
from pathlib import Path

from analyze_video_axi.contracts import Range, Wav
from analyze_video_axi.media.ffmpeg import ffmpeg_bin, run_tool

SAMPLE_RATE = 16000
AUDIO_DIR = "work/audio"


def wav_name(start_ms: int) -> str:
    """Job-relative file name of the WAV of the range starting at `start_ms`."""
    return f"{AUDIO_DIR}/a{start_ms:08d}.wav"


def extract_wavs(
    video: Path,
    job_dir: Path,
    kept: Sequence[Range],
    progress: Callable[[int, int], None] | None = None,
) -> list[Wav]:
    """Cut every kept range of `video` into `job_dir/work/audio/a{start_ms:08d}.wav`."""
    folder = job_dir / AUDIO_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("a*.wav"):  # left over from a run with other ranges
        old.unlink()
    wavs: list[Wav] = []
    for done, item in enumerate(kept, start=1):
        start_ms, end_ms = item["start_ms"], item["end_ms"]
        name = wav_name(start_ms)
        cmd = [
            ffmpeg_bin(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_ms / 1000:.3f}",
            "-t",
            f"{(end_ms - start_ms) / 1000:.3f}",
            "-i",
            str(video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(job_dir / name),
        ]
        run_tool(cmd, timeout=max(600, (end_ms - start_ms) // 1000))
        wavs.append({"file": name, "start_ms": start_ms, "end_ms": end_ms})
        if progress is not None:
            progress(done, len(kept))
    return wavs
