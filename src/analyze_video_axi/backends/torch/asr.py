# pyright: basic
"""Speech recognition with distil-large-v3.5 through the transformers ASR pipeline.

Timestamps come from Whisper's own segment tokens (`return_timestamps=True`). The 16 kHz mono WAV is
read with `wave` + numpy, so neither ffmpeg nor torchaudio is needed here.
"""

import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from analyze_video_axi.backends.torch import runtime
from analyze_video_axi.contracts import CliError, Segment
from analyze_video_axi.models import MODELS

SAMPLE_RATE = 16000
# Long-form setting (settled on the benchmark slice, see `tests/test_transcribe.py`): the pipeline's
# 25 s chunking with stride, as the distil-whisper model cards recommend. Whisper's own sequential
# long-form path (no chunking) was faster but put a segment about 5 s late and lost ~2 % of words.
CHUNK_LENGTH_S: float | None = 25.0
OOM_PAUSE_S = 20.0


def read_wav(path: Path) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Read a 16 kHz mono 16-bit PCM WAV as float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != SAMPLE_RATE or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise CliError(
                f"{path.name} is not 16 kHz mono 16-bit PCM",
                help=["Run `analyze-video-axi index <video> --from-stage audio` to recreate it"],
            )
        raw = wav.readframes(wav.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _is_oom(exc: BaseException) -> bool:
    import torch

    return isinstance(exc, torch.cuda.OutOfMemoryError)


class TorchAsr:
    def __init__(self, model_dir: Path, device: str) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        device = runtime.pick_device(device)  # "auto" -> "cuda" | "cpu"
        self._device = device
        dtype = torch.float16 if device == "cuda" else torch.float32
        revision = MODELS["asr"].sha  # no-op for a local folder; keeps the pin visible here
        flags: dict[str, Any] = {
            "use_safetensors": True,
            "trust_remote_code": False,
            "local_files_only": True,
            "revision": revision,
        }
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_dir, dtype=dtype, use_kernels=False, **flags
        )
        processor = AutoProcessor.from_pretrained(
            model_dir, **{k: v for k, v in flags.items() if k != "use_safetensors"}
        )
        model.to(device)
        self._pipe: Any = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            dtype=dtype,
            device=device,
        )

    def transcribe(self, wav: Path) -> list[Segment]:
        """Segments in ms relative to the start of `wav`; empty text dropped; clamped."""
        audio = read_wav(wav)
        if audio.size == 0:
            return []
        duration_ms = int(audio.size * 1000 / SAMPLE_RATE)
        try:
            out = self._run(audio)
        except Exception as exc:
            if self._device != "cuda" or not _is_oom(exc):
                raise
            runtime.release()
            time.sleep(OOM_PAUSE_S)  # another GPU job may free memory meanwhile; retry once
            out = self._run(audio)
        segments: list[Segment] = []
        for chunk in out.get("chunks", []):
            text = str(chunk["text"]).strip()
            start_s, end_s = chunk["timestamp"]
            if not text or start_s is None:
                continue
            start_ms = min(max(round(start_s * 1000), 0), duration_ms)
            end_ms = duration_ms if end_s is None else round(end_s * 1000)
            end_ms = min(max(end_ms, start_ms), duration_ms)
            if segments:  # chunk merging can overlap by a few ms: keep segments non-overlapping
                start_ms = max(start_ms, segments[-1]["end_ms"])
                end_ms = max(end_ms, start_ms)
            segments.append({"start_ms": start_ms, "end_ms": end_ms, "text": text})
        return segments

    def _run(self, audio: np.ndarray[Any, np.dtype[np.float32]]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"return_timestamps": True}
        if CHUNK_LENGTH_S is not None:
            kwargs["chunk_length_s"] = CHUNK_LENGTH_S
            kwargs["ignore_warning"] = True  # the "experimental for seq2seq" notice is known
        return self._pipe(audio, **kwargs)

    def close(self) -> None:
        self._pipe = None
        runtime.release()
