# pyright: basic
"""AST (AudioSet) sound classifier. Loads the pinned local safetensors model; never downloads.

Feature extraction uses the numpy path of `ASTFeatureExtractor`, so torchaudio is not needed
(settled by the gpu test in `tests/test_sounds.py`).
"""

import wave
from pathlib import Path
from typing import Any

import numpy as np

from analyze_video_axi.backends.torch import runtime
from analyze_video_axi.contracts import CliError
from analyze_video_axi.models import MODELS

SAMPLE_RATE = 16000
MIN_WINDOW_S = 1.0  # a last window shorter than this is dropped
BATCH = 8


def read_wav(path: Path) -> np.ndarray:
    """Mono float32 samples in [-1, 1] from a 16-bit PCM WAV at 16 kHz."""
    with wave.open(str(path), "rb") as wav:
        rate, width, channels = wav.getframerate(), wav.getsampwidth(), wav.getnchannels()
        raw = wav.readframes(wav.getnframes())
    if rate != SAMPLE_RATE or width != 2:
        raise CliError(f"{path.name}: expected 16 kHz 16-bit PCM, got {rate} Hz, {width * 8}-bit")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples[: len(samples) // channels * channels].reshape(-1, channels).mean(axis=1)
    return samples


def split_windows(samples: np.ndarray, window_s: float) -> list[np.ndarray]:
    """Consecutive windows of `window_s` seconds; a last one shorter than 1 s is dropped."""
    size = round(window_s * SAMPLE_RATE)
    min_size = int(MIN_WINDOW_S * SAMPLE_RATE)
    windows: list[np.ndarray] = []
    for start in range(0, len(samples), size):
        chunk = samples[start : start + size]
        if len(chunk) >= min_size:
            windows.append(chunk)
    return windows


class TorchSound:
    def __init__(self, model_dir: Path, device: str) -> None:
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        self._torch: Any = torch
        self.device = runtime.pick_device(device)
        sha = MODELS["sound"].sha
        self._extractor: Any = ASTFeatureExtractor.from_pretrained(
            model_dir, local_files_only=True, revision=sha
        )
        self._model: Any = ASTForAudioClassification.from_pretrained(
            model_dir,
            use_safetensors=True,
            use_kernels=False,
            trust_remote_code=False,
            local_files_only=True,
            revision=sha,
        )
        self._model.to(self.device).eval()

    def classify(self, wav: Path, *, window_s: float, top_k: int) -> list[list[tuple[str, float]]]:
        if self._model is None:
            raise CliError("sound model is closed")
        windows = split_windows(read_wav(wav), window_s)
        id2label: dict[int, str] = self._model.config.id2label
        result: list[list[tuple[str, float]]] = []
        for i in range(0, len(windows), BATCH):
            batch = windows[i : i + BATCH]
            inputs = self._extractor(batch, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            inputs = inputs.to(self.device)
            with self._torch.inference_mode():
                probs = self._model(**inputs).logits.sigmoid()
            scores, ids = probs.topk(min(top_k, probs.shape[-1]), dim=-1)
            for row_scores, row_ids in zip(scores.tolist(), ids.tolist(), strict=True):
                result.append(
                    [(id2label[int(j)], float(s)) for s, j in zip(row_scores, row_ids, strict=True)]
                )
        return result

    def close(self) -> None:
        self._model = None
        self._extractor = None
        runtime.release()
