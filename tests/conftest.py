from pathlib import Path

import pytest

from analyze_video_axi.contracts import CliError
from analyze_video_axi.media.ffmpeg import ffmpeg_bin, ffprobe_bin


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh store home: `ANALYZE_VIDEO_AXI_HOME` points to it for the test."""
    path = tmp_path / "home"
    path.mkdir()
    monkeypatch.setenv("ANALYZE_VIDEO_AXI_HOME", str(path))
    return path


@pytest.fixture
def models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty models root: `ANALYZE_VIDEO_AXI_MODELS` points to it for the test."""
    path = tmp_path / "models"
    path.mkdir()
    monkeypatch.setenv("ANALYZE_VIDEO_AXI_MODELS", str(path))
    return path


@pytest.fixture
def ffmpeg() -> str:
    """The ffmpeg path; skips the test when ffmpeg or ffprobe cannot be found."""
    try:
        ffprobe_bin()
        return ffmpeg_bin()
    except CliError as exc:
        pytest.skip(exc.message)
