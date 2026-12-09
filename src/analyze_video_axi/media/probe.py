"""Read the basic facts of a video file with ffprobe."""

import json
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from analyze_video_axi.contracts import CliError, Media
from analyze_video_axi.media.ffmpeg import ffprobe_bin, run_tool


def _fps(stream: dict[str, Any]) -> float:
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = str(stream.get(key) or "0/0")
        try:
            value = float(Fraction(raw))
        except (ValueError, ZeroDivisionError):
            continue
        if value > 0:
            return round(value, 3)
    return 0.0


def _is_picture(stream: dict[str, Any]) -> bool:
    """Cover art is reported as a video stream with the `attached_pic` disposition."""
    disposition = cast(dict[str, Any], stream.get("disposition") or {})
    return bool(disposition.get("attached_pic"))


def parse_probe(data: dict[str, Any], name: str) -> Media:
    """Turn ffprobe's JSON into `Media`; no video stream is a `CliError`."""
    streams = cast(list[dict[str, Any]], data.get("streams") or [])
    video = next(
        (s for s in streams if s.get("codec_type") == "video" and not _is_picture(s)), None
    )
    if video is None:
        raise CliError(f"{name} has no video stream")
    fmt = cast(dict[str, Any], data.get("format") or {})
    duration = fmt.get("duration") or video.get("duration")
    try:
        duration_ms = round(float(cast(str, duration)) * 1000)
    except (TypeError, ValueError):
        duration_ms = 0
    if duration_ms <= 0:
        raise CliError(f"{name} has no readable duration")
    return {
        "duration_ms": duration_ms,
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": _fps(video),
        "video_codec": str(video.get("codec_name") or "unknown"),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def probe_media(video: Path) -> Media:
    """Probe `video`; a missing file, a non-media file or a file without video raises `CliError`."""
    if not video.is_file():
        raise CliError(f"{video} does not exist or is not a file")
    cmd = [
        ffprobe_bin(),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video),
    ]
    try:
        out = run_tool(cmd, timeout=120).stdout
    except CliError as exc:
        raise CliError(f"{video.name} is not a readable video: {exc.message}") from exc
    try:
        data = cast(dict[str, Any], json.loads(out))
    except json.JSONDecodeError as exc:
        raise CliError(f"ffprobe returned unreadable output for {video.name}") from exc
    return parse_probe(data, video.name)
