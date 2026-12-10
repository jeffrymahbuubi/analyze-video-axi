"""Write an export pack into a folder: the marker file, the hashes and the safety checks.

The marker file records the job id and a hash of every file, so a second export of the same job
rewrites only what changed and a folder that holds something else is refused.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, cast

from analyze_video_axi.contracts import CliError

MARKER = ".analyze-video-axi-export.json"
MARKER_SCHEMA = "analyze-video-axi/export/v1"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_marker(out: Path) -> dict[str, Any] | None:
    path = out / MARKER
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    marker = cast(dict[str, Any], data)
    if marker.get("schema") != MARKER_SCHEMA or not isinstance(marker.get("files"), dict):
        return None
    return marker


def _disk_hash(path: Path) -> str | None:
    try:
        return _sha(path.read_bytes())
    except OSError:
        return None


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def write_pack(out: Path, job_id: str, pack: dict[str, str], *, force: bool) -> list[str]:
    """Write the pack into `out`; return the files that changed. Refuses foreign folders."""
    if out.exists() and not out.is_dir():
        raise CliError(f"{out} exists and is not a folder", help=["Pick another `--out` folder"])
    data = {rel: text.encode("utf-8") for rel, text in pack.items()}
    hashes = {rel: _sha(blob) for rel, blob in data.items()}
    marker = _read_marker(out) if out.exists() else None
    old: dict[str, str] = {}
    if out.exists() and any(out.iterdir()):
        retry = f"Run `analyze-video-axi export {job_id} --out {out} --force` to write anyway"
        if marker is None:
            if not force:
                raise CliError(
                    f"{out} is not empty and holds no earlier export",
                    help=["Pick an empty folder with `--out`", retry],
                )
        else:
            old = cast(dict[str, str], marker["files"])
            if marker.get("job") != job_id and not force:
                raise CliError(
                    f"{out} holds the pack of job {marker.get('job')}, not {job_id}",
                    help=["Pick another `--out` folder", retry],
                )
            edited = [
                r for r, h in old.items() if (d := _disk_hash(out / r)) is not None and d != h
            ]
            if edited and not force:
                raise CliError(
                    f"{len(edited)} pack file(s) in {out} were changed by hand, e.g. {edited[0]}",
                    help=["Pick another `--out` folder", retry],
                )
    written: list[str] = []
    for rel, blob in data.items():
        if _disk_hash(out / rel) != hashes[rel]:
            _write(out / rel, blob)
            written.append(rel)
    for rel in old:
        if rel not in data:
            (out / rel).unlink(missing_ok=True)
            written.append(rel)
    marker_doc = {"schema": MARKER_SCHEMA, "job": job_id, "files": hashes}
    marker_blob = (json.dumps(marker_doc, indent=1, sort_keys=True) + "\n").encode("utf-8")
    if _disk_hash(out / MARKER) != _sha(marker_blob):
        _write(out / MARKER, marker_blob)
        if not written:
            written.append(MARKER)
    return written
