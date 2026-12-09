"""Tests for `bench/speedscan.py`: the scan on a job built in `tmp_path`, with one id per character.

No tokenizer and no model: `encode` and `decode` are injected (or `load_codec` replaced for
`main`). The loop tests compare with `vlm.looping` run on every prefix, so they hold for any
rule constants.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch

from analyze_video_axi.backends.torch import vlm
from analyze_video_axi.bench import speedscan
from analyze_video_axi.contracts import Frame, Frames, Job
from helpers import make_job

UNIT = "abcde"  # 5 tokens (characters); 100 copies fire the guard under the old and the new rule
LOOPED = "xyz" + UNIT * 100


def encode(text: str) -> list[int]:
    return [ord(c) for c in text]


def decode(ids: Sequence[int]) -> str:
    return "".join(chr(i) for i in ids)


COUNTER = "".join(f" --status={i}" for i in range(1, 101))  # a growing loop: near rule only


def first_fire(ids: list[int]) -> int:
    """The first prefix length at which `vlm.looping` is true, else the full length."""
    for n in range(1, len(ids) + 1):
        if bool(vlm.looping(torch.tensor([ids[:n]]))[0]):
            return n
    return len(ids)


def complete_answer(text: str) -> str:
    fields = {"kind": "terminal", "title": "T", "description": "D.", "motion": "", "text": text}
    return json.dumps(fields)


def frame(ms: int, raw: str, status: str = "ok", dup: int | None = None) -> Frame:
    return {
        "ms": ms,
        "file": f"frames/t{ms:08d}.jpg",
        "duplicate_of": dup,
        "end_ms": ms + 1000,
        "activity": 0.0,
        "status": status,
        "kind": "",
        "title": "",
        "description": "",
        "text": "",
        "motion": "",
        "raw": raw,
        "seconds": 1.0,
    }


def build(home: Path, rows: list[Frame], sizes: dict[int, int] | None = None) -> Job:
    """The synthetic job with its frames replaced by `rows`; file bytes from `sizes` (10)."""
    job = make_job(home)
    doc: Frames = {"strip_step_ms": 2000, "cap_hit": False, "frames": rows}
    job.save("frames", doc)
    for row in rows:
        (job.dir / row["file"]).write_bytes(b"j" * (sizes or {}).get(row["ms"], 10))
    return job


def snapshot(folder: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def test_stop_length_matches_looping_on_every_prefix() -> None:
    ids = encode(LOOPED)
    stop = speedscan.stop_length(ids)
    assert stop == first_fire(ids) and stop < len(ids)


def test_stop_length_is_the_full_length_without_a_loop() -> None:
    ids = list(range(400))  # no token repeats at all
    assert speedscan.stop_length(ids) == 400
    assert speedscan.stop_length([]) == 0 and speedscan.stop_length([1, 2, 3]) == 3


def test_scan_reports_every_key(home: Path) -> None:
    ok = complete_answer("fine")
    rows = [
        frame(1000, ok),
        frame(2000, LOOPED, "failed"),
        frame(3000, ""),  # never described
        frame(4000, ok, "pending", dup=1000),  # a duplicate is not described
        frame(5000, "", "pending"),
    ]
    job = build(home, rows)

    result = speedscan.scan_job(job.load_frames(), job.dir, encode, batch=2)

    stop = first_fire(encode(LOOPED))
    assert result == {
        "batch": 2,
        "answers": 2,
        "complete": 1,
        "stopped": [{"ms": 2000, "tokens": len(LOOPED), "stop": stop, "rule": "exact"}],
        "cut_complete": [],
        "tokens_saved": len(LOOPED) - stop,
        "tokens_saved_near": 0,
        "steps_time_order": stop,  # one call of two frames: the longer answer after the guard
        "steps_size_order": stop,
    }


def test_complete_answer_with_a_loop_run_is_listed_as_cut(home: Path) -> None:
    raw = complete_answer("x" + UNIT * 100)
    job = build(home, [frame(1000, raw)])

    result = speedscan.scan_job(job.load_frames(), job.dir, encode, batch=8)

    assert result["cut_complete"] == [1000]
    assert result["stopped"][0]["ms"] == 1000 and result["stopped"][0]["stop"] < len(raw) - 8


def test_steps_follow_the_call_layout(home: Path) -> None:
    lengths = {1000: 10, 2000: 50, 3000: 20, 4000: 40}  # answers of that many characters
    sizes = {1000: 1, 3000: 2, 4000: 3, 2000: 4}  # size order: 1000, 3000, 4000, 2000
    rows = [frame(ms, "r" * n) for ms, n in lengths.items()]
    job = build(home, rows, sizes)

    result = speedscan.scan_job(job.load_frames(), job.dir, encode, batch=2)

    assert result["steps_time_order"] == 50 + 40  # (10, 50), (20, 40)
    assert result["steps_size_order"] == 20 + 50  # (10, 20), (40, 50)
    assert result["stopped"] == [] and result["tokens_saved"] == 0
    one = speedscan.scan_job(job.load_frames(), job.dir, encode, batch=1)
    assert one["steps_time_order"] == one["steps_size_order"] == 120
    whole = speedscan.scan_job(job.load_frames(), job.dir, encode, batch=8)
    assert whole["steps_time_order"] == whole["steps_size_order"] == 50


def test_scan_of_a_job_without_answers(home: Path) -> None:
    job = build(home, [frame(1000, "", "pending")])
    result = speedscan.scan_job(job.load_frames(), job.dir, encode, batch=8)
    assert result["answers"] == 0 and result["steps_time_order"] == result["steps_size_order"] == 0


def run_main(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *argv: str
) -> tuple[int, list[dict[str, object]], str]:

    def fake_codec(name: str) -> tuple[speedscan.Encode, speedscan.Decode]:
        return encode, decode

    monkeypatch.setattr(speedscan, "load_codec", fake_codec)
    code = speedscan.main(list(argv))
    captured = capsys.readouterr()
    lines = [json.loads(line) for line in captured.out.splitlines() if line.strip()]
    return code, lines, captured.err


def test_main_prints_one_json_line_per_job_and_honours_batch(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = build(home, [frame(1000, "r" * 10), frame(2000, LOOPED, "failed")])

    code, lines, _ = run_main(monkeypatch, capsys, job.id[:8], job.id, "--batch", "1")

    assert code == 0 and len(lines) == 2
    assert lines[0]["job"] == job.id and lines[0]["model"] == "4b" and lines[0]["batch"] == 1
    assert lines[0]["answers"] == 2 and len(lines[0]["stopped"]) == 1  # type: ignore[arg-type]


def test_main_default_batch_is_the_stage_batch(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from analyze_video_axi.stages import describe

    job = build(home, [frame(1000, "r" * 10)])
    _, lines, _ = run_main(monkeypatch, capsys, job.id)
    assert lines[0]["batch"] == describe.BATCH_SIZE


def test_main_exits_1_when_a_complete_answer_would_be_cut(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = build(home, [frame(1000, complete_answer("x" + UNIT * 100))])

    code, lines, _ = run_main(monkeypatch, capsys, job.id)

    assert code == 1 and lines[0]["cut_complete"] == [1000]


def test_main_unknown_job_exits_2(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, lines, err = run_main(monkeypatch, capsys, "ffff0000")
    assert code == 2 and lines == [] and err.startswith("error:")


def test_main_writes_nothing_to_the_job(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = build(home, [frame(1000, LOOPED, "failed"), frame(2000, "r" * 30)])
    before = snapshot(job.dir)

    run_main(monkeypatch, capsys, job.id)

    assert snapshot(job.dir) == before


def plain_near_stop(ids: list[int]) -> int:
    for n in range(vlm.NEAR_EVERY, len(ids) + 1, vlm.NEAR_EVERY):
        if vlm.near_looping(decode(ids[:n])):
            return n
    return len(ids)


def test_near_stop_length_equals_a_plain_loop_over_the_prefixes() -> None:
    ids = encode(COUNTER)
    stop = speedscan.near_stop_length(ids, decode)
    assert stop == plain_near_stop(ids) and stop < len(ids) and stop % vlm.NEAR_EVERY == 0
    assert not vlm.near_looping(decode(ids[: stop - vlm.NEAR_EVERY]))
    plain = encode("no loop here, just a sentence " * 3)
    assert speedscan.near_stop_length(plain, decode) == len(plain)
    assert speedscan.near_stop_length([], decode) == 0


def test_a_growing_loop_is_stopped_by_the_near_rule(home: Path) -> None:
    job = build(home, [frame(1000, "x" + COUNTER, "failed"), frame(2000, LOOPED, "failed")])

    result = speedscan.scan_job(job.load_frames(), job.dir, encode, batch=2, decode=decode)

    ids = encode("x" + COUNTER)
    stop = plain_near_stop(ids)
    exact = speedscan.stop_length(ids)
    assert exact == len(ids)  # no exact loop in the counter
    near, planted = result["stopped"]
    assert near == {"ms": 1000, "tokens": len(ids), "stop": stop, "rule": "near"}
    assert result["tokens_saved_near"] == len(ids) - stop
    assert planted["ms"] == 2000 and planted["rule"] == "exact"  # nothing added to the near sum
    assert result["steps_time_order"] == max(stop, planted["stop"])  # the smaller stop of each


def test_without_decode_no_entry_is_near(home: Path) -> None:
    job = build(home, [frame(1000, "x" + COUNTER, "failed"), frame(2000, LOOPED, "failed")])

    result = speedscan.scan_job(job.load_frames(), job.dir, encode, batch=2)

    assert [s["rule"] for s in result["stopped"]] == ["exact"]  # only the planted loop
    assert result["tokens_saved_near"] == 0


def test_a_complete_answer_with_the_counter_is_cut_and_main_exits_1(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = build(home, [frame(1000, complete_answer(COUNTER)), frame(2000, "r" * 30)])

    result = speedscan.scan_job(job.load_frames(), job.dir, encode, batch=8, decode=decode)
    assert result["cut_complete"] == [1000] and result["stopped"][0]["rule"] == "near"

    code, lines, _ = run_main(monkeypatch, capsys, job.id)
    assert code == 1 and lines[0]["cut_complete"] == [1000]
    assert lines[0]["tokens_saved_near"] == result["tokens_saved_near"] > 0
