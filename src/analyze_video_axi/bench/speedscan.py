"""`python -m analyze_video_axi.bench.speedscan <job>... [--batch N]`: replay guard and batch order.

Read-only and offline: it re-tokenizes the stored raw answer of every unique frame of each job (only
the tokenizer of the job's model is loaded, no weights, nothing is written), applies
`vlm.looping` to every prefix, applies the near-repeat rule (`vlm.near_looping`, every
`vlm.NEAR_EVERY` tokens, on the decoded prefix) and lays the frames out in calls of `--batch`
frames (default `describe.BATCH_SIZE`). One JSON line per job on stdout:

- `job`, `model`, `batch`: job id, the job's description model, frames per call.
- `answers`: unique frames with a stored raw answer (status `ok` or `failed`); `complete`: those
  that `describe.answer_complete` accepts.
- `stopped`: `{"ms", "tokens", "stop"}` for each answer the guard stops before its stored end
  (`stop` is the generated length at which the first of the two rules fires; `rule` is `"exact"`
  or `"near"`, the rule that fires first, `"exact"` on a tie).
- `tokens_saved_near`: sum over the `"near"` entries of what the near rule saves on top of the
  exact rule (`min(tokens, exact stop) - stop`).
- `cut_complete`: ms of complete answers in `stopped` that lose more than 8 tokens.
- `tokens_saved`: sum of `tokens - stop` over `stopped`.
- `steps_time_order` / `steps_size_order`: sum over calls of the longest answer (tokens after the
  guard), with the frames in time order / in `describe.batch_order`.

Without a decoder (`scan_job(..., decode=None)`) only the exact rule is scanned; the command line
always passes one.

Re-tokenized text can differ from the generated ids by a few tokens: the scan is a gate and an
estimate, a real run is the measurement. Exit 1 when a complete answer would be cut, 2 on a
`CliError`, else 0.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from analyze_video_axi import models
from analyze_video_axi.backends.torch import vlm
from analyze_video_axi.contracts import CliError, Frame, Frames
from analyze_video_axi.stages import describe
from analyze_video_axi.store import open_job

if TYPE_CHECKING:
    from torch import Tensor

Encode = Callable[[str], list[int]]
Decode = Callable[[Sequence[int]], str]
CUT_SLACK = 8  # a complete answer that loses no more tokens than this is not "cut"
_CHUNK = 16  # prefixes checked by one `looping` call


def _tokenizer(model: str) -> Any:
    """The tokenizer of description model `model` (CPU only, a pinned local folder)."""
    import transformers

    auto: Any = transformers.AutoTokenizer  # untyped library: keep strict typing out of it
    folder = str(models.require_vlm(model))  # a pinned local folder, never a Hub download
    return auto.from_pretrained(folder, local_files_only=True, trust_remote_code=False)


def load_encoder(model: str) -> Encode:
    """The tokenizer of description model `model` as a function (CPU only, no special tokens)."""
    tokenizer = _tokenizer(model)

    def encode(text: str) -> list[int]:
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]

    return encode


def load_codec(model: str) -> tuple[Encode, Decode]:
    """`load_encoder` and the matching decoder (the backend's arguments), one tokenizer load."""
    tokenizer = _tokenizer(model)

    def encode(text: str) -> list[int]:
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]

    def decode(ids: Sequence[int]) -> str:
        return str(
            tokenizer.decode(
                list(ids), skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        )

    return encode, decode


def _candidates(ids: "Tensor") -> list[int]:
    """Prefix lengths at which some period has at least `vlm.LOOP_WINDOW` matching tokens.

    A necessary condition of `looping` (every `need(p)` is at least the window), computed for all
    periods without building the stacked prefixes: most answers have no candidate at all.
    """
    import torch

    length = int(ids.shape[0])
    found: set[int] = set()
    for period in range(1, min(vlm.LOOP_MAX_PERIOD, length - 1) + 1):
        same = ids[period:] == ids[:-period]
        index = torch.arange(same.shape[0])
        last_miss = torch.where(~same, index, torch.full_like(index, -1)).cummax(0).values
        reaching = ((index - last_miss) >= vlm.LOOP_WINDOW).nonzero().flatten()
        found.update(int(j) + period + 1 for j in reaching)
    return sorted(found)


def stop_length(token_ids: Sequence[int]) -> int:
    """Generated length at which `vlm.looping` first fires on the prefixes, else the length."""
    import torch

    length = len(token_ids)
    if length <= vlm.LOOP_WINDOW:
        return length
    ids = torch.tensor(token_ids, dtype=torch.long)
    candidates = _candidates(ids)
    padding = -1 - torch.arange(length, dtype=torch.long)  # distinct, never equal to a token id
    for first in range(0, len(candidates), _CHUNK):
        lengths = candidates[first : first + _CHUNK]
        rows = torch.stack([torch.cat([padding[: length - n], ids[:n]]) for n in lengths])
        fired = vlm.looping(rows).nonzero().flatten()
        if fired.numel():
            return lengths[int(fired[0])]
    return length


def near_stop_length(token_ids: Sequence[int], decode: Decode) -> int:
    """Smallest multiple `n` of `vlm.NEAR_EVERY` with `vlm.near_looping(decode(token_ids[:n]))`,
    else the length (the backend checks only at those lengths)."""
    length = len(token_ids)
    for n in range(vlm.NEAR_EVERY, length + 1, vlm.NEAR_EVERY):
        if vlm.near_looping(decode(token_ids[:n])):
            return n
    return length


def _steps(order: Sequence[Frame], lengths: dict[int, int], batch: int) -> int:
    """Decode steps of calls of `batch` frames: the longest answer of each call, summed."""
    return sum(
        max(lengths[f["ms"]] for f in order[first : first + batch])
        for first in range(0, len(order), batch)
    )


def scan_job(
    frames: Frames, job_dir: Path, encode: Encode, *, batch: int, decode: Decode | None = None
) -> dict[str, Any]:
    """The scan of one job's stored answers; `encode` turns an answer into token ids and `decode`
    (when given) turns a prefix back into text for the near-repeat rule."""
    answered = [
        f
        for f in frames["frames"]
        if f["duplicate_of"] is None and f["status"] in ("ok", "failed") and f["raw"]
    ]
    answered.sort(key=lambda f: f["ms"])
    lengths: dict[int, int] = {}
    stopped: list[dict[str, Any]] = []
    cut_complete: list[int] = []
    saved_near = 0
    complete = 0
    for frame in answered:
        ids = encode(frame["raw"])
        exact = stop_length(ids)
        near = near_stop_length(ids, decode) if decode is not None else len(ids)
        stop = min(exact, near)
        lengths[frame["ms"]] = stop
        is_complete = describe.answer_complete(frame["raw"])
        complete += is_complete
        if stop < len(ids):
            rule = "near" if near < exact else "exact"
            stopped.append({"ms": frame["ms"], "tokens": len(ids), "stop": stop, "rule": rule})
            if rule == "near":
                saved_near += exact - stop
            if is_complete and len(ids) - stop > CUT_SLACK:
                cut_complete.append(frame["ms"])
    return {
        "batch": batch,
        "answers": len(answered),
        "complete": complete,
        "stopped": stopped,
        "cut_complete": cut_complete,
        "tokens_saved": sum(s["tokens"] - s["stop"] for s in stopped),
        "tokens_saved_near": saved_near,
        "steps_time_order": _steps(answered, lengths, batch) if answered else 0,
        "steps_size_order": (
            _steps(describe.batch_order(job_dir, answered), lengths, batch) if answered else 0
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analyze_video_axi.bench.speedscan",
        description="Replay the loop guard and the batch order on stored answers (read-only).",
    )
    parser.add_argument("jobs", nargs="+", metavar="job", help="job id or unique prefix")
    parser.add_argument(
        "--batch",
        type=int,
        default=describe.BATCH_SIZE,
        help=f"frames per call (default {describe.BATCH_SIZE})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    exit_code = 0
    codecs: dict[str, tuple[Encode, Decode]] = {}
    try:
        if args.batch < 1:
            raise CliError("--batch must be 1 or more", code=2)
        for ref in args.jobs:
            job = open_job(ref)
            name = models.vlm_name(job.manifest()["options"])
            if name not in codecs:
                codecs[name] = load_codec(name)
            encode, decode = codecs[name]
            result = scan_job(job.load_frames(), job.dir, encode, batch=args.batch, decode=decode)
            print(json.dumps({"job": job.id, "model": name, **result}))
            if result["cut_complete"]:
                exit_code = 1
    except CliError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        for line in exc.help:
            print(f"help: {line}", file=sys.stderr)
        return 2
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
