"""Sounds stage: classify kept-range audio in 10 s windows and merge the windows into events."""

from collections.abc import Collection, Sequence

from analyze_video_axi import backends
from analyze_video_axi.contracts import (
    CliError,
    SoundEvent,
    Sounds,
    StageContext,
    StageResult,
)

WINDOW_S = 10.0
THRESHOLD = 0.30  # ASSUMED starting value; tuned on the raw run
TOP_K = 5

# AudioSet labels that are speech or silence; the speech stage owns those.
IGNORE_LABELS = frozenset(
    {
        "Speech",
        "Male speech, man speaking",
        "Female speech, woman speaking",
        "Child speech, kid speaking",
        "Conversation",
        "Narration, monologue",
        "Babbling",
        "Speech synthesizer",
        "Whispering",
        "Human voice",
        "Silence",
    }
)


def merge_events(
    windows: Sequence[Sequence[tuple[str, float]]],
    start_ms: int,
    window_s: float,
    threshold: float,
    ignore: Collection[str],
    end_ms: int | None = None,
) -> list[SoundEvent]:
    """Events from consecutive windows that start at `start_ms`.

    Labels with a score >= `threshold` that are not in `ignore` count. Adjacent windows with the
    same label merge into one event whose score is the maximum. `end_ms` clamps the last event
    (the last window can be shorter than `window_s`).
    """
    step = round(window_s * 1000)
    events: list[SoundEvent] = []
    open_event: dict[str, tuple[int, SoundEvent]] = {}  # label -> (last window index, event)
    for i, labels in enumerate(windows):
        w_start = start_ms + i * step
        w_end = w_start + step if end_ms is None else min(w_start + step, end_ms)
        for label, score in labels:
            if score < threshold or label in ignore:
                continue
            current = open_event.get(label)
            if current is not None and current[0] == i - 1:
                merged = current[1]
                merged["end_ms"] = w_end
                merged["score"] = max(merged["score"], score)
                open_event[label] = (i, merged)
            else:
                new: SoundEvent = {
                    "start_ms": w_start,
                    "end_ms": w_end,
                    "label": label,
                    "score": score,
                }
                events.append(new)
                open_event[label] = (i, new)
    events.sort(key=lambda e: (e["start_ms"], e["label"]))
    return events


def run(ctx: StageContext) -> StageResult:
    job = ctx.job
    media = job.manifest().get("media")
    if media is not None and not media["has_audio"]:
        return StageResult(skipped=True, note="video has no audio stream")
    wavs = job.load_audio()["wavs"]
    if not wavs:
        return StageResult(skipped=True, note="no audio ranges")
    for wav in wavs:
        if not (job.dir / wav["file"]).is_file():
            raise CliError(
                f"audio work file {wav['file']} is missing",
                help=[f"Run `analyze-video-axi index <video> --from-stage audio` (job {job.id})"],
            )

    backend = backends.get_sound(ctx.options["device"])  # TorchSound resolves "auto"
    events: list[SoundEvent] = []
    try:
        for done, wav in enumerate(wavs):
            windows = backend.classify(job.dir / wav["file"], window_s=WINDOW_S, top_k=TOP_K)
            events.extend(
                merge_events(
                    windows, wav["start_ms"], WINDOW_S, THRESHOLD, IGNORE_LABELS, wav["end_ms"]
                )
            )
            ctx.progress(done + 1, len(wavs))
    finally:
        backend.close()
    events.sort(key=lambda e: (e["start_ms"], e["label"]))
    result: Sounds = {"window_s": WINDOW_S, "threshold": THRESHOLD, "events": events}
    job.save("sounds", result)
    return StageResult(items=len(events))
