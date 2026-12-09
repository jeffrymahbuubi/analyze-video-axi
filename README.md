# analyze-video-axi

Index a video once on your own GPU, then let an AI agent look up its speech, frames, scenes and
sounds cheaply. Output is TOON with a token budget, following the AXI principles.

It covers what a transcript alone misses: what is on screen (slides, code, terminal output, read
by a local vision model), what changes between keyframes (motion), and non-speech sounds. Your own
agent session (Claude Code, Codex) does the synthesis; the tool runs local models only.

Documentation: <https://jeffrymahbuubi.github.io/analyze-video-axi/> (source in docs-site/).

## Requirements

- Python 3.12, [uv](https://docs.astral.sh/uv/), ffmpeg and ffprobe on `PATH` (or
  `ANALYZE_VIDEO_AXI_FFMPEG_DIR` pointing at their folder)
- An NVIDIA GPU with 16 GB (tested: RTX PRO 2000 Blackwell; PyTorch from the CUDA 13.0 index).
  The CPU works but is slow.
- Three local models, fetched once with `hf-safe-get` at pinned commits (the tool never downloads):

```
hf-safe-get Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --local-dir <models>/Qwen3-VL-4B-Instruct
hf-safe-get distil-whisper/distil-large-v3.5 --revision 728a7691f3ff1d3d971528d3203a6e9559165d41 --local-dir <models>/distil-large-v3.5
hf-safe-get MIT/ast-finetuned-audioset-10-10-0.4593 --revision f826b80d28226b62986cc218e5cec390b1096902 --local-dir <models>/ast-audioset
```

Optional, for `index --model 8b-4bit` (Qwen3-VL-8B in 4-bit: reads more on-screen text, about 15%
slower on the slice, CUDA only): `uv sync --extra 8b` and

```
hf-safe-get Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir <models>/Qwen3-VL-8B-Instruct
```

`<models>` is `~/.analyze-video-axi/models` unless `ANALYZE_VIDEO_AXI_MODELS` says otherwise.
`analyze-video-axi doctor` checks ffmpeg, the GPU and the three folders, and prints these commands
for any model that is missing.

## How it works

![index pipeline](docs/diagrams/1-index-pipeline.png)

![reading the index](docs/diagrams/2-read-the-index.png)

Sources: `docs/diagrams/*.exd` (redraw with `npx -y diagram-axi draw <file>.exd --png --force`);
the `.excalidraw` files open at excalidraw.com.

## Use

```
uv sync
uv run analyze-video-axi doctor
uv run analyze-video-axi index talk.mp4          # once per file; cached by content hash
uv run --extra 8b analyze-video-axi index talk.mp4 --model 8b-4bit   # optional larger model
uv run analyze-video-axi scenes <id>             # table of contents
uv run analyze-video-axi scene <id> 3            # one scene: frames, transcript, sounds
uv run analyze-video-axi search <id> "rate limit"
uv run analyze-video-axi frame <id> --at 0:41:03 --crop 0,0,640,360
uv run analyze-video-axi export <id> --out notes-src/   # Markdown source pack for note writing
```

A job keeps its description model: `index` without `--model` reuses it, and a different
`--model` describes every frame and scene again (speech, sounds and keyframes are kept).

Scenes follow the grouping rule of the installed version. A job indexed earlier keeps its scenes;
`index <video> --from-stage scenes` regroups it (frames and speech are kept, scene numbers change,
so run `export` again).

Jobs are stored in `./.analyze-video` of the folder you run the tool in
(`ANALYZE_VIDEO_AXI_HOME` overrides it). Long silent stretches (breaks, title cards) are skipped;
every timestamp is time in the original file. Run `analyze-video-axi <command> --help` for flags.

`ANALYZE_VIDEO_AXI_VRAM_CAP_MB` limits the GPU memory of the vision model in MiB (default: the
card's total minus 1024; `0` = no limit). A batch that does not fit is halved and the run goes on.
`ANALYZE_VIDEO_AXI_DESCRIBE_BATCH` sets how many frames are described per model call (1-16,
default 8).

## Connect your agent

Pick one:

- `analyze-video-axi setup --agent claude` (or `codex`): a SessionStart hook shows the indexed
  videos of the current folder at the start of each session.
- `analyze-video-axi setup --skill`: copies the bundled Agent Skill (workflow: index, browse
  scenes, export, write notes, then optionally turn reviewed notes into an Agent Skill).

## Speed and quality (5-minute workshop slice, RTX PRO 2000 Blackwell 16 GB)

| Model | Index time / video length | Text recall | Kinds | Motion F1 | Failed frames |
|---|---|---|---|---|---|
| 4B (default) | 1.16 | 1.00 | 1.00 | 1.00 | 0 |
| 8B in 4-bit (`--model 8b-4bit`) | 1.34 | 0.93 | 1.00 | 1.00 | 0 |

Frame descriptions are batched 8 per call under a GPU memory cap; scored on a hand-checked set of
21 items. On a blind frame set of 40 the two models are within judge noise (27-30 vs 29 of 40
faithful); the 8B finds more on-screen strings (75 vs 68 of 94).

## Development

Checks: `uv run ruff check`, `uv run ruff format --check`, `uv run pyright`, `uv run pytest`
(GPU tests: `uv run pytest -m gpu`; with the 8B: `uv run --extra 8b pytest -m gpu`).

Docs site: `uv run --group docs zensical build` (output in `site/`); after a change to a command's
flags or help run `uv run python -m analyze_video_axi.docgen`.

## License

MIT, see `LICENSE`. The models are downloaded separately and keep their own licences (Apache-2.0,
MIT, BSD-3-Clause).
