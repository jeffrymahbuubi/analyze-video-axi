# Models and hardware

## Which model does what

| Job | Model | Used by |
|---|---|---|
| Speech to text | `distil-whisper/distil-large-v3.5` | the `transcribe` stage |
| Non-speech sounds (527 labels) | `MIT/ast-finetuned-audioset-10-10-0.4593` | the `sounds` stage |
| Vision: reads and describes frames, titles and summarises scenes | `Qwen/Qwen3-VL-4B-Instruct` (default) | the `describe` and `scenes` stages |

All models run locally. The tool never downloads them; see [Install](install.md) for the pinned
revisions.

## Default 4B or the optional 8B

`index` describes frames with the 4B model by default. `index --model 8b-4bit` uses Qwen3-VL-8B in
4-bit instead: it reads more on-screen text but is about 35% slower on the slice below, and it needs
a CUDA GPU and `uv sync --extra 8b`.

A job keeps its description model. `index` without `--model` reuses it, and a different `--model`
describes every frame and scene again (speech, sounds and keyframes are kept).

## Speed and quality

Measured on a 5-minute workshop slice, on an RTX PRO 2000 Blackwell with 16 GB:

| Model | Index time / video length | Text recall | Kinds | Motion F1 | Failed frames |
|---|---|---|---|---|---|
| 4B (default) | 0.72 | 1.00 | 1.00 | 1.00 | 0 |
| 8B in 4-bit (`--model 8b-4bit`) | 0.99 | 0.93 | 1.00 | 1.00 | 0 |

Frame descriptions are batched 8 per call under a GPU memory cap; scored on a hand-checked set of
21 items. On a blind frame set of 40 the two models are within judge noise (27-30 vs 29 of 40
faithful); the 8B finds more on-screen strings (75 vs 68 of 94).

An index time of 0.72 means indexing took about three quarters of the length of the video.

## Hardware

- **Tested:** an NVIDIA RTX PRO 2000 Blackwell with 16 GB, with PyTorch from the CUDA 13.0 index.
- **GPU memory:** 16 GB is the tested size. `ANALYZE_VIDEO_AXI_VRAM_CAP_MB` limits the memory the
  vision model may use, in MiB (default: the card's total minus 1024; `0` means no limit). A batch
  that does not fit is halved and the run goes on. `ANALYZE_VIDEO_AXI_DESCRIBE_BATCH` sets how many
  frames are described per model call (1-16, default 8).
- **CPU:** works, but is slow. `index --device cpu` forces it; the default `auto` uses the GPU when
  it is usable. The 8B in 4-bit does not run on the CPU.
