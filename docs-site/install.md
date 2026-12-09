# Install

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- ffmpeg and ffprobe on your `PATH`. If they live elsewhere, set `ANALYZE_VIDEO_AXI_FFMPEG_DIR` to
  their folder.
- An NVIDIA GPU with 16 GB of memory is the tested setup (PyTorch comes from the CUDA 13.0 index).
  The CPU works but is slow; see [Models and hardware](models.md).
- Three local models, fetched once at pinned revisions. The tool never downloads anything itself.

## Install the tool

From a checkout of the repository:

```text
uv sync
```

## Fetch the models

The tool loads a model only from its own folder, and only from safetensors files. The commands below
download each model at a pinned revision and leave out pickle-based weight files
(`*.bin`, `*.pt`, `*.pth`, `*.ckpt`, `*.pkl`). They use the `hf` command of the
[huggingface_hub](https://huggingface.co/docs/huggingface_hub/guides/cli) package.

| Role | Repository | Revision | Folder name |
|---|---|---|---|
| Vision (describes frames) | `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | `Qwen3-VL-4B-Instruct` |
| Speech | `distil-whisper/distil-large-v3.5` | `728a7691f3ff1d3d971528d3203a6e9559165d41` | `distil-large-v3.5` |
| Sounds | `MIT/ast-finetuned-audioset-10-10-0.4593` | `f826b80d28226b62986cc218e5cec390b1096902` | `ast-audioset` |

For example, the vision model:

```text
hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --exclude "*.bin" "*.pt" "*.pth" "*.ckpt" "*.pkl" --local-dir <models>/Qwen3-VL-4B-Instruct
```

Do the same for the other two rows, with their repository, revision and folder name.

`<models>` is `~/.analyze-video-axi/models` unless `ANALYZE_VIDEO_AXI_MODELS` names another folder.

## Optional: the 8B vision model

`index --model 8b-4bit` describes frames with Qwen3-VL-8B in 4-bit. It reads more on-screen text, is
about 35% slower on the measured slice and needs a CUDA GPU. It needs an extra Python package and one
more model.

```text
uv sync --extra 8b
```

| Role | Repository | Revision | Folder name |
|---|---|---|---|
| Vision, larger (optional) | `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | `Qwen3-VL-8B-Instruct` |

```text
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --exclude "*.bin" "*.pt" "*.pth" "*.ckpt" "*.pkl" --local-dir <models>/Qwen3-VL-8B-Instruct
```

## Check the setup

```text
uv run analyze-video-axi doctor
```

[`doctor`](reference/doctor.md) checks ffmpeg and ffprobe, the compute device, the 4-bit package and
the model folders. For every missing model it prints the repository, the revision and the folder to
use. A missing optional model or package does not change its exit code.

Next: the [Quick start](quickstart.md).
