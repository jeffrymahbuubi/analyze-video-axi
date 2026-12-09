# Configuration

`analyze-video-axi` has no configuration file. Where it keeps things and how it uses the GPU are set
with environment variables, and everything else is a flag of the command (see the [command
reference](../reference/index.md)).

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `ANALYZE_VIDEO_AXI_HOME` | `.analyze-video` in the folder you run the tool in | The store: jobs live in `<home>/jobs/<job id>/`. Set it to share one store between folders or to keep it elsewhere. |
| `ANALYZE_VIDEO_AXI_MODELS` | `~/.analyze-video-axi/models` | The folder that holds the model folders. The tool reads models only from here and never downloads. |
| `ANALYZE_VIDEO_AXI_FFMPEG_DIR` | unset | A folder holding `ffmpeg` and `ffprobe`. It is searched first; then `PATH`. |
| `ANALYZE_VIDEO_AXI_VRAM_CAP_MB` | the card's total memory minus 1024 MiB (never below half the total) | Limits the GPU memory the vision model may use, in MiB. A whole number from 1024 (values above the card's total are lowered to it), or `0` for no limit. Any other value is a usage error (exit code 2). |
| `ANALYZE_VIDEO_AXI_DESCRIBE_BATCH` | `8` | Frames described per model call, a whole number from 1 to 16. On the CPU it is always 1. Any other value is a usage error (exit code 2). |
| `ANALYZE_VIDEO_AXI_DEBUG` | unset | When set to any non-empty value, an unexpected internal error also prints its Python traceback on stderr. Stdout stays a clean TOON document. |

Set a variable for one command, or in your shell profile for all of them:

```text
ANALYZE_VIDEO_AXI_HOME=~/video-index analyze-video-axi scenes <job>
```

### GPU memory and batch size

The cap exists so that a call that needs more memory than the card has fails with an out-of-memory
error instead of silently spilling into slower shared system memory. The tool handles that error by
splitting the batch: it halves it, says so on stderr and goes on. If you see this often, lower
`ANALYZE_VIDEO_AXI_DESCRIBE_BATCH`, or raise the cap if the GPU is shared with nothing else. See [Models and hardware](../models.md) for what
the tool needs from the machine.

## Where jobs are stored

Each video becomes one job folder, `<home>/jobs/<job id>/`. It holds `manifest.json` (the source file,
options, the pinned models and the status of each stage), one JSON file per stage (`deadair.json`,
`transcript.json`, `sounds.json`, `frames.json`, `scenes.json`), a `frames/` folder with the keyframes
named by their source time in milliseconds, and `work/` with intermediate audio and strip images. Files
are written atomically, so a killed run leaves the previous version of a file or nothing, never half a
file. The `source:` line of every lookup names the JSON file the answer came from, so you can read or
search the full data directly.

Because the default store is `.analyze-video` in the current folder, run the tool from the same folder
each time, or set `ANALYZE_VIDEO_AXI_HOME`, to see the same jobs. The `.analyze-video` folder is a good
candidate for your `.gitignore`.

## Managing jobs

| Command | What it does |
|---|---|
| [`jobs`](../reference/jobs.md) | Lists indexed videos, newest first: id, file, duration, status. `--fields` adds `created` and `source` (the original path). `--limit` and `--offset` page through the list. |
| [`show <job>`](../reference/show.md) | One job in detail: file, duration, overall status, the description model, each stage with its status, item count and seconds, the skipped dead-air ranges, the disk size of the job and the totals of scenes, described and failed frames, transcript segments and sound events. During an `index` run it shows progress. |
| [`rm <job>`](../reference/rm.md) | Deletes the job folder, including the index. |
| [`rm <job> --work`](../reference/rm.md) | Deletes only the intermediate `work/` folder and keeps the index. All lookups keep working and the output states the bytes freed. |

Some details worth knowing:

- Removing something that is already gone is not an error: the output says nothing was there and the
  exit code is 0. Give the full job id when the job may already be removed, since a prefix cannot be
  resolved without the job.
- A job that is being indexed cannot be removed.
- `rm --work` frees disk space after indexing. If you later rerun a stage that needs those files,
  the tool stops and names the `--from-stage` value that recreates them (see [How indexing
  works](indexing.md)).
- Lookups do not need the video file, except `frame`, which cuts a new frame from the original:
  if the file has moved, `frame` fails and says that the stored keyframes are still available through
  `frames`.
