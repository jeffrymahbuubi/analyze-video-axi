# Quick start

One worked path, from a video file to a Markdown source pack. Replace `talk.mp4` with your own file
and `<job>` with the job id that `index` prints (any unique prefix of at least 4 characters works).

```text
uv run analyze-video-axi doctor
uv run analyze-video-axi index talk.mp4
uv run analyze-video-axi scenes <job>
uv run analyze-video-axi scene <job> 3
uv run analyze-video-axi search <job> "rate limit"
uv run analyze-video-axi frame <job> --at 0:41:03 --crop 0,0,640,360
uv run analyze-video-axi export <job> --out notes-src/
```

1. [`doctor`](reference/doctor.md) checks ffmpeg, the GPU and the three model folders. Run it once
   after [installing](install.md).
2. [`index`](reference/index-command.md) runs the whole pipeline and prints the job id. It can take a
   while for a long video. Running it again on the same file is instant, because a video is
   identified by its content.
3. [`scenes`](reference/scenes.md) lists the scenes as a table of contents: number, start, duration,
   kind and title.
4. [`scene`](reference/scene.md) shows one scene: its summary, frames with image paths, the transcript
   and the sound events.
5. [`search`](reference/search.md) finds every word, in any case, in speech, on-screen text, frame
   descriptions, sound labels and scene titles.
6. [`frame`](reference/frame.md) extracts one full-resolution frame from the original file at a time
   you choose, optionally cropped, for reading small code or text.
7. [`export`](reference/export.md) writes a Markdown source pack of the whole index into a folder,
   ready for writing notes.

Jobs are stored in `./.analyze-video` in the folder you run the tool in. Long silent stretches are
skipped, and every timestamp is a time in the original file. Every command prints one TOON document,
keeps it within a token budget (`--max-tokens`) and ends with `help:` lines that name the next
command. Run any command with `--help` for its flags.

Next: [connect your agent](guide/agents.md) so it can do these steps itself, or browse the
[command reference](reference/index.md).
