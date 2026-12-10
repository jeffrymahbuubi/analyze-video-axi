---
name: analyze-video-axi
description: Understand a local video file (a workshop, talk, screen recording or tutorial) through its transcript, on-screen text and keyframes. Use when asked what a video says or shows, to find where something is said or shown, to cite a moment, or to turn a long recording into knowledge notes or an Agent Skill. Indexes the video once, then answers from small, token-capped lookups.
---

# analyze-video-axi

`analyze-video-axi` indexes a local video file once and then answers questions from the index.
Indexing runs local models on the user's machine (speech, sounds, a vision-language model) and can
take a long time for a long video. Lookups are cheap and never load a model.

Every command prints one TOON document on stdout (a compact table format), keeps its output within a
token budget (`--max-tokens N`, 500 to 20000, default 4000) and ends with `help:` lines that name the
next command. Errors come back as `error:` plus `help:` and an exit code (1 error, 2 usage error).
Run any command with `--help` for its flags. Times are positions in the original file and are written
`H:MM:SS`; time flags accept `1:02:03`, `62:03`, `3723` and `3723s`.

## Workflow

1. `analyze-video-axi` (no arguments) shows what is already indexed. A video is identified by its
   content, so the same file is never indexed twice.
2. `analyze-video-axi doctor` checks ffmpeg, the compute device and the three model folders. It prints
   the exact `hf-safe-get` command for a missing model.
3. `analyze-video-axi index <video>` runs the whole pipeline: it skips dead air (long silences), then
   transcribes speech, detects sounds, picks keyframes, describes each unique keyframe, and groups them
   into scenes. A rerun resumes where it stopped; `--force` redoes everything; `--from-stage <name>`
   redoes one stage and the later ones. Tell the user it can take a while before starting it.
   `--model 8b-4bit` describes with a larger model (slower; needs a CUDA GPU and the `8b` extra); a
   job keeps its model until `--model` names another, which describes every frame again.
   `index <video> --from-stage scenes` regroups an already indexed job with the current scene rule.
4. Explore from the table of contents downward, and stop as soon as you can answer:
   - `scenes <job>` lists scenes (number, start, duration, kind, title). Filter with `--from`, `--to`,
     `--kind`; add `--fields summary,end,frames`.
   - `scene <job> <n>` shows one scene: summary, frames with image paths, transcript, sounds.
   - `search <job> "<words>"` finds every word case-insensitively in speech, on-screen text, frame
     descriptions, sound labels and scene titles. Restrict with `--in speech,text,visual,sound,scene`.
   - `transcript <job> --scene N` or `--from/--to` returns transcript segments.
   - `frames <job> --scene N` or `--from/--to` lists unique keyframes with image paths;
     `--fields text,motion,title,status` adds columns.
   - `sounds <job>` lists non-speech sound events (applause, music).
   - `frame <job> --at <time> [--crop x,y,w,h]` extracts one full-resolution frame from the original
     file, optionally cropped, for zooming into code or small text. A whole-second time, such as a `[t=...]` marker, gives the
     keyframe the index describes in that second; a time with decimals (`564.0`) is used as given.
5. `jobs` lists indexed videos, `show <job>` gives one job's stages, dead air and disk use, and
   `rm <job>` removes a job (`--work` removes only the intermediate files).

A job reference is the job id or any unique prefix of at least 4 characters.

## Reading the output

- `count: 50 of 62 total` means rows were cut; the `help:` line gives the `--offset` that continues.
- Long text is cut with `... (truncated, N chars total)`; add `--full` to lift the cut. Every lookup
  names the JSON file it read in `source:`, so you can read or grep the untruncated data directly.
- Image paths are absolute JPEG files. Open them with your image viewer; image data is never printed.
- Frame descriptions come from the picture alone; the transcript holds what was said. Use both: the
  speaker may talk about something that is not on screen, and the screen may show what is never said.
- A frame with status `failed` has no description. Its image is still available.
- On-screen text that ends with `[text cut off]` is incomplete: the model did not finish reading
  that screen. Open the frame image when you need the rest.
- Titles and descriptions are written by a small local model. For a file name, a number or a
  command, trust the on-screen text over the title, and open the frame image when it matters.
- On-screen text of code and commands can be wrong too (an operator, a quote, an address). Before you
  quote it, check it on the screen with `analyze-video-axi frame <job> --at <time>` (add
  `--crop x,y,w,h` to zoom in).
- Dead air is skipped and never indexed. `show <job>` lists the skipped ranges.

## Turning a video into knowledge notes or a skill

The tool does not write notes or skills; you do. `analyze-video-axi export <job> --out <dir>` writes a
Markdown source pack of the whole index (`index.md` and parts of at most 10 minutes, each scene with
its summary, transcript, frames and sounds, every item marked `[t=H:MM:SS]`). The pack prints repeated
on-screen text once per part, with a pointer to the earlier frame; `export --full` prints everything
(a much larger pack). Follow
[the workshop-to-knowledge workflow](references/workshop-to-knowledge.md) to write cited notes from the
pack and, only when asked, to distill reviewed notes into an Agent Skill.

## Session integration

`analyze-video-axi setup --agent claude` (or `codex`) adds a SessionStart hook that lists the videos
indexed under the current directory when a session starts; `--scope user` installs it for all
projects. `setup --skill` installs this skill. Both are opt-in and safe to repeat.
