# How indexing works

`analyze-video-axi index <video>` turns one video file into an index that the lookup commands read.
It does the slow work once, on your own machine, with local models only. Nothing is uploaded and
nothing is downloaded while it runs. See [Models and hardware](../models.md) for what it needs and how
long it takes.

```text
analyze-video-axi index talk.mp4
```

The full flag list is on the [`index` reference page](../reference/index-command.md).

## The stages

`index` runs eight stages, one after another. Each stage frees its model before the next one loads
one, so only one model sits in GPU memory at a time.

| # | Stage | What it does |
|---|---|---|
| 1 | `probe` | Reads the file: duration, streams, frame size. Fails early if the path is missing or the file has no video stream. |
| 2 | `deadair` | Finds long silent or frozen stretches (see below). |
| 3 | `audio` | Extracts the audio track into the job's `work/` folder. |
| 4 | `transcribe` | Turns speech into timed transcript segments. |
| 5 | `sounds` | Detects non-speech sound events such as applause or music. |
| 6 | `frames` | Picks keyframes: one at each scene change, plus at least one every so often. |
| 7 | `describe` | A vision model gives each unique keyframe a kind, a title, a description, the on-screen text and, where something changes between keyframes, one sentence about the motion. |
| 8 | `scenes` | Groups keyframes into scenes and writes a kind, a title and a summary for each. |

When the run ends it prints a summary: job id, file, duration, status, the skipped dead air and the
counts of scenes, frames, transcript segments and sound events.

Frame descriptions come from the picture alone, not from the transcript. That keeps the two sources
independent: the speaker may talk about something that is not on screen, and the screen may show what
is never said.

## Dead air is skipped, times stay source times

Long breaks and title cards would only cost time and produce noise. The `deadair` stage looks for:

- silence below -40 dB that lasts at least 15 seconds,
- a frozen picture (checked once per second) that lasts at least 20 seconds.

Silent stretches closer than 30 seconds are merged, and a merged stretch of at least 60 seconds counts
as dead air. A short pause is not dead air. A frozen picture counts as dead air only in a video
without audio; a static slide with someone talking over it is kept and only noted as a candidate.

Dead air is left out of transcription, sound detection, keyframes and descriptions. **Every timestamp
in the index is still a position in the original file.** A sentence spoken at 1:05:00 after a skipped
break starts at 1:05:00. `show <job>` lists the skipped ranges. To process the whole file anyway, pass
`--no-skip-dead-air`; the ranges are still recorded.

## Resume, force and single stages

Indexing a long video takes a long time, and a run can be interrupted. A rerun of the same command
continues where it stopped: stages that are `done` are skipped, and in the `describe` stage frames that
already have a description are not described again (after a kill, at most a few frames are redone).

| You want | Run |
|---|---|
| Continue an interrupted run | the same `index` command again |
| Redo everything | `index <video> --force` |
| Redo one stage and the later ones | `index <video> --from-stage <name>` with a stage name from the table above |
| Only regroup the scenes | `index <video> --from-stage scenes` |

If a stage fails, the job status becomes `failed`, the reason is recorded in one line, and everything
the earlier stages wrote stays usable by the lookup commands. Run `show <job>` to see which stage
failed, then run `index` again to resume. Only one `index` run can work on a job at a time; a second
one stops at once and tells you the job is being indexed (a run that has not reported for ten minutes
is treated as dead and taken over).

If you removed the intermediate files with `rm <job> --work`, a stage that needs them stops and names
the `--from-stage` value that recreates them. See [Configuration](configuration.md) for `rm`.

## Keyframes and the frame budget

The `frames` stage extracts a keyframe at each scene change and at least once every so often inside the
kept ranges, spread over the whole video, up to `--max-frames` (default 900). Two flags tune it:

- `--max-frames N` is the budget of keyframes. A longer video gets a thinner spread, never a cut-off
  end.
- `--scene-threshold X` (0 to 1, default 0.1) is how large a visual change must be to count as a scene
  change.

A keyframe that shows the same screen as the unique keyframe before it is marked as a duplicate of
it and is not described again. A slide that stays up for two minutes costs one description. The
same window with new content, such as another file in the editor or new terminal output, counts as
a new keyframe; a moving webcam box or mouse pointer does not. Lookups show only the unique frames.

When a screen comes back later, for example the same slide after a look at the code, its keyframe
stays in the index at its own time but takes the description of the first time the screen was
shown; it is not described again. A keyframe that is followed by movement is always described
itself, so its motion sentence is its own.

## How scenes are grouped

A new scene starts after a stretch of dead air, when the kind of screen changes (`slide`, `code`,
`terminal`, `browser`, `diagram`, `webcam`, `other`) and when a scene would run longer than five
minutes. Very short screens do not make scenes of their own: a half-second flicker inside a slide stays
part of the slide, and a run of screens that each last under 20 seconds becomes one scene when it lasts
at least 10 seconds, or joins its neighbour when it is shorter. Each scene gets a kind, a title and a
summary of at most 600 characters, written from its frame descriptions and its transcript.

Scenes follow the grouping rule of the installed version. A job indexed earlier keeps its scenes until
you regroup it:

```text
analyze-video-axi index talk.mp4 --from-stage scenes
```

This keeps every frame description and the transcript and writes new scene titles and summaries. Scene
numbers can change, so run [`export`](../reference/export.md) again if you exported the job before.

## One description model per job

The `describe` and `scenes` stages use a vision model. The default is the 4B model. `--model 8b-4bit`
selects a larger one, loaded in 4-bit: it reads more on-screen text but is slower, and it needs a CUDA
GPU and the optional `8b` extra (see [Models and hardware](../models.md) for the numbers and the
install steps).

All descriptions and scene summaries of a job come from one model, and the job remembers it:

- `index <video>` without `--model` keeps the job's model, for a cached job and for a resumed one.
- `index <video> --model <other>` on an existing job throws away every frame description, runs
  `describe` and `scenes` again with the new model, and keeps speech, sounds and keyframes. The summary
  says which model replaced which.
- `index <video> --model <same>` on a job that already uses it is a no-op.

`show <job>` prints the model of a job. A job indexed before the option existed counts as `4b`.

## Caching by content

A job is identified by the first 16 hexadecimal characters of the sha256 of the video's bytes. The
same content at another path, or under another name, is the same job: the second `index` prints the
same summary marked `cached: true`, runs no stage and loads no model. Moving or renaming a file does
not cost you the index. The job id does not depend on the model.

Commands that take a job accept the full id or any unique prefix of at least four characters. If a
prefix matches two jobs the command fails and lists them.

## Choosing the device

`--device auto` (the default) uses the NVIDIA GPU when one is usable and the CPU otherwise. `--device
cuda` or `--device cpu` forces the choice; `cuda` without a usable GPU fails before any stage runs. The
CPU works but is slow, and the summary says so. Progress lines go to stderr, so stdout stays a single
result document.

Next: [Reading the index](lookups.md).
