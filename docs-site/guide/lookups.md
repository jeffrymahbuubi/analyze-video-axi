# Reading the index

Once a video is indexed, every question is answered by a small lookup command. None of them loads a
model or needs a GPU, so they are fast and cheap enough for an AI agent to call many times. The
trick is to go from the top down and stop as soon as you can answer.

## Top-down workflow

In the commands below `<job>` is the job id printed by `index`, or any unique prefix of at least four
characters. Run `analyze-video-axi` with no arguments, or `analyze-video-axi jobs`, to list what is
indexed.

| Step | Command | What you get |
|---|---|---|
| 1 | [`scenes <job>`](../reference/scenes.md) | The table of contents: number, start, duration, kind and title of each scene. Filter with `--from`, `--to` and `--kind`; add columns with `--fields summary,end,frames`. |
| 2 | [`scene <job> <n>`](../reference/scene.md) | One scene in full: summary, its frames with image paths, its transcript and its sound events. |
| 3 | [`search <job> "<words>"`](../reference/search.md) | Every place where all the words occur, case-insensitively, in speech, on-screen text, frame descriptions, sound labels and scene titles. Restrict with `--in speech,text,visual,sound,scene`. |
| 4 | [`transcript <job>`](../reference/transcript.md) | Transcript segments of a scene (`--scene N`) or of a time window (`--from`, `--to`). |
| 5 | [`frames <job>`](../reference/frames.md) | Unique keyframes with their image paths, by scene or time window. `--fields text,motion,title,status` adds columns. |
| 6 | [`sounds <job>`](../reference/sounds.md) | Non-speech sound events such as applause or music; filter with `--label`, `--from`, `--to`. |
| 7 | [`frame <job> --at <time>`](../reference/frame.md) | One full-resolution frame cut from the original video, optionally cropped with `--crop x,y,w,h`. Use it to zoom into code or small text. |

A typical session: `scenes` to see the outline, `scene 12` for the part that looks relevant, `search`
when you know a word but not where it is, `frame --at ... --crop ...` when a description is not enough.
Search finds on-screen text that was never spoken, so a function name shown in an editor is found even
if the speaker never said it.

## What the output looks like

Every command prints one document in TOON, a compact text format for structured data, and nothing else
on stdout. Lists are tables: the header names the row count and the columns, and each row is one line.
This is a shortened `scenes` result:

```text
job: 3f9c2a41b7d85e06
source: <job folder>/scenes.json
count: 3 of 62 total
scenes[3]{n,start,dur,kind,title}:
  1,0:15:21,4:12,slide,Course introduction
  2,0:19:33,6:40,code,Setting up the project
  3,0:26:13,3:05,terminal,Running the first test
help[2]:
  Run `analyze-video-axi scenes 3f9c2a41b7d85e06 --offset 3` for the next 3 scenes
  Run `analyze-video-axi scene 3f9c2a41b7d85e06 <n>` for one scene's frames and transcript
```

The names `job`, `source`, `count` and `help` appear in the same places in every lookup:

- `count: 50 of 62 total` says how many rows are shown and how many exist. Lists show at most five
  columns by default; `--fields` adds more.
- `source:` names the file the answer was read from, so you can open or search the untruncated data
  yourself. For `frames` it names the frames folder.
- `help:` lines are complete commands that follow from what you just saw, with `<placeholders>` for
  values the tool cannot know. They are the quickest way to find the next step.
- A query that finds nothing says so, with context (for example that 0 matches were found for the query
  in that job), and exits with 0.

## The token budget

Every command keeps its output within a budget, estimated as characters divided by four. The default
is 4000 tokens; `--max-tokens N` changes it, from 500 to 20000. When a list would be longer, the
output keeps the leading rows that fit, `count` shows how many that was, and a `help:` line gives the
same command with the `--offset` that continues the list. `--limit` and `--offset` page through a list
by hand: `scenes <job> --limit 10 --offset 10` shows scenes 11 to 20.

## Truncated text and `--full`

Long text is cut so one verbose frame cannot eat the budget: 300 characters in list rows, 1500 in a
detail view. A cut field ends with `... (truncated, 5210 chars total)` and a `help:` line shows the same
command with `--full`. `--full` lifts the cut on the fields; the token budget still applies. When
nothing was cut, no `--full` hint appears.

## Times

Times are positions in the original file, and outputs write them as `H:MM:SS`. Time flags (`--from`,
`--to`, `--at`) accept the same moment in four ways:

| Written | Means |
|---|---|
| `1:02:03` | 1 hour, 2 minutes, 3 seconds |
| `62:03` | the same moment, as minutes and seconds |
| `3723` | the same moment, in seconds |
| `3723s` | the same, with an `s` suffix |

`frame --at` reads a whole second in its own way: it returns the keyframe the index stored in that
second, which is the frame a `[t=H:MM:SS]` marker refers to, and prints its exact position. Write
the time with decimals (`3723.0`) to get exactly that position.

A window with `--from` and `--to` selects whatever overlaps it. A window that lies inside skipped dead
air returns nothing and says that the range was skipped. Durations, such as the `dur` column of
`scenes`, are written as `M:SS`, or `H:MM:SS` from one hour up.

## Reading frames and descriptions

- Image paths are absolute paths of JPEG files. Open them with an image viewer; the tool never prints
  image data.
- Descriptions and titles come from a small local vision model. For a file name, a number or a command,
  trust the on-screen text over the title, and open the image when it matters.
- On-screen text that ends with `[text cut off]` is incomplete: the model did not finish reading that
  screen. Open the frame, or zoom in with `frame --at ... --crop ...`.
- A frame with status `failed` has no description, but its image is still available.
- Use the transcript and the screen together. Descriptions come from the picture alone, so something
  said aloud but never shown will not appear in them.

## Errors and exit codes

Errors are printed on stdout as TOON with an `error` message and at least one `help` line, never as a
stack trace.

| Exit code | Meaning | Example |
|---|---|---|
| 0 | Success, including a query with no results and a repeated command that had nothing to do | `search <job> kubernetes` with no match |
| 1 | The command ran and failed | an unknown or ambiguous job, a scene number out of range, a stage that is not finished |
| 2 | Usage error: nothing ran | a misspelled flag, an out-of-range `--max-tokens`, a bad time |

An unknown command, flag or extra argument is rejected before any work starts, names the offending
item and lists the valid flags of that command. No command ever asks a question, so an agent is never
stuck waiting for input. `--help` works on every command, and `--version` prints the bare version.

Continue with [Connect your agent](agents.md) to wire these commands into a coding agent, or with
[Configuration](configuration.md) for `jobs`, `show` and `rm`.
