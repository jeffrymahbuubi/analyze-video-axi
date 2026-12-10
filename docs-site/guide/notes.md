# From a video to notes

A long recording such as a workshop is too big to read in one go, and the tool does not summarise it
for you. What it does is export the whole index as a **source pack**: plain Markdown files that your
agent reads piece by piece and writes cited notes from. The notes are written by your own agent
session; `analyze-video-axi` calls no hosted model and writes no notes itself.

## Export the source pack

```text
analyze-video-axi export <job> --out notes-src
```

`--out` is required. The command prints the number of parts, the files it wrote and the estimated token
size of the pack. It works offline and without a GPU. The job must be fully indexed: if the scenes stage
is not `done`, the command fails with exit code 1 and writes nothing (run `show <job>` to see where the
job stands). See the [`export` reference](../reference/export.md) for the flags.

Exporting is repeatable:

- The same job exported twice gives byte-identical files, so the second run reports that the pack is
  already up to date.
- A folder that already holds a pack of this job is updated when something changed. A pack you edited
  by hand is not overwritten unless you pass `--force`; keep your notes outside the pack folder.
- A non-empty folder that holds something else is refused and left untouched, unless you pass
  `--force`.

If you regroup the scenes later with `index <video> --from-stage scenes`, scene numbers can change, so
export again.

## What the pack holds

```text
notes-src/
  index.md          every part with its time range, its scene titles and its file name
  parts/
    01.md           first part
    02.md           second part
    ...
```

- **`index.md`** is the entry point. Read it first to decide which topics the video covers and which
  part holds what.
- **Parts** cover at most 10 minutes of source time each and never span skipped dead air. They are
  sized to fit comfortably in an agent's context, so an agent can read them one at a time.
- Inside a part, each scene has its title and time range, its summary, its transcript, its unique frames
  and its sound events. A frame comes with its time, kind, title, the path of its image file (relative
  to the job folder, which each part names once) and its on-screen text. Its description and motion
  are printed only when the frame has no on-screen text.
- **Repeated on-screen text is printed once per part.** A frame whose lines were all shown earlier in
  the part says `no new lines` and names the frame to look at. A code or terminal frame that mostly
  repeats an earlier screen shows only its new lines and the same pointer. A slide that differs from an
  earlier one in a single line shows that line and the same pointer. Every other frame is printed
  whole, so a slide that builds up row by row is always complete. The text of a launcher popup
  (Raycast) that was open on the screen is left out, and the frame says how many lines. No other
  on-screen line is dropped from a part. To get every frame with its description, motion and whole on-screen text, export with `--full`;
  the pack is then much larger.
- **Code and commands are marked `verify before quoting`.** On-screen text is read from the picture by
  a local model and can be wrong, most of all in code and commands (an operator, a quote, an address).
  Each part and `index.md` say how to check a frame: `analyze-video-axi frame <job> --at <time>`, with
  `--crop x,y,w,h` to zoom in. The mark is on every code and terminal frame, and on any other frame,
  such as a slide, whose text looks like code or commands.
- **Every scene heading and every frame entry carries a time marker `[t=H:MM:SS]`**, and the transcript
  has one at least every 60 seconds. These markers are what the notes cite.

## The workflow in short

The bundled Agent Skill (see [Connect your agent](agents.md)) holds the full workflow. Its steps:

1. **Index the video.** Run `doctor`, then `index <video>`, then `show <job>` to check that the status
   is `indexed` and that few frames failed.
2. **Export the pack** as above, into a folder that is not part of other work.
3. **Write one note per topic, not one per part.** Read `index.md`, decide the topics, then read the
   parts one at a time. Each note starts with a title, a paragraph on what the topic is and the source
   time range. It records what the speaker explains, what the screen shows, and decisions and caveats.
   Code and commands are quoted from the screen; the speech may mis-hear identifiers, so use the
   screen for spelling and the speech for reasoning. Before quoting code, a command or an address, the
   agent checks it against the picture with `frame --at <time>`. Names and personal details of private
   people, such as attendees named on a question slide, are left out of the notes.
4. **Cite every claim** with the `[t=H:MM:SS]` marker of its source, copied from the pack. A claim that
   cannot be cited is left out or marked as the agent's own inference. Frames that carry information (a
   code listing, a diagram, a terminal result) are copied next to the notes and linked from the note.
5. **Search before guessing.** For anything unclear the agent uses `search`, `scene` and
   `frame --at <time> --crop x,y,w,h` (see [Reading the index](lookups.md)). It never states what the
   video does not show: dead air was skipped, and a frame without a description has only its image.
6. **End with an index note** that lists the notes and the parts each one covers.
7. **Review with you.** The agent shows the list of notes and asks you to check it against the video:
   wrong or missing topics, misread code, claims without a marker, names of private people. Nothing
   builds on the notes until you agree they are good enough.
8. **Distill an Agent Skill, only if you ask.** A skill is derived from the reviewed notes, never
   directly from the index, so that everything in it has passed your review. It holds a procedure in
   `SKILL.md` and details in files it links to, with the source time of each piece kept as a comment
   or footnote.
9. **Install only after you read it.** The agent puts the skill in a draft folder, shows its `SKILL.md`
   and file list and says which notes each part came from. It is copied into a skills folder only when
   you say so.

The result is a set of notes in which every statement can be traced back to a moment in the video.
