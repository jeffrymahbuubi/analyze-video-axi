# Workshop to knowledge

Turn one indexed video into knowledge notes, and, only when the user asks, into an Agent Skill. The
notes come first. A skill is derived from reviewed notes and never directly from the index.

You write the notes. `analyze-video-axi` supplies source material only; it never summarises a video on
its own and calls no hosted model.

## 1. Index the video

1. Run `analyze-video-axi doctor`. Fix what it reports before continuing.
2. Run `analyze-video-axi index <video>`. This can take a long time for a long video; tell the user.
   If the run stops, run the same command again: finished stages are not repeated.
3. Run `analyze-video-axi show <job>` and check that the status is `indexed` and that few frames
   failed. If the `scenes` stage is not `done`, the export in step 2 refuses to run.

## 2. Export the source pack

Run `analyze-video-axi export <job> --out <dir>`, with a folder that is not part of any other work
(for example `notes-src`). The pack holds:

- `index.md`: every part with its time range and the titles of its scenes. Read it first.
- `parts/01.md`, `parts/02.md`, ...: at most 10 minutes of source time each, never across skipped dead
  air. Each scene has its summary, its transcript with a time marker at least every minute, its
  unique frames and its sound events. A frame has its kind and title, an image path relative to the
  folder that the part names in its header, and its on-screen text. A frame's description and motion
  are printed only when the frame has no on-screen text.

The pack prints repeated on-screen text once per part. A frame whose lines were all printed earlier in
the part shows `no new lines (see [t=...])` and the time of the frame to look at. A code or terminal
frame that mostly repeats an earlier screen shows only its new lines and the same pointer. A slide
that differs from an earlier one in a single line shows that line and the same pointer. Every other
frame is printed whole, so a slide that builds up row by row is always complete. A launcher popup
caught on the screen is left out of the text; the frame then says
`Launcher popup: N lines of on-screen text left out`. If you need
every frame with its description, motion and whole on-screen text, export with `--full` (a much
larger pack).

On-screen text is read from the picture by a local model. Text of code and terminal frames,
and of any other frame whose text looks like code or commands (a slide that shows a config file, a
page with install commands), is marked `(verify before quoting)`; see step 3.

Exporting again overwrites the pack only if it changed; a pack you edited by hand is never overwritten
without `--force`. Keep your notes outside the pack folder.

## 3. Write knowledge notes

Read `index.md`, decide the topics, then read the part files one at a time (they are sized to fit a
context window; do not load them all at once). Write one note per topic, not one per part: a topic may
span several parts.

For each note:

- Start with a title, one paragraph on what the topic is and why it matters, and the source time range.
- Write what the speaker explains, what the screen shows (code, commands, diagrams, slide text), and
  decisions, caveats and warnings. Quote code and commands from the screen; the transcript may
  mis-hear identifiers, so prefer the screen for spelling and the speech for reasoning.
- Verify before quoting. Before you quote code, a command, an address or another exact string, run
  `analyze-video-axi frame <job> --at <time>` (add `--crop x,y,w,h` for small text), look at the
  picture and quote what it shows. The model that read the screen can get a character wrong in a way
  that changes the meaning: in the test run it read `|| exit 0` where the screen shows `&& exit 0`,
  and it merged two e-mail addresses into one. Text marked `(verify before quoting)` always gets this
  check. A time copied from the pack (`--at 0:09:24`) gives the frame the pack describes; when two
  frames share that second, the command names the other one. A slide often appears in several frames
  and their readings can differ (`events.seen(event.id)` in one, `events.seen[event.id]` in the next):
  compare them, and where they differ let the picture decide.
- Leave out the names and personal details of private people, for example attendees named on a
  question slide or in a chat window. The speaker and people named as public sources may stay.
- Cite every claim with the time marker of its source in the form `[t=H:MM:SS]`, copied from the pack.
  A claim without a marker is a claim a reader cannot check; leave it out or mark it as your inference.
- Copy the key frames into the notes folder (for example `notes/images/t00123000.jpg`) and link them
  from the note with the citation. Pick frames that carry information: a code listing, a diagram, a
  terminal result. Skip title cards and webcam shots.
- When something is unclear, search before guessing: `analyze-video-axi search <job> "<words>"`, then
  `analyze-video-axi scene <job> <n>`. For small text in a frame use
  `analyze-video-axi frame <job> --at <time> --crop x,y,w,h` to get a full-resolution crop.
- Never state what the video does not show. Dead air was skipped, and frames marked as not described
  have only their image: look at the image or say that it was not described.

End the set of notes with an index note that lists the notes and the parts each one covers.

## 4. Review the notes with the user

Show the user the list of notes and ask them to check it against the video: wrong or missing topics,
misread code, claims without a marker, names of private people. Fix what they find. Do not continue to step 5 until the user
agrees the notes are good enough to build on.

## 5. Distill an Agent Skill (only when asked)

Do this only when the user asks for a skill. Build it from the reviewed notes, never from the raw index,
so that everything in the skill has passed the review in step 4.

1. Decide what the skill is for: a task the user wants an agent to do after watching this workshop, not
   a retelling of the workshop. Write a `description` that says when to use it.
2. Create the skill folder with `SKILL.md` (frontmatter `name` and `description`) holding the
   procedure in a few pages, and put detail in `references/` files that `SKILL.md` links to. Reuse the
   exact code and commands from the notes, with the `[t=H:MM:SS]` source of each kept as a comment or
   footnote so a reader can trace it back to the video.
3. Leave out anything that is only opinion, history or small talk.

## 6. Human review before install

Never install the skill yourself. Put it in a draft folder, show the user its `SKILL.md` and file
list, and say which notes each part came from. Install it (copy it into `.claude/skills/` or another
skills folder) only after the user has read it and says to. Changes after that start again at step 4.
