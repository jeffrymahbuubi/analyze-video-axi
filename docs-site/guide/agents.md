# Connect your agent

`analyze-video-axi` is built to be driven by an AI coding agent such as Claude Code or Codex. The agent
runs the commands in your shell and does the thinking; the tool only indexes and answers lookups, with
local models, and never calls a hosted model. Nothing here is required: an agent that can run shell
commands can use the tool as it is. `setup` just makes it easier for the agent to find it.

There are two optional pieces. Both are opt-in, write only where you point them, and are safe to
repeat.

## The session hook

```text
analyze-video-axi setup --agent claude
analyze-video-axi setup --agent codex
analyze-video-axi setup --agent claude,codex
```

This adds a `SessionStart` hook for the agent you name. At the start of every session the hook runs
the home view of the tool, limited to videos whose file lies under the current folder, and prints the
list: job id, file, duration and status, with the next commands to try. The agent sees at once which
videos are already indexed and does not index them twice. If nothing under the folder is indexed, the
hook prints nothing.

| Flag | Effect |
|---|---|
| `--agent claude` | Writes the hook into `.claude/settings.json`. |
| `--agent codex` | Writes the hook into `.codex/hooks.json`. Codex also needs `[features]` with `hooks = true` in its `~/.codex/config.toml`; `setup` prints a reminder and does not edit that file. |
| `--scope project` | The default: the current folder. |
| `--scope user` | Your home folder, so the hook applies to all projects. |

What `setup` changes is small and predictable:

- The first run adds one hook entry; every other setting in the file stays as it was.
- Running the same command again changes nothing and says the hook is already installed.
- If you reinstall the tool at another path, run `setup` again: the existing entry is updated in place,
  not duplicated.

## The Agent Skill

```text
analyze-video-axi setup --skill
```

This copies the bundled Agent Skill into `.claude/skills/analyze-video-axi/` of the current folder (or
of your home folder with `--scope user`). Pass `--skill-dir <folder>` to put it in another skills
folder. The skill is a guide for the agent, with no live data in it: when to use the tool, the
commands in the order to use them, how to read the output, and the [workshop-to-knowledge
workflow](notes.md). An identical copy that is already there is left alone, and a changed one is
updated.

You can combine the two in one call: `analyze-video-axi setup --agent claude --skill`.

## How an agent should work

The skill tells the agent the same things this site does. In short:

1. **Check what is indexed.** `analyze-video-axi` with no arguments lists the videos. A video is
   identified by its content, so the same file is never indexed twice.
2. **Check the machine** once with [`doctor`](../reference/doctor.md): ffmpeg, the compute device and
   the three model folders.
3. **Index once.** [`index <video>`](../reference/index-command.md) can take a long time for a long
   video, so the agent should tell you before it starts. If a run stops, running the same command
   again resumes it.
4. **Browse from the top down.** [`scenes`](../reference/scenes.md) first, then
   [`scene`](../reference/scene.md), [`search`](../reference/search.md),
   [`transcript`](../reference/transcript.md), [`frames`](../reference/frames.md) and
   [`frame`](../reference/frame.md) as the question needs. See [Reading the index](lookups.md).
5. **Stop as soon as the question can be answered.** Lookups are capped by a token budget on purpose;
   there is no need to read the whole video. Follow the `help:` lines the tool prints.
6. **Cite moments.** Times are positions in the original file, so `1:05:00` is a place you can open in
   a player.
7. **Do not trust a title over the screen.** For a file name, a number or a command, prefer the
   on-screen text, and open the frame image when it matters.

To turn a whole recording into written notes, point the agent at [From a video to
notes](notes.md).

Because a lookup never loads a model and its output stays within a token budget (4000 tokens unless
`--max-tokens` says otherwise), an agent can call it freely.
