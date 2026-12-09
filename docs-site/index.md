# analyze-video-axi

Index a video once on your own GPU, then let an AI agent look up its speech, frames, scenes and
sounds cheaply. Output is [TOON](https://github.com/toon-format/toon) (a compact table format) with a
token budget, following the AXI principles.

A transcript alone misses most of what a talk or a screen recording shows. analyze-video-axi also
covers:

- **What is on screen:** slides, code, terminal output and diagrams, read by a local vision model.
- **What changes between keyframes:** motion, such as a cursor moving or a line being typed.
- **Non-speech sounds:** applause, music and other sound events.

Your own agent session (Claude Code, Codex) does the synthesis. The tool runs local models only.

## How it works

`index` turns one video file into one job folder. It skips dead air, transcribes the speech, labels
sounds, picks keyframes, describes each unique keyframe and groups them into scenes. Every stage saves
its result as JSON, and the same file is never indexed twice.

![The index pipeline: probe, dead-air skipping, audio, transcription, sounds, keyframes, descriptions and scenes, all saved in one job folder](assets/index-pipeline.png)

After that, lookups are small and cheap and never load a model. Your agent reads the index top down,
from the table of contents to one scene to an exact frame, and writes the notes itself.

![Reading an index: the lookup commands read the job folder and return small TOON answers to your agent](assets/read-the-index.png)

## Start here

1. [Install](install.md): requirements, the three local models and the environment check.
2. [Quick start](quickstart.md): index one video and read it, command by command.
3. [Connect your agent](guide/agents.md): a session hook or a bundled Agent Skill for Claude Code or Codex.
4. [Command reference](reference/index.md): every command with its flags and examples.
