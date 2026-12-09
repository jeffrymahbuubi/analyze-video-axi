"""Command name -> module, resolved lazily by cli.py."""

COMMANDS: dict[str, str] = {
    name: f"analyze_video_axi.commands.{name}"
    for name in (
        "home",
        "index",
        "jobs",
        "show",
        "rm",
        "scenes",
        "scene",
        "frames",
        "transcript",
        "sounds",
        "search",
        "frame",
        "export",
        "setup",
        "doctor",
    )
}
