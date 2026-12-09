"""Pipeline stages in run order, resolved lazily by pipeline.py."""

STAGES: dict[str, str] = {
    name: f"analyze_video_axi.stages.{name}"
    for name in (
        "probe",
        "deadair",
        "audio",
        "transcribe",
        "sounds",
        "frames",
        "describe",
        "scenes",
    )
}
