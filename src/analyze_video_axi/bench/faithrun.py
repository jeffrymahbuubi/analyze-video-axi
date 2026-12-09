"""Helpers of `bench.faith describe`: crop and zoom, the empty frame, and the model choice.

The model names are the values of `index --model` (`models.VLM_CHOICES`): `4b` is the pinned model
of the stages, `8b-4bit` is Qwen3-VL-8B loaded in NF4. Folders, pins and checks come from `models`
and `backends`, the same as for `index`.
"""

from pathlib import Path
from typing import Any

from PIL import Image

from analyze_video_axi import backends, models
from analyze_video_axi.backends.torch import runtime
from analyze_video_axi.bench import faithset
from analyze_video_axi.contracts import CliError, Frame

MODEL_4B = models.VLM_DEFAULT
MODEL_8B_4BIT = models.VLM_8B_4BIT
MODEL_CHOICES = tuple(models.VLM_CHOICES)


def model_record(model: str) -> dict[str, Any]:
    """The `model` entry of `answers.json`: repo, sha and the quantization (None for 4b)."""
    return dict(models.vlm_pin(model))


def check_model(model: str, device: str = "auto") -> None:
    """Fail early, before any image work, when the chosen model cannot be used here.

    Only a quantized model has checks of its own (CUDA, package, folder); the default model is
    checked by `backends.get_vlm` when it loads, as before.
    """
    if models.vlm_choice(model).quant is not None:
        models.require_vlm(model, runtime.pick_device(device))


def open_vlm(model: str, device: str) -> backends.VlmBackend:
    """The model backend for `describe`: the one `index --model <model>` would load."""
    return backends.get_vlm(device, model=model)


def parse_crop(text: str | None) -> tuple[int, int, int, int] | None:
    if text is None:
        return None
    try:
        x, y, w, h = (int(part) for part in text.split(","))
    except ValueError:
        raise CliError(f"--crop must be X,Y,W,H in whole pixels, got {text!r}", code=2) from None
    if x < 0 or y < 0 or w < 1 or h < 1:
        raise CliError("--crop needs X and Y of 0 or more and W and H of 1 or more", code=2)
    return x, y, w, h


def prepare_images(
    set_dir: Path,
    run: str,
    item: dict[str, Any],
    crop: tuple[int, int, int, int] | None,
    zoom: float,
) -> list[Path]:
    """The images of one item for the model: the set files, or cropped and enlarged copies."""
    sources = [set_dir / rel for rel in item["images"]]
    if crop is None and zoom == 1.0:
        return sources
    out = faithset.run_dir(set_dir, run) / "images" / str(item["id"])
    out.mkdir(parents=True, exist_ok=True)
    with Image.open(sources[0]) as keyframe:
        base_w, base_h = keyframe.size
    if crop is not None and (crop[0] + crop[2] > base_w or crop[1] + crop[3] > base_h):
        raise CliError(
            f"--crop {','.join(map(str, crop))} lies outside the {base_w}x{base_h} keyframe "
            f"of {item['id']}",
            code=2,
        )
    images: list[Path] = []
    for index, source in enumerate(sources):
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        if crop is not None:  # the box is in keyframe pixels; strip frames are smaller
            sx, sy = image.width / base_w, image.height / base_h
            box = (
                round(crop[0] * sx),
                round(crop[1] * sy),
                max(round((crop[0] + crop[2]) * sx), round(crop[0] * sx) + 1),
                max(round((crop[1] + crop[3]) * sy), round(crop[1] * sy) + 1),
            )
            image = image.crop(box)
        if zoom != 1.0:
            size = (max(1, round(image.width * zoom)), max(1, round(image.height * zoom)))
            image = image.resize(size, Image.Resampling.LANCZOS)
        target = out / ("k.png" if index == 0 else f"s{index}.png")
        image.save(target, "PNG")
        images.append(target)
    return images


def fresh_frame(item: dict[str, Any]) -> Frame:
    return {
        "ms": item["ms"],
        "file": "",
        "duplicate_of": None,
        "end_ms": item["ms"] + 1,
        "activity": 0.0,
        "status": "pending",
        "kind": "",
        "title": "",
        "description": "",
        "text": "",
        "motion": "",
        "raw": "",
        "seconds": 0.0,
    }
