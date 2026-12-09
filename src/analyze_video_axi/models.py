"""Pinned local model folders. The CLI never downloads; errors print the fetch command.

`MODELS` holds the three models every `index` run needs. `OPTIONAL_MODELS` holds models that only
an opt-in needs (the 8B description model of `index --model 8b-4bit`); `VLM_CHOICES` maps the value
of `--model` to its model role, quantization and describe prompt variant.
"""

import importlib.util
from dataclasses import dataclass
from pathlib import Path

from analyze_video_axi.contracts import CliError, IndexOptions, ModelPin
from analyze_video_axi.store import models_root


@dataclass(frozen=True)
class ModelSpec:
    role: str
    repo: str
    sha: str
    dirname: str


MODELS: dict[str, ModelSpec] = {
    "asr": ModelSpec(
        "asr",
        "distil-whisper/distil-large-v3.5",
        "728a7691f3ff1d3d971528d3203a6e9559165d41",
        "distil-large-v3.5",
    ),
    "sound": ModelSpec(
        "sound",
        "MIT/ast-finetuned-audioset-10-10-0.4593",
        "f826b80d28226b62986cc218e5cec390b1096902",
        "ast-audioset",
    ),
    "vlm": ModelSpec(
        "vlm",
        "Qwen/Qwen3-VL-4B-Instruct",
        "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "Qwen3-VL-4B-Instruct",
    ),
}


VLM_DEFAULT = "4b"
VLM_8B_4BIT = "8b-4bit"
QUANT_PACKAGE = "bitsandbytes"
_NO_MODEL_FLAG = "Run the command again without `--model` to use the default 4B model"


@dataclass(frozen=True)
class VlmChoice:
    name: str  # value of `index --model`
    role: str  # key in MODELS or OPTIONAL_MODELS
    quant: str | None  # None = BF16, "nf4" = bitsandbytes 4-bit
    prompt: str  # describe prompt variant (`stages.describe.PROMPTS`)


# Models that only an opt-in needs; `doctor` lists them, `index` never requires them by default.
OPTIONAL_MODELS: dict[str, ModelSpec] = {
    "vlm-8b": ModelSpec(
        "vlm-8b",
        "Qwen/Qwen3-VL-8B-Instruct",
        "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        "Qwen3-VL-8B-Instruct",
    ),
}
VLM_CHOICES: dict[str, VlmChoice] = {
    VLM_DEFAULT: VlmChoice(VLM_DEFAULT, "vlm", None, "p2c"),
    VLM_8B_4BIT: VlmChoice(VLM_8B_4BIT, "vlm-8b", "nf4", "p3"),
}
NEEDED_FOR: dict[str, str] = {"vlm-8b": f"index --model {VLM_8B_4BIT}"}


def _spec(role: str) -> ModelSpec:
    spec = MODELS.get(role) or OPTIONAL_MODELS.get(role)
    if spec is None:
        roles = ", ".join([*MODELS, *OPTIONAL_MODELS])
        raise CliError(f"unknown model role {role!r}", help=[f"Roles: {roles}"])
    return spec


def spec_of(role: str) -> ModelSpec:
    return _spec(role)


def vlm_choice(name: str) -> VlmChoice:
    try:
        return VLM_CHOICES[name]
    except KeyError:
        raise CliError(
            f"unknown model {name!r}: use one of {', '.join(VLM_CHOICES)}",
            help=["Run `analyze-video-axi index --help` for the valid flags"],
            code=2,
        ) from None


def vlm_name(options: IndexOptions) -> str:
    """The description model of a job; a manifest written before the field existed is `4b`."""
    return options.get("model", VLM_DEFAULT)


def vlm_pin(name: str) -> ModelPin:
    choice = vlm_choice(name)
    spec = _spec(choice.role)
    return {"repo": spec.repo, "sha": spec.sha, "quant": choice.quant}


def quant_installed() -> bool:
    """Is the 4-bit package importable? Looked up without importing it."""
    return importlib.util.find_spec(QUANT_PACKAGE) is not None


def model_dir(role: str) -> Path:
    return models_root() / _spec(role).dirname


def fetch_command(role: str) -> str:
    """The `hf-safe-get` command that fetches this model into its folder."""
    spec = _spec(role)
    target = str(model_dir(role))
    if any(c.isspace() for c in target):
        target = f'"{target}"'
    return f"hf-safe-get {spec.repo} --revision {spec.sha} --local-dir {target}"


def require_model(role: str) -> Path:
    """The model folder if it holds `config.json` and a `*.safetensors` file, else `CliError`."""
    folder = model_dir(role)
    if (folder / "config.json").is_file() and any(folder.glob("*.safetensors")):
        return folder
    command = fetch_command(role)
    raise CliError(
        f"{role} model is missing or incomplete at {folder}. Fetch it with: {command}",
        help=[command],
    )


def require_vlm(name: str, device: str | None = None) -> Path:
    """The folder of description model `name`, after the checks a quantized model needs.

    `device` is the resolved device (`cuda` / `cpu`) when the caller knows it. Order: device,
    package, folder, so nobody is told to fetch 17 GB for a machine that cannot run it.
    """
    choice = vlm_choice(name)
    if choice.quant is not None:
        if device == "cpu":
            raise CliError(
                f"--model {name} loads the model in 4-bit, which needs a CUDA GPU; "
                "this run would use the CPU",
                help=[_NO_MODEL_FLAG, "Run `analyze-video-axi doctor` to check the device"],
            )
        if not quant_installed():
            raise CliError(
                f"--model {name} needs the {QUANT_PACKAGE} package, which is not installed",
                help=[
                    "Install the extra: `uv sync --extra 8b` in a checkout, or "
                    '`pip install "analyze-video-axi[8b]"`',
                    _NO_MODEL_FLAG,
                ],
            )
    return require_model(choice.role)
