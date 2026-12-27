import dataclasses
from pathlib import Path
from typing import Any

import yaml
from pydantic import TypeAdapter

from time_sampler import LogitNormal, Uniform


@dataclasses.dataclass(kw_only=True)
class Config:
    __pydantic_config__ = {"extra": "forbid"}  # reject unknown fields

    log_dir: Path
    run_name: str = "Debug"
    log_interval: int = 10
    profile: bool = False

    model: str = "flux2-klein-base-4B"
    fp8: bool = False
    compile: bool = False
    mem_budget: float = 0.7
    ckpt_ratio: float = 0.5
    lora_rank: int = 8
    lora_targets: list[str]  # layer name patterns, `*` matches anything. a Linear gets LoRA if any pattern matches

    meta_path: Path  # csv/tsv with columns: filename, prompt
    img_dir: Path
    min_size: int = 512
    max_size: int = 1024
    batch_tokens: int = 4096  # image tokens per step. 4096 is 1024x1024
    num_workers: int = 4

    num_steps: int = 100
    lr: float = 1e-4
    weight_decay: float = 0.0
    gradient_accumulation: int = 1
    time_sampler: LogitNormal | Uniform = dataclasses.field(default_factory=LogitNormal)
    ema: bool = False

    eval_prompt_path: Path  # one prompt per line
    eval_interval: int = 100  # also how often checkpoints are saved
    eval_img_size: tuple[int, int] = (512, 512)  # (height, width)
    # pipeline.generate() kwargs, overriding the model's defaults in the registry
    eval_sample_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)


def load_config(path: Path) -> Config:
    return TypeAdapter(Config).validate_python(yaml.safe_load(path.read_text()))


def save_config(config: Config, path: Path) -> None:
    path.write_text(yaml.safe_dump(TypeAdapter(Config).dump_python(config, mode="json"), sort_keys=False))
