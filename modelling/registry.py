import dataclasses
from collections.abc import Callable

from torch import nn


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    pipeline_cls: type
    repo_id: str
    filename: str
    text_encoder_id: str
    sample_defaults: dict  # default kwargs for pipeline.generate()


# each model family adds its entries in its package __init__.py
MODELS: dict[str, ModelSpec] = {}


def load_pipeline(name: str, text_encoder: Callable | None = None):
    """If text_encoder is given, use it instead of loading the model's own."""
    return MODELS[name].pipeline_cls.load(name, text_encoder)


def load_text_encoder(name: str) -> nn.Module:
    """Load only the text encoder of a pipeline."""
    spec = MODELS[name]
    return spec.pipeline_cls.text_encoder_cls(spec.text_encoder_id)
