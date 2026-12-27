# https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/f972bd4/transformer/pipeline_moss_image.py

from collections.abc import Callable

import torch
from torch import Tensor, nn
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizer

from ..linear import Linear
from ..qwen3_5 import Qwen3_5Model
from ..registry import MODELS
from ..solvers import get_solver
from ..utils import list_to_tensor_async
from ..vae import load_vae
from .model import MOSSImage, load_moss_image


class MOSSImageTextEncoder(nn.Module):
    def __init__(self, model_id: str = "Qwen/Qwen3.5-9B") -> None:
        super().__init__()
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = Qwen3_5Model.from_pretrained(model_id)
        self.max_length = 4096

        # online block FP8, same recipe as Qwen's FP8 checkpoints, which also leave in_proj_ba in BF16
        for name, m in self.model.named_modules():
            if isinstance(m, Linear) and m.weight.dtype == torch.bfloat16 and not name.endswith("in_proj_ba"):
                m.to_fp8_1d2d()

    # encode each prompt separately, without padding
    @torch.no_grad()
    def forward(self, texts: str | list[str]) -> list[Tensor]:
        if isinstance(texts, str):
            texts = [texts]

        device = self.model.embed_tokens.weight.device
        outputs = []
        for text in texts:
            text = self.tokenizer.apply_chat_template(
                [dict(role="user", content=text)], tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            input_ids = self.tokenizer(text, truncation=True, max_length=self.max_length, return_tensors="pt").input_ids
            outputs.append(self.model(input_ids.pin_memory().to(device, non_blocking=True))[0])
        return outputs


class MOSSImagePipeline:
    text_encoder_cls = MOSSImageTextEncoder

    def __init__(
        self,
        moss: MOSSImage | None = None,
        text_encoder: str | Callable = "Qwen/Qwen3.5-9B",  # model id, or a stand-in for text_encoder_cls
        sample_defaults: dict | None = None,  # used by generate(). default: moss-image-sft
    ) -> None:
        self.model = moss or load_moss_image()
        self.sample_defaults = sample_defaults or MODELS["moss-image-sft"].sample_defaults
        self.ae = load_vae("flux2_small").bfloat16()  # reference runs the VAE in FP32
        if isinstance(text_encoder, str):
            text_encoder = self.text_encoder_cls(text_encoder)
        self.text_encoder = text_encoder

    def cpu(self):
        for m in (self.model, self.ae, self.text_encoder):
            m.cpu()
        return self

    def cuda(self):
        for m in (self.model, self.ae, self.text_encoder):
            m.cuda()
        return self

    @classmethod
    def load(cls, name: str, text_encoder: Callable | None = None):
        spec = MODELS[name]
        return cls(load_moss_image(name), text_encoder or spec.text_encoder_id, sample_defaults=spec.sample_defaults)

    # cfg_scale, num_steps, shift and uncond_skip_layers default to self.sample_defaults
    @torch.no_grad()
    def generate(
        self,
        prompt: str | list[str],
        neg_prompt: str = "",
        img_size: int | tuple[int, int] = 1024,
        cfg_scale: float | None = None,
        num_steps: int | None = None,
        shift: float | None = None,
        uncond_skip_layers: tuple[int, ...] | None = None,
        seed: int | None = None,
        solver: str = "euler",
        pbar: bool = False,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> Tensor:
        cfg_scale = self.sample_defaults["cfg_scale"] if cfg_scale is None else cfg_scale
        num_steps = self.sample_defaults["num_steps"] if num_steps is None else num_steps
        shift = self.sample_defaults["shift"] if shift is None else shift
        if uncond_skip_layers is None:
            uncond_skip_layers = self.sample_defaults["uncond_skip_layers"]
        txts = self.text_encoder(prompt)
        neg_txts = self.text_encoder(neg_prompt) if cfg_scale != 1.0 else None
        if neg_txts is not None and len(neg_txts) == 1:
            neg_txts = neg_txts * len(txts)

        height, width = (img_size, img_size) if isinstance(img_size, int) else img_size
        ae = self.ae
        H = height // ae.downsample // 2
        W = width // ae.downsample // 2
        device = ae.encoder.conv_in.weight.device
        rng = torch.Generator(device).manual_seed(seed) if seed is not None else None

        # sample noise per image, so a seed gives the same image regardless of batch size
        noise = torch.cat([torch.randn(1, H, W, ae.cfg.z_dim * 4, device=device, generator=rng) for _ in txts])
        latents = moss_image_generate(
            moss=self.model,
            latents=noise,
            timesteps=moss_image_timesteps(num_steps, shift),
            txt=txts,
            neg_txt=neg_txts,
            cfg_scale=cfg_scale,
            uncond_skip_layers=uncond_skip_layers,
            solver=solver,
            pbar=pbar,
            progress_cb=progress_cb,
        )
        return ae.decode(latents, uint8=True)


# shifted grid, snapped to the nearest training timestep. ends with 0
def moss_image_timesteps(num_steps: int, shift: float = 5.0, num_train_timesteps: int = 1000) -> list[float]:
    def grid(count: int, shift: float):
        values = torch.linspace(1, shift / (num_train_timesteps + shift - 1), count)
        return shift * values / (1 + (shift - 1) * values)

    sigmas = grid(num_steps, shift)
    training = grid(num_train_timesteps, 1.0).flip(0)
    upper = torch.searchsorted(training, sigmas).clamp(max=num_train_timesteps - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where((sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper)
    return torch.unique_consecutive(training[nearest]).tolist() + [0.0]


@torch.no_grad()
def moss_image_generate(
    moss: MOSSImage,
    latents: Tensor,
    timesteps: list[float],
    txt: list[Tensor],
    neg_txt: list[Tensor] | None = None,
    cfg_scale: float = 1.0,
    uncond_skip_layers: tuple[int, ...] = (),
    solver: str = "euler",
    pbar: bool = False,
    progress_cb: Callable[[int, int], None] | None = None,
) -> Tensor:
    num_steps = len(timesteps) - 1
    solver_ = get_solver(solver, timesteps)
    timesteps_tensor = list_to_tensor_async(timesteps, latents.device)

    # pack, since prompts have different lengths
    imgs = list(latents)
    sizes = [x.shape[:2] for x in imgs]
    latents, pos_kwargs = moss.prepare(imgs, txt)
    neg_kwargs = moss.prepare(imgs, neg_txt)[1] if cfg_scale != 1.0 else None

    for i in tqdm(range(num_steps), disable=not pbar, dynamic_ncols=True):
        t = timesteps_tensor[None, i]
        v = moss(latents, t, **pos_kwargs).float()

        # classifier-free guidance
        if cfg_scale != 1.0:
            neg_v = moss(latents, t, **neg_kwargs, skip_layers=uncond_skip_layers).float()
            v = neg_v.lerp(v, cfg_scale)

        latents = solver_.step(latents, v, i)
        if progress_cb is not None:
            progress_cb(i + 1, num_steps)

    return torch.stack(moss.unpatchify(latents, sizes))
