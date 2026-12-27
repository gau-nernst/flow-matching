# https://github.com/black-forest-labs/flux2/blob/b56ac614/src/flux2/text_encoder.py

import math
from collections.abc import Callable

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizer

from ..offload import PerLayerOffloadCUDAStream
from ..qwen3 import Qwen3ForCausalLM
from ..registry import MODELS
from ..solvers import get_solver
from ..utils import list_to_tensor_async
from ..vae import load_vae
from .model import Flux2, load_flux2


# TODO: might unify with Z-Image
class Flux2Qwen3TextEncoder(nn.Module):
    def __init__(self, model_id: str):
        super().__init__()
        self.model = Qwen3ForCausalLM.from_pretrained(model_id).model
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(model_id)

        # TODO: we can truncate Qwen3 to 27 layers
        self.model.eval()
        self.output_indices = [8, 17, 26]  # hidden_states[9, 18, 27] in HF

    @torch.no_grad()
    def forward(self, texts: str | list[str]) -> Tensor:
        if isinstance(texts, str):
            texts = [texts]

        texts = [
            self.tokenizer.apply_chat_template(
                [dict(role="user", content=txt)],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for txt in texts
        ]
        inputs = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        device = next(self.parameters()).device

        # same as HF: mask pad tokens as keys only. the DiT attends to pad tokens.
        pad_mask = inputs["attention_mask"].pin_memory().to(device, non_blocking=True).bool()  # [B, L]
        L = pad_mask.shape[1]
        attn_mask = torch.ones(L, L, dtype=torch.bool, device=device).tril() & pad_mask[:, None, None, :]

        input_ids = inputs["input_ids"].pin_memory().to(device, non_blocking=True)
        outputs = self.model(input_ids, output_indices=self.output_indices, attn_mask=attn_mask)
        return torch.cat(outputs, dim=-1)


class Flux2Pipeline:
    text_encoder_cls = Flux2Qwen3TextEncoder

    def __init__(
        self,
        flux: Flux2 | None = None,
        text_encoder: str | Callable = "Qwen/Qwen3-4B-FP8",  # model id, or a stand-in for text_encoder_cls
        offload_flux: bool = False,
        sample_defaults: dict | None = None,  # used by generate(). default: flux2-klein-4B
    ) -> None:
        self.model = flux or load_flux2()
        self.sample_defaults = sample_defaults or MODELS["flux2-klein-4B"].sample_defaults
        self.ae = load_vae("flux2").bfloat16()
        if isinstance(text_encoder, str):
            text_encoder = self.text_encoder_cls(text_encoder)
        self.text_encoder = text_encoder

        self.flux_offloader = PerLayerOffloadCUDAStream(self.model, enable=offload_flux)

    def cpu(self):
        for m in (self.ae, self.text_encoder, self.flux_offloader):
            m.cpu()
        return self

    def cuda(self):
        for m in (self.ae, self.text_encoder, self.flux_offloader):
            m.cuda()
        return self

    @classmethod
    def load(cls, name: str, text_encoder: Callable | None = None):
        spec = MODELS[name]
        return cls(load_flux2(name), text_encoder or spec.text_encoder_id, sample_defaults=spec.sample_defaults)

    # cfg_scale and num_steps default to self.sample_defaults
    @torch.no_grad()
    def generate(
        self,
        prompt: str | list[str],
        neg_prompt: str | list[str] = "",
        ref_imgs: list[Image.Image] | None = None,
        img_size: int | tuple[int, int] = 512,
        guidance: Tensor | float | None = None,
        cfg_scale: float | None = None,
        num_steps: int | None = None,
        seed: int | None = None,
        solver: str = "euler",
        pbar: bool = False,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> Tensor:
        cfg_scale = self.sample_defaults["cfg_scale"] if cfg_scale is None else cfg_scale
        num_steps = self.sample_defaults["num_steps"] if num_steps is None else num_steps
        if ref_imgs is not None and not isinstance(prompt, str) and len(prompt) > 1:
            raise ValueError("ref_imgs needs a single prompt")
        txt = self.text_encoder(prompt)

        if cfg_scale != 1.0:
            neg_txt = self.text_encoder(neg_prompt)
            if neg_txt.shape[0] == 1:
                neg_txt = neg_txt.expand(txt.shape[0], -1, -1)
        else:
            neg_txt = None

        bsize = txt.shape[0]
        if isinstance(img_size, int):
            height = width = img_size
        else:
            height, width = img_size

        ae = self.ae
        shape = (bsize, height // ae.downsample // 2, width // ae.downsample // 2, self.ae.cfg.z_dim * 4)
        device = ae.encoder.conv_in.weight.device

        # keep latents in FP32 for accurate .lerp()
        rng = torch.Generator(device).manual_seed(seed) if seed is not None else None
        noise = torch.randn(shape, device=device, dtype=torch.float32, generator=rng)

        timesteps = torch.linspace(1.0, 0.0, num_steps + 1)
        timesteps = flux2_time_shift(timesteps, num_steps, shape[1] * shape[2])
        timesteps = timesteps.tolist()

        if ref_imgs is not None:
            ref_latents = []
            for img in ref_imgs:
                img = crop_to_multiple(img).convert("RGB")
                img = torch.from_numpy(np.asarray(img)).pin_memory().to(device, non_blocking=True)
                ref_latents.append(self.ae.encode(img.unsqueeze(0)).squeeze(0))
        else:
            ref_latents = None

        latents = flux2_generate(
            flux=self.model,
            latents=noise,
            ref_latents=None if ref_latents is None else [ref_latents],
            timesteps=timesteps,
            txt=txt,
            neg_txt=neg_txt,
            guidance=guidance,
            cfg_scale=cfg_scale,
            solver=solver,
            pbar=pbar,
            progress_cb=progress_cb,
        )
        return ae.decode(latents, uint8=True)


# https://github.com/black-forest-labs/flux2/blob/b56ac614/src/flux2/sampling.py#L244
def flux2_time_shift(timesteps: Tensor | float, num_steps: int, img_seq_len: int):
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666

    m_10 = a1 * img_seq_len + b1
    m_200 = a2 * img_seq_len + b2

    if img_seq_len > 4300:
        mu = m_200

    else:
        a = (m_200 - m_10) / (200 - 10)
        b = m_200 - 200 * a
        mu = a * num_steps + b

    exp_mu = math.exp(mu)
    return exp_mu / (exp_mu + 1 / timesteps - 1)


def crop_to_multiple(img: Image.Image, x: int = 16):
    W, H = img.size
    newW = W // x * x
    newH = H // x * x

    left = (W - newW) // 2
    top = (H - newH) // 2
    return img.crop((left, top, left + newW, top + newH))


@torch.no_grad()
def flux2_generate(
    flux: Flux2,
    latents: Tensor,
    timesteps: list[float],
    txt: Tensor,
    neg_txt: Tensor | None = None,
    ref_latents: list[list[Tensor]] | None = None,  # each sample's reference images, see Flux2.prepare()
    guidance: Tensor | float | None = None,
    cfg_scale: float = 1.0,
    solver: str = "euler",
    pbar: bool = False,
    progress_cb: Callable[[int, int], None] | None = None,
) -> Tensor:
    B, H, W, _ = latents.shape

    if isinstance(guidance, (int, float)):
        guidance = torch.full((B,), guidance, device=latents.device)

    num_steps = len(timesteps) - 1
    solver_ = get_solver(solver, timesteps)
    timesteps_tensor = list_to_tensor_async(timesteps, latents.device)

    latents, kwargs = flux.prepare(latents, txt, ref=ref_latents)
    if cfg_scale != 1.0:
        assert neg_txt is not None
        neg_kwargs = dict(kwargs, txt=neg_txt)

    for i in tqdm(range(num_steps), disable=not pbar, dynamic_ncols=True):
        t = timesteps_tensor[None, i]
        v = flux(latents, t, **kwargs, guidance=guidance).float()

        # classifier-free guidance
        if cfg_scale != 1.0:
            neg_v = flux(latents, t, **neg_kwargs, guidance=guidance).float()
            v = neg_v.lerp(v, cfg_scale)

        latents = solver_.step(latents, v, i)
        if progress_cb is not None:
            progress_cb(i + 1, num_steps)

    return flux.unpatchify(latents, (H, W))
