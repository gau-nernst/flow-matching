import argparse
import logging
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

# improve memory usage
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# by default, torch.compile cache are written to /tmp/torchinductor_username,
# which does not persist across restarts. write to local dir for persistence.
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(__file__).parent / "torchinductor")

import pandas as pd
import psutil
import torch
import wandb
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from tqdm import tqdm

from config import load_config, save_config
from modelling import MODELS
from train_utils import EMA, CachedTextEncoder, compute_loss, random_resize, setup_model

logger = logging.getLogger(__name__)


class ImageDataset(IterableDataset):
    def __init__(
        self,
        meta_path: str,
        img_dir: str,
        min_size: int,
        max_size: int,
        batch_tokens: int,
    ) -> None:
        self.img_dir = Path(img_dir)
        self.min_size = min_size
        self.max_size = max_size
        self.batch_tokens = batch_tokens

        if str(meta_path).endswith(".tsv"):
            meta = pd.read_csv(meta_path, sep="\t")
        else:
            meta = pd.read_csv(meta_path)
        self.filenames = meta["filename"].tolist()
        self.prompts = meta["prompt"].tolist()
        logger.info("Dataset %s has %i images", meta_path, len(self.filenames))

        self.shuffle_rng = torch.Generator()
        self.shuffle_rng.seed()

    # yields (list of uint8 [H, W, 3], list of prompts). sizes can differ.
    # a batch holds up to batch_tokens image tokens (16x16 pixels each). a larger image is batched alone
    def __iter__(self):
        batch = []
        num_tokens = 0
        counter = -1

        # NOTE: not handle distributed training for now
        worker_info = get_worker_info()
        if worker_info is not None:
            num_workers = worker_info.num_workers
            worker_id = worker_info.id
        else:
            num_workers = 1
            worker_id = 0

        while True:
            # indices sequence is identical across workers
            indices = torch.randperm(len(self.filenames), generator=self.shuffle_rng)
            for idx in indices:
                counter = (counter + 1) % num_workers
                if counter != worker_id:
                    continue

                # torchvision 0.20 has memory leak when decoding webp. use PIL for robustness
                img_path = self.img_dir / self.filenames[idx]
                img_pil = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
                img_pt = random_resize(img_pil, self.min_size, self.max_size)

                img_tokens = img_pt.shape[0] * img_pt.shape[1] // 256
                if batch and num_tokens + img_tokens > self.batch_tokens:
                    imgs, prompts = zip(*batch)
                    yield list(imgs), list(prompts)
                    batch = []
                    num_tokens = 0

                batch.append((img_pt, self.prompts[idx]))
                num_tokens += img_tokens


@torch.no_grad()
@torch.compiler.set_stance("force_eager")
def save_images(
    pipeline,
    prompts: list[str],
    save_dir: Path,
    img_size: tuple[int, int],
    batch_size: int = 4,
    **sample_kwargs,
):
    pipeline.model.eval()
    save_dir.mkdir(parents=True, exist_ok=True)

    for offset in tqdm(range(0, len(prompts), batch_size), "Generating images", dynamic_ncols=True):
        curr_prompts = prompts[offset : offset + batch_size]
        imgs = pipeline.generate(curr_prompts, img_size=img_size, seed=2024 + offset, **sample_kwargs).cpu()
        for img_idx in range(imgs.shape[0]):
            save_path = save_dir / f"{offset + img_idx:04d}.webp"
            Image.fromarray(imgs[img_idx].numpy()).save(save_path, lossless=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path, help="YAML file. see configs/example.yaml")
    config = load_config(parser.parse_args().config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # logs every request to HF hub

    # neg_prompt is set here, so that the cached one is always the one used in eval
    sample_kwargs = {"neg_prompt": "", **MODELS[config.model].sample_defaults, **config.eval_sample_kwargs}
    config.eval_sample_kwargs = sample_kwargs  # so that the saved config has the model's defaults too
    grad_accum = config.gradient_accumulation
    torch._dynamo.config.cache_size_limit = 1000
    torch._dynamo.config.accumulated_cache_size_limit = 1000

    wandb.init(project="T2I finetune", name=config.run_name, dir="/tmp", mode="disabled" if config.profile else None)

    train_ds = ImageDataset(
        config.meta_path,
        config.img_dir,
        config.min_size,
        config.max_size,
        config.batch_tokens // grad_accum,
    )
    train_dloader = iter(DataLoader(train_ds, batch_size=None, num_workers=config.num_workers, pin_memory=True))

    # encode all prompts first, so that the text encoder and the diffusion model are never on GPU together
    test_prompts = [line.rstrip() for line in open(config.eval_prompt_path, encoding="utf-8")]
    text_encoder = CachedTextEncoder(config.model, [*train_ds.prompts, *test_prompts, sample_kwargs["neg_prompt"]])
    pipeline = setup_model(
        config.model,
        config.lora_rank,
        config.lora_targets,
        config.fp8,
        config.compile,
        config.mem_budget,
        config.ckpt_ratio,
        text_encoder,
    )

    def run_eval(save_dir: Path):
        save_images(pipeline, test_prompts, save_dir, config.eval_img_size, **sample_kwargs)

    model = pipeline.model
    ema = EMA(model) if config.ema else None
    optim = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay, fused=True)
    logger.info(model)
    logger.info(f"No. of trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    logger.info(f"No. of non-trainable params: {sum(p.numel() for p in model.parameters() if not p.requires_grad):,}")

    log_dir = config.log_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{config.run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, log_dir / "config.yaml")
    ckpt_dir = log_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    img_dir = log_dir / "images"
    img_dir.mkdir(exist_ok=True)
    shutil.copy(config.eval_prompt_path, img_dir / "prompts.txt")  # keep prompts next to the images they produced

    # inference before any training
    if not config.profile:
        run_eval(img_dir / "step000000")

    step = 0
    pbar = tqdm(total=config.num_steps, dynamic_ncols=True)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    time0 = time.perf_counter()
    num_imgs = 0
    while step < config.num_steps:
        if config.profile:
            if step == 5:
                prof = torch.profiler.profile(with_stack=True)
                prof.__enter__()
            elif step == 10:
                prof.__exit__(None, None, None)
                prof.export_chrome_trace("trace.json.gz")
                break

        for _ in range(grad_accum):
            imgs, prompts = next(train_dloader)

            num_imgs += len(imgs)
            with torch.no_grad():
                latents = [pipeline.ae.encode(x.cuda(non_blocking=True)[None])[0] for x in imgs]
                txt = pipeline.text_encoder(prompts)
            loss = compute_loss(model, latents, config.time_sampler, txt)
            loss.div(grad_accum).backward()

        if step % config.log_interval == 0:
            grad_norm = sum(p.grad.square().sum() for p in model.parameters() if p.grad is not None) ** 0.5
            log_dict = dict(
                loss=loss.item(),
                grad_norm=grad_norm,
            )
            wandb.log(log_dict, step)

        optim.step()
        optim.zero_grad()
        if ema is not None:
            ema.update(step)
        step += 1
        pbar.update()

        if step % config.log_interval == 0:
            memory_info = psutil.virtual_memory()
            time1 = time.perf_counter()
            log_dict = dict(
                imgs_per_second=num_imgs / (time1 - time0),
                max_memory_allocated=torch.cuda.max_memory_allocated() / 1e9,
                cpu_mem_active=memory_info.active / 1e9,
                cpu_mem_used=memory_info.used / 1e9,
            )
            wandb.log(log_dict, step=step)
            time0 = time1
            num_imgs = 0

        if step % config.eval_interval == 0:
            # only save LoRA weights (the only trainable params)
            ckpt = dict(
                model={name: p.detach().bfloat16() for name, p in model.named_parameters() if p.requires_grad},
                step=step,
                model_name=config.model,
            )
            if ema is not None:
                ckpt["ema"] = ema.state_dict()
            torch.save(ckpt, ckpt_dir / f"step{step:06d}.pth")

            run_eval(img_dir / f"step{step:06d}")
            if ema is not None:
                ema.swap_params()
                run_eval(img_dir / f"step{step:06d}_ema")
                ema.swap_params()
            model.train()

    wandb.finish()
