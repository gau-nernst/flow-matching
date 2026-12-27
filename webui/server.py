import base64
import gc
import io
import json
import queue
import threading
from pathlib import Path

import requests
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from modelling import MODELS, Flux2Pipeline, ZImagePipeline, load_pipeline
from modelling.linear import Linear

APP_ROOT = Path(__file__).resolve().parent
STATIC_DIR = APP_ROOT / "static"
IMAGE_DIR = APP_ROOT / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DEFAULTS = {name: spec.sample_defaults for name, spec in MODELS.items()}

PIPELINE: Flux2Pipeline | ZImagePipeline | None = None
# sent to the page. lora: path, scale, use_ema, num_layers, trained_on
SERVER_STATE = {"active_model": None, "active_fp8": False, "lora": None, "attention_impl": "pt"}
GPU_LOCK = threading.Lock()  # held while using or changing PIPELINE. endpoints run in parallel threads

app = FastAPI()
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/health")
def health():
    return None


@app.get("/")
def index():
    return HTMLResponse((STATIC_DIR / "index.html").read_text())


# groups registry names for the UI: an entry is a variant of another when its name is that name + "-suffix",
# e.g. "flux2-klein-4B-fp8" of "flux2-klein-4B". the base entry also gets online block FP8.
def _model_groups() -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for name in MODELS:
        bases = [b for b in MODELS if name.startswith(b + "-")]
        base = max(bases, key=len) if bases else None
        group, label = (base, name[len(base) + 1 :]) if base else (name, "bf16")
        groups.setdefault(group, []).append(dict(label=label, model=name, fp8=False))
    for group, variants in groups.items():
        if group in MODELS:
            variants.sort(key=lambda v: v["model"] != group)  # base first
            variants.append(dict(label="Block FP8 (online)", model=group, fp8=True))
    return [dict(name=group, variants=variants) for group, variants in groups.items()]


@app.get("/models")
def list_models():
    return {
        "models": list(MODEL_DEFAULTS.keys()),
        "groups": _model_groups(),
        "defaults": MODEL_DEFAULTS,
        **SERVER_STATE,
    }


def _set_attention_impl(attention_impl: str) -> int:
    if PIPELINE is None:
        return 0

    model = PIPELINE.model
    updated = 0
    for module in model.modules():
        if hasattr(module, "attn_impl"):
            module.attn_impl = attention_impl
            updated += 1
    return updated


@app.post("/attention/{attention_impl}")
def set_attention_impl(attention_impl: str):
    if attention_impl not in {"pt", "qk-fp8"}:
        raise HTTPException(status_code=400, detail="Unsupported attention implementation")

    with GPU_LOCK:
        updated = _set_attention_impl(attention_impl)
        SERVER_STATE["attention_impl"] = attention_impl
    return {"attention_impl": attention_impl, "updated_modules": updated}


@app.get("/proxy")
def image_proxy(url: str) -> Response:
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    content_type = resp.headers.get("content-type", "application/octet-stream")
    return Response(content=resp.content, media_type=content_type)


@app.get("/image", response_class=JSONResponse)
def image_list():
    items = []
    for path in IMAGE_DIR.iterdir():
        if not (path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}):
            continue
        items.append({"filename": path.name})
    return items


@app.get("/image/{filename}", response_class=FileResponse)
def image_get(filename: str):
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=404, detail="Unknown image")
    path = IMAGE_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Unknown image")
    return FileResponse(path)


@app.post("/image", response_class=JSONResponse)
def image_import(
    file: UploadFile = File(...),
):
    data = file.file.read()
    filename = file.filename or ""
    if not filename or filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if "/" in filename or "\\" in filename or Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = IMAGE_DIR / filename
    if path.exists():
        raise HTTPException(status_code=409, detail="File already exists")
    Image.open(io.BytesIO(data))
    path.write_bytes(data)


def _cap_pixels(img: Image.Image, count: int):
    w, h = img.size
    if w * h <= count:
        return img

    scale = (count / (w * h)) ** 0.5
    new_w = round(w * scale)
    new_h = round(h * scale)
    return img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)


@app.post("/generate")
def generate(
    prompt: str = Form(...),
    neg_prompt: str = Form(""),
    width: int = Form(512),
    height: int = Form(512),
    cfg_scale: float = Form(1.0),
    num_steps: int = Form(4),
    seed: int | None = Form(None),
    images: list[UploadFile] = File(default=[]),
):
    if PIPELINE is None:
        raise HTTPException(status_code=400, detail="No model loaded")

    kwargs = dict(
        prompt=prompt,
        img_size=(height, width),
        cfg_scale=cfg_scale,
        num_steps=num_steps,
        seed=seed,
        pbar=False,
    )

    # an empty negative prompt keeps the pipeline's default (Fibo's is an empty JSON caption)
    if neg_prompt:
        kwargs.update(neg_prompt=neg_prompt)

    # Flux2-klein specific logic
    limit_pixels = 2048 * 2048 if len(images) == 1 else 1024 * 1024
    ref_imgs = []
    for image in images:
        data = image.file.read()
        img = Image.open(io.BytesIO(data))
        img = _cap_pixels(img, limit_pixels)
        ref_imgs.append(img.convert("RGB"))

    if ref_imgs:
        kwargs.update(ref_imgs=ref_imgs)

    stream_queue: queue.Queue[str | None] = queue.Queue()

    def emit(payload: dict) -> None:
        stream_queue.put(json.dumps(payload, separators=(",", ":")) + "\n")

    def run_job() -> None:
        try:
            # emit progress
            def progress_cb(step: int, total: int) -> None:
                emit({"type": "progress", "step": step, "total": total})

            with GPU_LOCK:
                img_pt = PIPELINE.generate(**kwargs, progress_cb=progress_cb)
            img_np = img_pt.squeeze(0).cpu().numpy()
            pil_img = Image.fromarray(img_np)

            # for the last event, emit the image in base64
            img_bytes = io.BytesIO()
            pil_img.save(img_bytes, format="WEBP", lossless=True)
            img_bytes.seek(0)
            encoded = base64.b64encode(img_bytes.getvalue()).decode("ascii")
            emit({"type": "done", "image_base64": encoded, "width": pil_img.width, "height": pil_img.height})

        except Exception as exc:
            emit({"type": "error", "message": str(exc)})

        finally:
            stream_queue.put(None)  # end signal

    threading.Thread(target=run_job).start()

    def stream():
        while True:
            item = stream_queue.get()
            if item is None:
                break
            yield item

    return StreamingResponse(stream(), media_type="application/x-ndjson")


# rewrites the prompt with an LLM, following the instructions written in the page.
# base_url is any OpenAI-compatible server, e.g. https://openrouter.ai/api/v1 or a local vLLM (no key needed)
@app.post("/upsample_prompt")
def upsample_prompt(
    prompt: str = Form(...),
    instructions: str = Form(...),
    base_url: str = Form(...),
    api_key: str = Form(""),
    llm: str = Form(""),
    images: list[UploadFile] = File(default=[]),
):
    content = [{"type": "text", "text": prompt}]
    for image in images:
        buf = io.BytesIO()
        _cap_pixels(Image.open(image.file).convert("RGB"), 1024 * 1024).save(buf, format="JPEG", quality=90)
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})

    base_url = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        if not llm:  # a local server usually has just one
            llm = requests.get(f"{base_url}/models", headers=headers, timeout=10).json()["data"][0]["id"]
        messages = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": content if images else prompt},
        ]
        payload = {"model": llm, "messages": messages}
        resp = requests.post(f"{base_url}/chat/completions", json=payload, headers=headers, timeout=180)
        if not resp.ok:
            raise ValueError(f"{resp.status_code} {resp.text[:300]}")
        text = (resp.json()["choices"][0]["message"]["content"] or "").strip()
        if not text:
            raise ValueError("empty reply")
    except (requests.RequestException, ValueError, LookupError, TypeError) as exc:
        raise HTTPException(status_code=502, detail=f"Prompt upsampler: {exc}") from exc
    return {"prompt": text}


@app.post("/model/{model_name}")
def load_model(model_name: str, fp8: bool = False):
    global PIPELINE
    with GPU_LOCK:
        prev_lora = SERVER_STATE["lora"]
        SERVER_STATE.update(active_model=None, active_fp8=False, lora=None)
        PIPELINE = None
        gc.collect()
        torch.cuda.empty_cache()
        PIPELINE = load_pipeline(model_name)
        _set_attention_impl(SERVER_STATE["attention_impl"])
        PIPELINE.cuda()
        SERVER_STATE["active_model"] = model_name
        if fp8:
            _quantize_fp8()
            SERVER_STATE["active_fp8"] = True

        # the new pipeline has no LoRA. re-apply the previous one if there was any.
        lora_error = None
        if prev_lora is not None:
            try:
                _load_lora(prev_lora["path"], prev_lora["scale"], prev_lora["use_ema"])
            except HTTPException as exc:
                lora_error = exc.detail
        return {**SERVER_STATE, "prev_lora": prev_lora, "lora_error": lora_error}


def _quantize_fp8() -> None:
    # same as training (train_utils.setup_model): block-FP8 weights for Linears in LoRA blocks
    model = PIPELINE.model
    if not hasattr(model, "lora_blocks"):
        raise HTTPException(status_code=400, detail="FP8 is not supported for this model")
    for layer in model.lora_blocks():
        for m in layer.modules():
            if isinstance(m, Linear) and m.weight.dtype in (torch.bfloat16, torch.float32):
                m.to_fp8_1d2d()
    gc.collect()
    torch.cuda.empty_cache()


def _remove_lora() -> None:
    for module in PIPELINE.model.modules():
        if hasattr(module, "lora_a"):
            del module.lora_a, module.lora_b, module.lora_scale


def _apply_lora(path: str, scale: float, use_ema: bool) -> tuple[int, str | None]:
    # no model_name check: training on base and running on distilled is common
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    _remove_lora()
    state_dict = ckpt["ema"] if use_ema else ckpt["model"]
    for name, weight in state_dict.items():
        module_name, param_name = name.rsplit(".", 1)  # lora_a / lora_b
        module = PIPELINE.model.get_submodule(module_name)
        setattr(module, param_name, torch.nn.Parameter(weight.cuda(), requires_grad=False))
        module.lora_scale = scale
    return len(state_dict) // 2, ckpt.get("model_name")


def _load_lora(path: str, scale: float, use_ema: bool) -> None:
    if PIPELINE is None:
        raise HTTPException(status_code=400, detail="No model loaded")
    if not Path(path).is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    try:
        num_layers, trained_on = _apply_lora(path, scale, use_ema)
    except (KeyError, ValueError, AttributeError) as exc:
        _remove_lora()  # don't leave a partially applied LoRA
        SERVER_STATE["lora"] = None
        missing = "no EMA weights in checkpoint" if use_ema and isinstance(exc, KeyError) else str(exc)
        raise HTTPException(status_code=400, detail=f"Could not apply LoRA: {missing}")
    SERVER_STATE["lora"] = dict(path=path, scale=scale, use_ema=use_ema, num_layers=num_layers, trained_on=trained_on)


@app.post("/lora")
def load_lora(path: str = Form(...), scale: float = Form(1.0), use_ema: bool = Form(False)):
    with GPU_LOCK:
        _load_lora(path, scale, use_ema)
        return SERVER_STATE


@app.post("/lora/scale")
def set_lora_scale(scale: float = Form(...)):
    with GPU_LOCK:
        if SERVER_STATE["lora"] is None:
            raise HTTPException(status_code=400, detail="No LoRA loaded")
        for module in PIPELINE.model.modules():
            if hasattr(module, "lora_a"):
                module.lora_scale = scale
        SERVER_STATE["lora"]["scale"] = scale
        return SERVER_STATE


@app.delete("/lora")
def unload_lora():
    with GPU_LOCK:
        if PIPELINE is not None:
            _remove_lora()
        SERVER_STATE["lora"] = None
        return SERVER_STATE


@app.get("/vram")
def vram() -> JSONResponse:
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    used_bytes = total_bytes - free_bytes
    return {
        "free_bytes": free_bytes,
        "total_bytes": total_bytes,
        "used_bytes": used_bytes,
    }
