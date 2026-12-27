"""
uvicorn webui.viewer:app --host 0.0.0.0 --port 8100
"""

import base64
import io
import json
import mimetypes
import os
import re
import shutil
import urllib.request
from functools import lru_cache
from http.client import HTTPException as HTTPClientError
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from caption import post

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPO_ROOT = Path(__file__).resolve().parents[1]  # relative paths typed in the pages start here
IMAGE_EXTS = {".webp", ".png", ".jpg", ".jpeg", ".bmp", ".gif"}
STEP_RE = re.compile(r"^step(\d+)(_ema)?$")


def repo_path(path: str) -> Path:
    out = (REPO_ROOT / Path(path).expanduser()).resolve()  # an absolute path stays as is
    if not out.exists():
        raise HTTPException(400, f"Not found: {out}")
    return out


app = FastAPI()
app.mount("/static", StaticFiles(directory=STATIC_DIR))


@app.get("/")
def index_page():
    return FileResponse(STATIC_DIR / "viewer_index.html")


@app.get("/val")
def val_page():
    return FileResponse(STATIC_DIR / "val_viewer.html")


@app.get("/dataset")
def dataset_page():
    return FileResponse(STATIC_DIR / "dataset.html")


@app.get("/file")
def file(path: str, thumb: bool = False):
    # pages only ever ask for images; refuse anything else so this can't read arbitrary files
    out = Path(path).resolve()
    if out.suffix.lower() not in IMAGE_EXTS or not out.is_file():
        raise HTTPException(404)
    if not thumb:
        return FileResponse(out)
    with Image.open(out) as img:
        img.thumbnail((128, 128))
        buf = io.BytesIO()
        ImageOps.exif_transpose(img).convert("RGB").save(buf, format="WEBP")
    return Response(buf.getvalue(), media_type="image/webp", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/val/runs")
def val_runs(logs: str):
    # a run is any directory with an images/ subdirectory; logs itself may be a run
    root = repo_path(logs)
    runs = []
    for run in sorted((p.parent for p in root.rglob("images") if p.is_dir()), key=lambda p: p.name, reverse=True):
        steps = []
        for d in (run / "images").iterdir():
            if d.is_dir() and (m := STEP_RE.match(d.name)):
                files = sorted(f.name for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS)
                steps.append(dict(dir=d.name, step=int(m.group(1)), ema=bool(m.group(2)), files=files))
        steps.sort(key=lambda s: (s["step"], s["ema"]))
        runs.append(dict(id=str(run.relative_to(root)), steps=steps))
    return dict(root=str(root), runs=runs)


@app.get("/api/val/prompts")
def val_prompts(logs: str, run: str, prompts: str = ""):
    # a run's own images/prompts.txt (saved by train_lora.py) takes priority over the prompts box
    path = repo_path(logs) / run / "images" / "prompts.txt"
    if not path.is_file():
        path = repo_path(prompts) if prompts else None
    return dict(path=str(path) if path else None, prompts=path.read_text().splitlines() if path else [])


@app.get("/api/ds/dataset")
def ds_dataset(captions: Annotated[list[str], Query()], data: str = "data"):
    # TSV filenames are paths relative to data, used as-is. re-read on every load to pick up new captions
    root = repo_path(data)
    images = {str(p.relative_to(root)) for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    sources, by_file = {}, {}
    for c in captions:
        path = repo_path(c)
        sources[c] = str(path.stat().st_mtime_ns)  # sent back on save, to detect a file changed since this load
        df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        # an image may have several captions per file, so a caption is identified by its row
        for row, (f, text) in enumerate(zip(df["filename"], df["prompt"], strict=True)):
            by_file.setdefault(f, {}).setdefault(c, []).append(dict(row=row, text=text))

    items = [dict(file=f, exists=f in images, captions=by_file.get(f, {})) for f in sorted(images.union(by_file))]
    return dict(img_dir=str(root), sources=sources, items=items)


@app.post("/api/ds/save")
def ds_save(
    captions: Annotated[str, Body()], version: Annotated[str, Body()], edits: Annotated[dict[int, str], Body()]
):
    path = repo_path(captions)
    if path.suffix != ".tsv":
        raise HTTPException(400, f"Not a .tsv file: {path}")
    if str(path.stat().st_mtime_ns) != version:
        raise HTTPException(409, f"{captions} changed on disk since it was loaded, so nothing was saved to it")
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    for row, text in edits.items():
        df.loc[row, "prompt"] = text

    # TSVs are not in git: keep the original from before the first save
    backup = path.with_suffix(".bak.tsv")
    if not backup.exists():
        shutil.copy2(path, backup)
    tmp = path.with_suffix(".tmp.tsv")
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, path)
    return dict(version=str(path.stat().st_mtime_ns))


@lru_cache
def load_tokenizer(name: str):
    from transformers import AutoTokenizer  # takes seconds to import, so only when needed

    return AutoTokenizer.from_pretrained(name, trust_remote_code=False)


# counts the caption alone. the chat template around it adds a fixed 8 to 12 tokens in the models here
@app.post("/api/ds/tokens")
def ds_tokens(tokenizer: Annotated[str, Body()], texts: Annotated[list[str], Body()]):
    try:
        tok = load_tokenizer(tokenizer)
    except Exception as exc:  # transformers raises many types for a bad id
        raise HTTPException(400, f"Could not load tokenizer {tokenizer}: {str(exc).splitlines()[0]}")
    return [len(ids) for ids in tok(texts, add_special_tokens=False, verbose=False).input_ids]


@app.post("/api/ds/caption")
def ds_caption(
    data: Annotated[str, Body()],
    file: Annotated[str, Body()],
    prompt: Annotated[str, Body()],
    server: Annotated[str, Body()],
):
    root = repo_path(data)
    path = root / file
    if path.suffix.lower() not in IMAGE_EXTS or not path.is_file():
        raise HTTPException(404, f"Image not found: {path}")
    # same request as caption.py, with data as its folder (this decides {author}), but streamed
    server = server.rstrip("/")
    parts = Path(file).parts
    prompt = prompt.replace("{author}", parts[0] if len(parts) > 1 else "")
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    image = f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
    content = [dict(type="image_url", image_url=dict(url=image)), dict(type="text", text=prompt)]

    # one JSON object per line: {"text": next piece} or {"error": message}
    def stream():
        try:
            payload = dict(
                model=post(f"{server}/models")["data"][0]["id"],
                messages=[dict(role="user", content=content)],
                reasoning_effort="medium",
                stream=True,
            )
            headers = {"Content-Type": "application/json"}
            req = urllib.request.Request(f"{server}/chat/completions", json.dumps(payload).encode(), headers)
            with urllib.request.urlopen(req) as resp:
                for line in resp:
                    data = line.decode().removeprefix("data:").strip()
                    if data == "[DONE]":
                        return
                    if not data.startswith("{"):  # blank lines and keep-alive comments
                        continue
                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise ValueError(chunk["error"])
                    if chunk["choices"] and (text := chunk["choices"][0]["delta"].get("content")):
                        yield json.dumps(dict(text=text)) + "\n"
            raise ValueError("the connection closed before the caption was finished")
        except (OSError, HTTPClientError, ValueError, LookupError) as exc:
            yield json.dumps(dict(error=f"Caption server: {exc}")) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")
