const $ = (id) => document.getElementById(id);
const SETTINGS = ["prompt", "neg_prompt", "width", "height", "num_steps", "cfg_scale", "seed"]; // input ids and /generate fields

const st = {
  server: {}, // active_model, active_fp8, lora: mirrors the server, updated from every /model and /lora response
  busy: null, // "model" | "lora" | "generate"
  loraError: "", // shown until the next successful LoRA action
  defaults: {},
  groups: [],
  shelf: [], // {url, filename, saved, blob}: images on the server get their blob when first needed
  inputs: [], // shelf items
  results: [], // {url, filename, blob, settings, inputs, note}, newest first
  current: null, // the result on stage
  original: "", // prompt before the last upsampling
  preview: { items: [], i: 0 },
  counters: {},
};

function esc(s) { return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]); }
const icon = (name) => `<svg><use href="#i-${name}" /></svg>`;
const basename = (path) => path.split(/[\\/]/).pop() || path;

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
  clearTimeout(setStatus.timer);
  setStatus.timer = setTimeout(() => { $("status").textContent = ""; }, isError ? 8000 : 3200);
}

// fetch that throws the server's message; fields are sent as a form
async function api(url, method = "GET", fields = null) {
  let body;
  if (fields) {
    body = new FormData();
    const { images = [], ...rest } = fields;
    for (const [key, value] of Object.entries(rest)) body.append(key, value);
    for (const { blob, filename } of images) body.append("images", blob, filename);
  }
  const res = await fetch(url, { method, body });
  if (res.ok) return res;
  const text = await res.text();
  let detail;
  try { detail = JSON.parse(text).detail; } catch {}
  throw new Error(typeof detail === "string" ? detail : text || `Request failed (${res.status})`);
}
const json = async (...args) => (await api(...args)).json();

// a click handler that reports its errors
function on(id, fn, event = "click") {
  $(id).addEventListener(event, async (e) => {
    try { await fn(e); } catch (err) { setStatus(err.message, true); }
  });
}

// ---- model and LoRA ----
const variant = () => st.groups.find((g) => g.name === $("model").value)?.variants[$("variant").value];
const loraText = (lora) => `${basename(lora.path)} · ×${lora.scale}${lora.use_ema ? " · EMA" : ""}`;

function renderVariants(active) {
  const variants = st.groups.find((g) => g.name === $("model").value)?.variants || [];
  $("variant").innerHTML = variants.map((v, i) => `<option value="${i}">${esc(v.label)}</option>`).join("");
  $("variant").value = Math.max(0, variants.findIndex((v) => v.model === active?.active_model && v.fp8 === active?.active_fp8));
}

function applyDefaults() {
  for (const [id, value] of Object.entries(st.defaults[variant()?.model] || {})) {
    if (["num_steps", "cfg_scale"].includes(id)) $(id).value = value;
  }
}

function setBadge(id, text, kind) {
  $(id).textContent = $(id).title = text;
  $(id).dataset.kind = kind;
}

function renderControls() {
  const { server: { active_model: model, active_fp8: fp8, lora }, busy, loraError } = st;
  if (busy === "model") setBadge("model_badge", "Loading…", "busy");
  else setBadge("model_badge", model ? model + (fp8 ? " · Block FP8" : "") : "Not loaded", model ? "ok" : "none");

  if (busy === "lora" || (busy === "model" && lora)) setBadge("lora_badge", "Loading…", "busy");
  else if (lora) setBadge("lora_badge", loraText(lora), "ok");
  else setBadge("lora_badge", loraError ? "Failed" : "None", loraError ? "error" : "none");

  const trainedOn = lora?.trained_on && lora.trained_on !== model ? ` · trained on ${lora.trained_on}` : "";
  $("lora_detail").textContent = lora ? `${lora.num_layers} layers${trainedOn}` : loraError || (model ? "" : "Load a model first");
  $("lora_detail").classList.toggle("error", !lora && !!loraError);

  const path = $("lora_path").value.trim();
  $("load_model").textContent = model && variant()?.model === model && variant().fp8 === fp8 ? "Reload model" : "Load model";
  $("load_lora").textContent = lora && lora.path === path ? "Reload LoRA" : "Load LoRA";
  for (const id of ["model", "variant", "load_model", "qk_fp8", "lora_scale", "lora_ema"]) $(id).disabled = !!busy;
  $("load_lora").disabled = busy || !model || !path;
  $("unload_lora").disabled = busy || !lora;
  $("generate").disabled = busy || !model;
  $("generate").textContent = busy === "generate" ? "Generating…" : model ? "Generate" : "Load a model to generate";
}

function applyServer({ active_model, active_fp8, lora }) {
  st.server = { active_model, active_fp8, lora };
  if (lora) {
    $("lora_scale").value = lora.scale;
    $("lora_ema").checked = lora.use_ema;
  }
  renderControls();
}

// the server may have dropped the old model or LoRA before failing, so a failure re-reads its state
async function runBusy(kind, fn) {
  st.busy = kind;
  renderControls();
  try {
    await fn();
  } catch (err) {
    if (kind === "lora") st.loraError = err.message;
    await json("/models").then(applyServer, () => {});
    throw err;
  } finally {
    st.busy = null;
    renderControls();
  }
}

on("model", () => { renderVariants(); applyDefaults(); renderControls(); }, "change");
on("variant", () => { applyDefaults(); renderControls(); }, "change");
on("load_model", () => runBusy("model", async () => {
  const { model, fp8 } = variant();
  const data = await json(`/model/${encodeURIComponent(model)}?fp8=${fp8}`, "POST");
  const lora = data.prev_lora && basename(data.prev_lora.path);
  st.loraError = data.lora_error ? `Dropped ${lora} on model switch: ${data.lora_error}` : "";
  applyServer(data);
  setStatus(st.loraError || `Model loaded: ${model}${lora ? ` · LoRA ${lora} re-applied` : ""}`, !!st.loraError);
}));
on("qk_fp8", async (e) => {
  try {
    await api(`/attention/${e.target.checked ? "qk-fp8" : "pt"}`, "POST");
  } catch (err) {
    e.target.checked = !e.target.checked;
    throw err;
  }
}, "change");

async function loadLora() {
  const path = $("lora_path").value.trim();
  if (!path || !st.server.active_model || st.busy) return;
  await runBusy("lora", async () => {
    const data = await json("/lora", "POST", { path, scale: $("lora_scale").value, use_ema: $("lora_ema").checked });
    st.loraError = "";
    applyServer(data);
    setStatus(`LoRA loaded: ${loraText(data.lora)}`);
  });
}
on("load_lora", loadLora);
on("lora_path", (e) => { if (e.key === "Enter") return loadLora(); }, "keydown");
on("lora_path", renderControls, "input");
on("lora_ema", () => { if (st.server.lora) return loadLora(); }, "change"); // EMA has different weights
on("lora_scale", async (e) => {
  if (!st.server.lora) return; // used on next load
  try {
    applyServer(await json("/lora/scale", "POST", { scale: e.target.value }));
  } catch (err) {
    e.target.value = st.server.lora.scale;
    throw err;
  }
}, "change");
on("unload_lora", () => runBusy("lora", async () => {
  const data = await json("/lora", "DELETE");
  st.loraError = "";
  applyServer(data);
}));
document.addEventListener("click", (e) => { if (!$("setup").contains(e.target)) $("setup").open = false; });

// ---- shelf and input images ----
const blobOf = async (item) => (item.blob ??= await (await api(item.url)).blob());

function uniqueName(prefix, ext) {
  let name;
  do {
    st.counters[prefix] = (st.counters[prefix] || 0) + 1;
    name = `${prefix}${String(st.counters[prefix]).padStart(4, "0")}.${ext}`;
  } while (st.shelf.some((it) => it.filename === name));
  return name;
}

function addToShelf(blob, filename) {
  st.shelf.unshift({ url: URL.createObjectURL(blob), filename, blob, saved: false });
  renderShelf();
}

function renderShelf() {
  $("shelf").innerHTML = st.shelf.map((it, i) => `
    <div class="item" data-i="${i}">
      <div class="thumb">
        <img src="${esc(it.url)}" alt="" loading="lazy" />
        <div class="acts">
          <button data-act="add" title="Add to input images">${icon("plus")}</button>
          <button data-act="save" ${it.saved ? `title="Saved on server" disabled>${icon("check")}` : `title="Save to server">${icon("save")}`}</button>
          <button data-act="copy" title="Copy">${icon("copy")}</button>
          <button data-act="remove" title="Remove from shelf">${icon("x")}</button>
        </div>
      </div>
      <input value="${esc(it.filename)}" title="${esc(it.filename)}" aria-label="Filename" spellcheck="false" />
      <span class="size"></span>
    </div>`).join("");
}

function renderInputs() {
  $("inputs").innerHTML = st.inputs.map((it, i) => `
    <div class="item" data-i="${i}" title="${esc(it.filename)}">
      <div class="thumb">
        <img src="${esc(it.url)}" alt="${esc(it.filename)}" />
        <div class="acts"><button data-act="remove" title="Remove from inputs">${icon("x")}</button></div>
      </div>
      <span class="size"></span>
    </div>`).join("");
}

// load events don't bubble, so listen in the capture phase
for (const id of ["shelf", "inputs"]) {
  $(id).addEventListener("load", ({ target }) => {
    target.closest(".item").querySelector(".size").textContent = `${target.naturalWidth}×${target.naturalHeight}`;
  }, true);
}

on("shelf", async (e) => {
  const item = st.shelf[e.target.closest(".item")?.dataset.i];
  if (e.target.tagName === "IMG") return openPreview(item);
  const act = e.target.dataset.act;
  if (act === "add") {
    st.inputs.push(item);
    renderInputs();
  } else if (act === "save") {
    await api("/image", "POST", { file: new File([await blobOf(item)], item.filename) });
    item.saved = true;
    renderShelf();
  } else if (act === "copy") {
    await copyImage(await blobOf(item));
  } else if (act === "remove") {
    URL.revokeObjectURL(item.url);
    st.shelf = st.shelf.filter((it) => it !== item);
    st.inputs = st.inputs.filter((it) => it !== item);
    renderShelf();
    renderInputs();
  }
});
on("shelf", (e) => {
  const item = st.shelf[e.target.closest(".item").dataset.i];
  const name = e.target.value.trim();
  const taken = st.shelf.some((it) => it !== item && it.filename === name);
  if (name && !taken) item.filename = name;
  e.target.value = item.filename;
  renderInputs();
  if (taken) throw new Error(`${name} already exists`);
}, "change");
on("shelf", (e) => {
  if (e.key === "Escape") e.target.value = st.shelf[e.target.closest(".item").dataset.i].filename;
  if (e.target.tagName === "INPUT" && ["Enter", "Escape"].includes(e.key)) e.target.blur();
}, "keydown");
on("inputs", (e) => {
  const i = e.target.closest(".item")?.dataset.i;
  if (e.target.tagName === "IMG") return openPreview(st.inputs[i]);
  if (e.target.dataset.act !== "remove") return;
  st.inputs.splice(i, 1);
  renderInputs();
});

// adds files that are new on the server, and marks deleted ones as unsaved
async function importFromServer() {
  const names = (await json("/image")).map((it) => it.filename);
  for (const it of st.shelf) if (!names.includes(it.filename)) it.saved = false;
  for (const filename of names) {
    if (st.shelf.some((it) => it.filename === filename)) continue;
    st.shelf.unshift({ url: `/image/${encodeURIComponent(filename)}`, filename, saved: true });
  }
  renderShelf();
}
on("import_server", importFromServer);
on("import", () => $("file_input").click());
on("file_input", (e) => {
  for (const file of e.target.files) addToShelf(file, file.name);
  e.target.value = "";
}, "change");
on("load_url", async () => {
  const url = $("image_url").value.trim();
  if (!url) return;
  const blob = await (await api(`/proxy?url=${encodeURIComponent(url)}`)).blob();
  const ext = (blob.type.split("/")[1] || "webp").replace("jpeg", "jpg");
  const name = URL.canParse(url) && basename(new URL(url).pathname.replace(/\/+$/, "")).replace("/", "");
  addToShelf(blob, !name ? uniqueName("url_", ext) : name.includes(".") ? name : `${name}.${ext}`);
  $("image_url").value = "";
});
document.addEventListener("paste", (e) => {
  const file = [...e.clipboardData.items].find((it) => it.type.startsWith("image/"))?.getAsFile();
  if (!file) return;
  addToShelf(file, uniqueName("paste_", file.type.split("/")[1]));
  e.preventDefault();
});

// browsers only take PNG on the clipboard
async function copyImage(blob) {
  if (!navigator.clipboard) throw new Error("Browsers only allow copying over HTTPS or localhost. Long-press or right-click the image instead.");
  const bitmap = await createImageBitmap(blob);
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  canvas.getContext("2d").drawImage(bitmap, 0, 0);
  await navigator.clipboard.write([new ClipboardItem({ "image/png": await canvas.convertToBlob({ type: "image/png" }) })]);
  setStatus("Copied to clipboard");
}

// ---- full-size preview: steps through inputs, results and shelf ----
function openPreview(item) {
  const items = [...st.inputs, ...st.results, ...st.shelf];
  st.preview = { items, i: items.indexOf(item) };
  stepPreview(0);
}

function stepPreview(d) {
  const { items } = st.preview;
  const i = st.preview.i = (st.preview.i + d + items.length) % items.length;
  $("preview").querySelector("img").src = items[i].url;
  $("preview").querySelector("figcaption").textContent = `${items[i].filename} (${i + 1}/${items.length})`;
  $("preview").hidden = false;
}

on("preview", (e) => {
  if (e.target.dataset.step) stepPreview(Number(e.target.dataset.step));
  else $("preview").hidden = true;
});
document.addEventListener("keydown", (e) => {
  if ($("preview").hidden) return;
  if (e.key === "Escape") $("preview").hidden = true;
  const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (d) stepPreview(d);
});

// ---- prompt upsampler ----
const withBlobs = (items) => Promise.all(items.map(async (it) => ({ filename: it.filename, blob: await blobOf(it) })));

// where prompts are sent is always visible
function renderUpsampler() {
  const url = $("upsampler_url").value.trim();
  const host = URL.canParse(url) ? new URL(url).host : url;
  $("upsampler_summary").textContent = url ? `${host} · ${$("upsampler_model").value.trim() || "first model"}` : "Set up prompt upsampler";
}
on("upsampler", renderUpsampler, "input");

on("upsample", async () => {
  const original = $("prompt").value;
  if (!original.trim()) throw new Error("Write a prompt first");
  for (const [id, name] of [["upsampler_url", "server URL"], ["upsampler_instructions", "instructions"]]) {
    if ($(id).value.trim()) continue;
    $("upsampler").open = true;
    $(id).focus();
    throw new Error(`Enter the prompt upsampler's ${name} first`);
  }
  const label = $("upsample").querySelector("span");
  $("upsample").disabled = $("prompt").readOnly = $("restore").disabled = true;
  label.textContent = "Upsampling…";
  try {
    const { prompt } = await json("/upsample_prompt", "POST", {
      prompt: original,
      instructions: $("upsampler_instructions").value.trim(),
      base_url: $("upsampler_url").value.trim(),
      api_key: $("upsampler_key").value.trim(),
      llm: $("upsampler_model").value.trim(),
      images: await withBlobs(st.inputs),
    });
    st.original = original;
    $("prompt").value = prompt;
    $("restore").hidden = false;
  } finally {
    $("upsample").disabled = $("prompt").readOnly = $("restore").disabled = false;
    label.textContent = "Upsample prompt";
  }
});
on("restore", () => {
  $("prompt").value = st.original;
  $("restore").hidden = true;
});

// ---- generate and results ----
function showResult(result) {
  st.current = result;
  $("message").hidden = true;
  $("output").hidden = $("result_bar").hidden = false;
  $("output").src = result.url;
  $("output").style.setProperty("--ratio", result.ratio);
  $("result_prompt").textContent = $("result_prompt").title = result.settings.prompt;
  $("result_meta").textContent = result.note;
  $("results").innerHTML = st.results.map((r, i) =>
    `<div class="result" data-i="${i}" aria-current="${r === result}">
      <button title="${esc(r.note)}"><img src="${r.url}" alt="Result ${st.results.length - i}" /></button>
      <button class="remove" title="Remove">${icon("x")}</button>
    </div>`).join("");
}

function removeResult(i) {
  const [removed] = st.results.splice(i, 1);
  URL.revokeObjectURL(removed.url);
  if (st.results.length) return showResult(removed === st.current ? st.results[Math.min(i, st.results.length - 1)] : st.current);
  st.current = null;
  $("results").innerHTML = "";
  $("output").hidden = $("result_bar").hidden = true;
  $("message").innerHTML = `${icon("image")}Your image will appear here`;
  $("message").classList.remove("error");
  $("message").hidden = false;
}

on("generate", () => runBusy("generate", async () => {
  const settings = Object.fromEntries(SETTINGS.map((id) => [id, $(id).value]));
  settings.seed ||= String(Math.floor(Math.random() * 2 ** 31)); // picked here so that a result can be repeated
  const inputs = [...st.inputs];
  const { active_model, lora } = st.server;

  const start = performance.now();
  const seconds = () => `${((performance.now() - start) / 1000).toFixed(1)}s`;
  const [bar, label] = $("progress").children;
  let step = "Starting";
  const tick = () => { label.textContent = `${step} · ${seconds()}`; };
  const timer = setInterval(tick, 100);
  bar.value = 0;
  $("progress").hidden = false;
  scrollTo({ top: 0, behavior: "smooth" }); // on small screens the image is above the controls
  $("message").hidden = true;
  tick();

  try {
    const res = await api("/generate", "POST", { ...settings, images: await withBlobs(inputs) });
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "", image;
    for (let chunk; !(chunk = await reader.read()).done;) {
      const lines = (buffer + chunk.value).split("\n");
      buffer = lines.pop();
      for (const msg of lines.map((line) => JSON.parse(line))) {
        if (msg.type === "error") throw new Error(msg.message || "Generation failed");
        if (msg.type === "done") image = msg;
        if (msg.type === "progress") {
          bar.value = msg.step / msg.total;
          step = `Step ${msg.step} of ${msg.total}`;
        }
      }
    }
    if (!image) throw new Error("The server closed the connection before the image was done");
    const blob = await (await fetch(`data:image/webp;base64,${image.image_base64}`)).blob();
    const note = [`${image.width}×${image.height}`, `seed ${settings.seed}`, `${settings.num_steps} steps`, `CFG ${settings.cfg_scale}`,
      seconds(), active_model, lora && `LoRA ${loraText(lora)}`].filter(Boolean).join(" · ");
    st.results.unshift({ url: URL.createObjectURL(blob), filename: "Output", ratio: image.width / image.height, blob, settings, inputs, note });
    showResult(st.results[0]);
    $("output").animate({ opacity: [0, 1] }, 250);
  } catch (err) {
    $("message").textContent = err.message;
    $("message").classList.add("error");
    $("message").hidden = false;
  } finally {
    clearInterval(timer);
    $("progress").hidden = true;
  }
}));

on("results", (e) => {
  const i = e.target.closest(".result")?.dataset.i;
  if (!i) return;
  if (e.target.closest(".remove")) removeResult(Number(i));
  else showResult(st.results[i]);
});
on("output", () => openPreview(st.current));
on("copy_output", () => copyImage(st.current.blob));
on("save_output", () => addToShelf(st.current.blob, uniqueName("generated_", "webp")));
on("use_settings", () => {
  if ($("prompt").readOnly) return; // being upsampled
  for (const id of SETTINGS) $(id).value = st.current.settings[id];
  st.inputs = st.current.inputs.filter((it) => st.shelf.includes(it));
  renderInputs();
  $("restore").hidden = true;
});

// ---- start ----
async function refreshVram() {
  const gib = (bytes) => (bytes / 1024 ** 3).toFixed(2);
  try {
    const { used_bytes, total_bytes } = await json("/vram");
    $("vram").textContent = `VRAM ${gib(used_bytes)} / ${gib(total_bytes)} GiB`;
  } catch {
    $("vram").textContent = "VRAM unavailable";
  }
}

async function init() {
  const data = await json("/models");
  st.defaults = data.defaults;
  st.groups = data.groups;
  $("model").innerHTML = st.groups.map((g) => `<option>${esc(g.name)}</option>`).join("");
  const group = st.groups.find((g) => g.variants.some((v) => v.model === data.active_model));
  if (group) $("model").value = group.name;
  renderVariants(data);
  $("qk_fp8").checked = data.attention_impl === "qk-fp8";
  $("lora_path").value = data.lora?.path || "";
  $("setup").open = !data.active_model;

  renderUpsampler();

  applyServer(data);
  applyDefaults();
  await importFromServer();
}
init().catch((err) => setStatus(err.message, true));
refreshVram();
setInterval(refreshVram, 4000);
