# Copyright (c) 2026, Salesforce, Inc.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""BLIP-3D demo: image, multi-image or text to a PBR-textured 3D asset.

    python app.py --separate SS_CKPT SHAPE_CKPT TEX_CKPT [--port 7860] [--share]

The result is shown in an interactive <model-viewer> lit by the TRELLIS.2 demo's HDRI environments (forest, sunset,
courtyard; ACES tone mapping, black ground) and offered as a GLB.
"""
from __future__ import annotations

import argparse
import html
import os
import shutil
import tempfile
import threading
import time
import uuid

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import numpy as np
from PIL import Image

from blip3d.utils import backend

backend.setup("eval")

import gradio as gr  # noqa: E402
import torch  # noqa: E402

from blip3d.cond import prep as P  # noqa: E402
from dataclasses import replace  # noqa: E402

from blip3d.infer.cascade import run_cascade  # noqa: E402
from blip3d.infer.export import decode  # noqa: E402
from blip3d.infer.pipeline import Pipeline  # noqa: E402
from blip3d.infer.presets import preset_for  # noqa: E402

MAX_SEED = 2**31 - 1
OUT_ROOT = os.path.join(tempfile.gettempdir(), "blip3d_demo")
EXAMPLE_PROMPTS = [
    "a modern armchair with light oak legs and teal fabric upholstery",
    "a red vintage-style electric guitar with a white pickguard",
    "a small potted succulent in a white ceramic pot",
    "a yellow toy excavator",
    "a brass desk lamp with a green glass shade",
]

PIPE: Pipeline | None = None
# Training renders: 1024 px, object long side ~53% of the frame (val200 median; p10-p90 0.40-0.59).
# Qwen reads the full frame, so the demo matches that framing; DINO alpha-crops either way.
FILL, PREP_SIZE = 0.55, 1024


class Notice(Exception):
    """A message for the user (missing input, model loading), shown as a toast, not as an error on the outputs."""
REMBG = None
LOCK = threading.Lock()


# ── inputs ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _rembg(img: Image.Image) -> Image.Image:
    global REMBG
    if REMBG is None:
        from transformers import AutoModelForImageSegmentation
        REMBG = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).cuda().eval()
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    rgb = img.convert("RGB")
    with torch.no_grad():
        pred = REMBG(tf(rgb).unsqueeze(0).cuda())[-1].sigmoid()[0, 0].cpu()
    mask = transforms.ToPILImage()(pred).resize(rgb.size)
    out = rgb.copy()
    out.putalpha(mask)
    return out


def preprocess(img: Image.Image | None) -> Image.Image | None:
    """RGBA, object centred on a square canvas (the framing of the training renders). Keeps a given alpha."""
    if img is None:
        return None
    if max(img.size) > 1024:
        s = 1024 / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS)
    a = np.array(img.convert("RGBA"))[..., 3]
    img = img.convert("RGBA") if (img.mode == "RGBA" and (a < 255).any()) else _rembg(img)
    a = np.array(img)[..., 3]
    ys, xs = np.nonzero(a > 0.8 * 255)
    if len(xs) == 0:
        raise Notice("No object found in the image.")
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) / FILL)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(img.crop((x0, y0, x1 + 1, y1 + 1)), (side // 2 - (cx - x0), side // 2 - (cy - y0)))
    return canvas.resize((PREP_SIZE, PREP_SIZE), Image.Resampling.LANCZOS)


# ── viewer ──────────────────────────────────────────────────────────────────────────────────────────────────────────
EMPTY_VIEWER = """
<div class="viewer empty"><div class="hint">
  <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.2"
       stroke-linejoin="round"><path d="M12 2 3 7v10l9 5 9-5V7z"/><path d="m3 7 9 5 9-5M12 12v10"/></svg>
  <p>Your 3D asset will appear here</p></div></div>"""


def viewer_html(glb: str) -> str:
    src = "/gradio_api/file=" + html.escape(glb)
    env = lambda k: "/gradio_api/file=" + html.escape(os.path.join(ENV_DIR, f"{k}.hdr"))
    btns = "".join(f'<button class="env-btn{" on" if i == 0 else ""}" onclick="b3dEnv(this, \'{env(k)}\')">{k}</button>'
                   for i, k in enumerate(HDRIS))
    return f"""
<div class="viewer lit">
  <model-viewer src="{src}" camera-controls auto-rotate auto-rotate-delay="1500" rotation-per-second="20deg"
     environment-image="{env(HDRIS[0])}" tone-mapping="aces" exposure="1.0" shadow-intensity="0"
     interaction-prompt="none" camera-orbit="35deg 72deg auto" style="width:100%;height:100%;background:#000">
  </model-viewer>
  <div class="env-row">{btns}</div>
</div>"""


# HDRIs of the TRELLIS.2 demo, converted from EXR to Radiance .hdr (what <model-viewer> reads) at start-up.
HDRIS = ("forest", "sunset", "courtyard")
ENV_DIR = os.path.join(OUT_ROOT, "env")


def _prepare_envs():
    import cv2
    import trellis2
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(trellis2.__file__))), "assets", "hdri")
    os.makedirs(ENV_DIR, exist_ok=True)
    for k in HDRIS:
        cv2.imwrite(os.path.join(ENV_DIR, f"{k}.hdr"), cv2.imread(os.path.join(src, f"{k}.exr"), cv2.IMREAD_UNCHANGED)[..., :3])


# ── generation ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _preset(modality: str, knobs):
    """The default preset of this input type with the user's steps / guidance per stage (intervals stay fixed)."""
    p = preset_for(modality)
    (ss_n, ss_w, sh_n, sh_w, tx_n, tx_w) = knobs
    return replace(p, ss=replace(p.ss, steps=int(ss_n), cfg=float(ss_w)),
                   shape=replace(p.shape, steps=int(sh_n), cfg=float(sh_w)),
                   tex=replace(p.tex, steps=int(tx_n), cfg=float(tx_w)))


def _export(mw, path: str, faces: int, tex: int, remesh: bool) -> str:
    """GLB for the viewer. remesh=True as in the TRELLIS.2 demo: the decoded surface is open in places (~1e5 boundary
    edges after plain decimation, 0 after the dual-contouring remesh), at the price of rounding off the thinnest strands."""
    import o_voxel
    glb = o_voxel.postprocess.to_glb(
        vertices=mw.vertices, faces=mw.faces, attr_volume=mw.attrs, coords=mw.coords, attr_layout=mw.layout,
        voxel_size=mw.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=int(faces),
        texture_size=int(tex), remesh=bool(remesh), remesh_band=1, remesh_project=0, verbose=False)
    glb.export(path, extension_webp=True)
    return path


def _run(prep, seed: int, req: gr.Request | None, knobs=None, export=(500_000, 2048, True)):
    if PIPE is None:
        raise Notice("The model is still loading. Try again in a minute.")
    d = os.path.join(OUT_ROOT, uuid.uuid4().hex[:12])
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    with LOCK:
        if knobs is None:
            lat = PIPE.generate(prep, seed=int(seed))
        else:
            record = PIPE.encoder.encode([prep])[0]
            lat = run_cascade(PIPE.towers, PIPE.dec, PIPE.stats, record, _preset(prep["modality"], knobs), seed=int(seed))
        if lat.coords.shape[0] == 0:
            raise Notice("The model produced an empty structure. Try another seed.")
        mw = decode(PIPE.dec.shape, PIPE.dec.tex, lat)
        glb = _export(mw, os.path.join(d, "asset.glb"), *export)
        n_faces = int(mw.faces.shape[0]); del mw
        torch.cuda.empty_cache()
    secs = time.time() - t0
    status = f"Generated in {secs:.0f} s · seed {int(seed)} · {min(n_faces, int(export[0])):,} faces, {int(export[1])} px textures"
    return viewer_html(glb), gr.update(value=glb, interactive=True), status


def gen_image(img, seed, randomize, request: gr.Request, knobs=None, export=(500_000, 2048, True)):
    if img is None:
        raise Notice("Upload an image first.")
    seed = np.random.randint(0, MAX_SEED) if randomize else seed
    prep = P.prep_render(img, qwen_path=PIPE.qwen)
    return (*_run(prep, seed, request, knobs, export), seed)


def gen_multi(gallery, seed, randomize, request: gr.Request, knobs=None, export=(500_000, 2048, True)):
    imgs = [preprocess(Image.open(g[0] if isinstance(g, (tuple, list)) else g)) for g in (gallery or [])]
    if not 2 <= len(imgs) <= 4:
        raise Notice("Upload two to four views of the same object.")
    seed = np.random.randint(0, MAX_SEED) if randomize else seed
    prep = P.prep_renders(imgs, qwen_path=PIPE.qwen)
    return (*_run(prep, seed, request, knobs, export), seed)


def gen_text(prompt, seed, randomize, request: gr.Request, knobs=None, export=(500_000, 2048, True)):
    if not prompt or not prompt.strip():
        raise Notice("Write a prompt first.")
    seed = np.random.randint(0, MAX_SEED) if randomize else seed
    prep = P.prep_text(prompt.strip(), qwen_path=PIPE.qwen, template=0)
    return (*_run(prep, seed, request, knobs, export), seed)


# ── page ────────────────────────────────────────────────────────────────────────────────────────────────────────────
HEAD = """
<script type="module" src="https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js"></script>
<script>
function b3dEnv(btn, url) {
  const box = btn.closest('.viewer'); box.querySelector('model-viewer').environmentImage = url;
  box.querySelectorAll('.env-btn').forEach(b => b.classList.toggle('on', b === btn));
}
</script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@400;500;600&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
"""

CSS = """
:root { --ink:#16181d; --muted:#6b7080; --line:#e6e7eb; --panel:#ffffff; --ground:#f6f6f4; --accent:#2f5bea; }
.dark { --ink:#eceef2; --muted:#9aa0ad; --line:#2a2d34; --panel:#17191e; --ground:#0f1013; --accent:#7b9bff; }
body, .gradio-container { background: var(--ground) !important; font-family: 'Inter Tight', system-ui, sans-serif !important; }
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; padding: 28px 20px 40px !important; }
footer { display: none !important; }
#hdr { display:flex; align-items:baseline; justify-content:space-between; gap:16px; flex-wrap:wrap;
       padding: 4px 2px 22px; border-bottom: 1px solid var(--line); margin-bottom: 22px; }
#hdr h1 { font-size: 26px; font-weight: 600; letter-spacing: -0.02em; color: var(--ink); margin: 0; }
#hdr p { color: var(--muted); margin: 4px 0 0; font-size: 14.5px; }
#hdr .links a { color: var(--muted); font-size: 13.5px; text-decoration: none; margin-left: 18px; }
#hdr .links a:hover { color: var(--ink); }
.card { background: var(--panel) !important; border: 1px solid var(--line) !important; border-radius: 14px !important;
        padding: 18px !important; box-shadow: none !important; }
#gen { background: var(--ink) !important; color: var(--panel) !important; border: none !important; border-radius: 10px !important;
       font-weight: 600 !important; font-size: 15px !important; height: 46px; }
#gen:hover { opacity: .88; }
.viewer { height: 560px; border-radius: 12px; overflow: hidden;
          background: radial-gradient(120% 90% at 50% 35%, var(--panel) 0%, var(--ground) 100%); }
.viewer.empty { display:flex; align-items:center; justify-content:center; color: var(--muted); }
.viewer .hint { text-align:center; } .viewer .hint p { margin-top: 10px; font-size: 14px; }
#note p { font-size: 12.5px; color: var(--muted); margin: 2px 0 0; }
#status { font-family: 'JetBrains Mono', monospace; font-size: 12.5px; color: var(--muted); min-height: 20px; }
#status textarea, #status input { background: transparent !important; border: none !important; box-shadow:none !important;
       font-family: 'JetBrains Mono', monospace !important; font-size: 12.5px !important; color: var(--muted) !important; padding: 0 !important; }
.tab-nav button { font-weight: 500 !important; }
.viewer.lit { position: relative; background: #000; }
.env-row { position: absolute; left: 0; right: 0; bottom: 14px; display: flex; gap: 8px; justify-content: center; }
.env-btn { font: 500 12.5px 'Inter Tight', sans-serif; text-transform: capitalize; color: #cfd2d8; background: rgba(255,255,255,.08);
           border: 1px solid rgba(255,255,255,.18); border-radius: 999px; padding: 4px 12px; cursor: pointer; }
.env-btn:hover { background: rgba(255,255,255,.16); } .env-btn.on { color: #000; background: #fff; border-color: #fff; }
@media (max-width: 820px) { .viewer { height: 400px; } }
"""


def build(examples_dir: str | None):
    theme = gr.themes.Base(primary_hue="blue", neutral_hue="slate", radius_size="lg",
                           font=[gr.themes.GoogleFont("Inter Tight"), "system-ui", "sans-serif"])
    with gr.Blocks(title="BLIP-3D", theme=theme, css=CSS, head=HEAD, analytics_enabled=False) as demo:
        gr.HTML("""<div id="hdr"><div><h1>BLIP-3D</h1>
          <p>One model for image, multi-image and text to 3D, with PBR materials.</p></div>
          <div class="links"><a href="https://github.com/salesforce" target="_blank">Code</a>
          <a href="#" target="_blank">Paper</a></div></div>""")
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="card"):
                mode = gr.State("image")
                with gr.Tabs() as tabs:
                    with gr.Tab("Image", id="image") as t_img:
                        img = gr.Image(label="Input image", type="pil", image_mode="RGBA", height=320,
                                       sources=["upload", "clipboard"])
                        if examples_dir:
                            ex = sorted(os.path.join(examples_dir, f) for f in os.listdir(examples_dir))[:12]
                            gr.Examples(ex, inputs=[img], examples_per_page=12, label="Examples")
                    with gr.Tab("Multi-view", id="multi") as t_mv:
                        gal = gr.Gallery(label="2 to 4 views, any order, no camera poses", type="filepath",
                                         columns=4, height=320, interactive=True)
                    with gr.Tab("Text", id="text") as t_txt:
                        txt = gr.Textbox(label="Prompt", lines=4, placeholder="Describe one object…")
                        gr.Examples([[p] for p in EXAMPLE_PROMPTS], inputs=[txt], label="Examples")
                with gr.Accordion("Settings", open=False):
                    with gr.Row():
                        seed = gr.Slider(0, MAX_SEED, value=0, step=1, label="Seed")
                        rnd = gr.Checkbox(value=True, label="Random seed")
                    knobs = []
                    for stage, key in (("Structure", "ss"), ("Geometry", "shape"), ("Material", "tex")):
                        d = getattr(preset_for("i1"), key)
                        with gr.Row():
                            knobs.append(gr.Slider(4, 50, value=d.steps, step=1, label=f"{stage} · steps"))
                            knobs.append(gr.Slider(0, 15, value=d.cfg, step=0.5, label=f"{stage} · guidance"))
                    with gr.Row():
                        faces = gr.Slider(100_000, 1_000_000, value=500_000, step=50_000, label="Export · mesh faces")
                        texres = gr.Radio([1024, 2048, 4096], value=2048, label="Export · texture size")
                        remesh = gr.Checkbox(True, label="Remesh (closes holes; off keeps the thinnest parts but leaves holes)")
                    gr.Markdown("Defaults follow the input type. Guidance windows stay fixed.", elem_id="note")
                go = gr.Button("Generate", elem_id="gen")
            with gr.Column(scale=7, elem_classes="card"):
                view = gr.HTML(EMPTY_VIEWER)
                with gr.Row():
                    status = gr.Textbox(show_label=False, interactive=False, elem_id="status", container=False, scale=4)
                    dl = gr.DownloadButton("Download GLB", interactive=False, size="sm", scale=1, variant="secondary")

        def on_upload(i):
            try:
                return preprocess(i)
            except Notice as e:
                gr.Warning(str(e))
                return gr.update()

        img.upload(on_upload, inputs=[img], outputs=[img])
        def defaults(m):
            p = preset_for("t" if m == "text" else "i1")
            return [m] + [v for st in (p.ss, p.shape, p.tex) for v in (st.steps, st.cfg)]

        t_img.select(lambda: defaults("image"), outputs=[mode, *knobs])
        t_mv.select(lambda: defaults("multi"), outputs=[mode, *knobs])
        t_txt.select(lambda: defaults("text"), outputs=[mode, *knobs])

        def dispatch(m, i, g, t, s, r, k1, k2, k3, k4, k5, k6, nf, tr, rm, request: gr.Request):
            kn, ex = (k1, k2, k3, k4, k5, k6), (nf, tr, rm)
            try:
                if PIPE is None:
                    raise Notice("The model is still loading. Try again in a minute.")
                if m == "image":
                    return gen_image(preprocess(i) if i is not None and i.size != (PREP_SIZE, PREP_SIZE) else i, s, r, request, kn, ex)
                if m == "multi":
                    return gen_multi(g, s, r, request, kn, ex)
                return gen_text(t, s, r, request, kn, ex)
            except Notice as e:
                gr.Warning(str(e))
                return gr.update(), gr.update(), str(e), gr.update()

        demo.load(lambda: "Model is loading, about 15 minutes after a restart" if PIPE is None else "Ready",
                  outputs=status)
        go.click(lambda: ("Generating… about a minute", gr.update(interactive=False)), outputs=[status, dl]).then(
            dispatch, inputs=[mode, img, gal, txt, seed, rnd, *knobs, faces, texres, remesh], outputs=[view, dl, status, seed],
            concurrency_limit=1)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--separate", nargs=3, metavar=("SS", "SHAPE", "TEX"), required=True)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--examples", default=None, help="folder of example images")
    a = ap.parse_args()
    global PIPE
    shutil.rmtree(OUT_ROOT, ignore_errors=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    _prepare_envs()
    # Start the server before loading the weights: gradio gives its server thread 5 s to come up, which a process
    # busy loading ~10 GB from a network filesystem can miss.
    demo = build(a.examples).queue(max_size=20)
    demo.launch(server_name="0.0.0.0", server_port=a.port, share=a.share, allowed_paths=[OUT_ROOT] + ([os.path.abspath(a.examples)] if a.examples else []), show_api=False,
                prevent_thread_lock=True)
    PIPE = Pipeline.separate(*a.separate)
    print("MODEL_READY", flush=True)
    demo.block_thread()


if __name__ == "__main__":
    main()
