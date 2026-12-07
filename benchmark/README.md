# BLIP-3D benchmark: scoring code

This folder scores image-to-3D models on the BLIP-3D reference benchmark. It is the code
behind the image-to-3D tables of the BLIP-3D paper (Table "Image-to-3D against the reference
asset" and the supplementary "Reference-free shape alignment" table).

## The benchmark

* **blip3d-test200**: the official test set. It has 200 held-out SketchfabV1 assets, chosen
  for quality and diversity (20 per category at most). They have no SHA-256 overlap and no exact
  geometry overlap with any BLIP-3D training manifest, and their sparse-structure latent cosine
  is below 0.95 to every training asset. Each input render was checked against the asset's own
  texture. All 200 cases ship in full.
* **blip3d-val200**: a disjoint set of 200 SketchfabV1 assets, built the same way (same
  builder, "val" side). The paper uses it only as the development set for ablations. It is
  scored with the same protocol (`--split val200`).

**Ground truth.** The references are the assets' TRELLIS.2 latents, decoded:

* `gt_shape.obj`: `shape_latent_512` decoded to the decoder-native mesh, **without** GLB
  remeshing. This is the geometry reference. It is in the TRELLIS.2 decoder frame (Z-up).
* `gt_reconstruction.glb`: `pbr_latent_512` decoded on the same latent geometry and exported
  as glTF (Y-up). This is the appearance reference. For 13 test200 assets the PBR latent is the
  flat-colour-fixed version (linear to sRGB); the released GLBs already contain the fix.

These references are decoded latents, not the original source meshes.

### Data

The data is on the HF dataset `weikaih/BLIP-3D-data` under `benchmark/<split>/`:

```
benchmark/test200/cases.jsonl   case list with prompts
benchmark/test200/<case_id>/
    input.webp              input image (the conditioning render; input.png / input.jpg also accepted)
    prompt.txt              text prompt (text-to-3D track; not used by this code)
    gt_shape.obj            geometry reference
    gt_reconstruction.glb   appearance reference
```

The case order and IDs are in `configs/test200_cases.jsonl` and `configs/val200_cases.jsonl`
(`case_id`, `asset_id = "skf-<sha256>"`, `sha256`, `input_view_index`).

**Missing data.** A case whose input image or GT file is missing is skipped. Skipped cases are
listed in `RESULTS/manifest.jsonl.report.json`. A case where any model lacks an output is
dropped for **all** models, so every metric stays a paired comparison. Pass `--strict` to
abort instead. Numbers on a reduced set are not comparable with the paper's.

## What each model must produce

For every case, `<model_dir>/<case_id>/` must contain:

| file | used by | content and frame |
|---|---|---|
| `shape.obj` (or `.ply`/`.glb`) | Shape-GT, HY3D shape | Geometry-stage mesh, before any texture-stage remeshing or simplification. Either **`zup`**: the TRELLIS.2 decoder-native frame, the same frame as `gt_shape.obj` (BLIP-3D, TRELLIS.2). Or **`yup`**: a glTF-style Y-up frame (Hunyuan3D 2.1). Declare it as `--model NAME=DIR:zup` or `:yup`; the default is `zup`. |
| `full.glb` (or `full.obj`) | HY3D full, TRELLIS.2-E2E | Final delivered textured asset, glTF Y-up. Use PBR materials (base colour, and optionally metallic-roughness). For OBJ, `full_metallic.jpg` / `full_roughness.jpg` next to the OBJ are read as PBR maps. |
| `texture_gt_shape.glb` (or `.obj`) | Texture-GT | The model's texture **on the reference geometry**. Mesh-input texturing methods texture `gt_texture_geometry.obj` (see below). Latent-conditioned methods texture the GT shape latent of the same asset. The output must be in the same frame and scale as `gt_texture_geometry.obj`; no adapter is applied. |

`gt_texture_geometry.obj` is the geometry-only OBJ extracted from `gt_reconstruction.glb`. It
has the same vertices and faces and drops the material. Create it before generating
texture-on-reference outputs:

```bash
python scripts/build_manifest.py --split test200 --data-root DATA/benchmark/test200 \
    --derived-dir work/gt_derived --output work/manifest.jsonl
# -> work/gt_derived/<case_id>/gt_texture_geometry.obj
```

### Coordinate conventions

These adapters are fixed per model. There is no per-case or score-maximizing alignment,
except the shared yaw search in Shape-GT described below.

* **Shape-GT.** The reference is Z-up. A `zup` shape gets the identity adapter. A `yup` shape
  gets `Rz(+90) @ Rx(+90)` = `[[0,0,1],[1,0,0],[0,1,0]]`: Rx(+90) stands a Y-up mesh up, and
  Rz(+90) only shifts where the yaw search starts. Every model then gets the same alignment:
  * centroid and isotropic-scale initialisation;
  * a search over 24 yaws (15° steps) about the vertical axis, each with a short coarse ICP on
    10k points, keeping the lowest Chamfer;
  * a 4-stage rigid point-to-point ICP.

  The yaw search is needed because a reference's facing direction is an authoring choice that
  no method can infer from the image. There is no tilt or reflection search.
* **HY3D shape track.** The released scorer expects Y-up points. `zup` shapes get the fixed
  "x-minus-90" adapter `[x, y, z] -> [x, z, -y]`, which is the TRELLIS.2 GLB-export
  convention. `yup` shapes are used as they are.
* **HY3D full track and TRELLIS.2-E2E.** `full.glb` is glTF Y-up for every model; no adapter.
* **Texture-GT.** No adapter; see the table above. A silhouette gate enforces the frame
  (next section).

## Metrics

| family | metrics | n (test200) |
|---|---|---|
| (a) **Shape-GT v3**, geometry vs `gt_shape.obj` | Chamfer-L1 (CD), F-score at 0.01/0.02/0.05/0.1, normal consistency (NC), HD95 | 200 |
| (b) **Texture-GT**, material on reference geometry vs `gt_reconstruction.glb` | LPIPS and CLIP-I (paired; LumiTex released code), masked PSNR/SSIM (paired), and FID, CLIP-FID, CMMD (computed once over the whole set) | 199 |
| (c) **HY3D-Bench E2E**, reference-free image-shape alignment | ULIP-2 and Uni3D similarity between the input image and 8,192 FPS surface points (XYZ only) of `shape.obj` and of `full.glb` | 200 |
| (d) **TRELLIS.2-protocol E2E**, reference-free | CLIP and CLIP-N (input image vs 4 PBR / normal renders), and ULIP-2-I and Uni3D-I on 10k base-colour-RGB points (colour and gray) | 200 |

**Shape-GT details.**
* 100k area-uniform surface samples per mesh.
* Seeds are derived from `(base_seed, case_id, model_name)`.
* All lengths are in the reference's units after scale alignment.
* Means come with bootstrap 95% intervals (10k resamples).

**Texture-GT details.** GT and prediction are both standardized onto one xatlas UV atlas of
`gt_texture_geometry.obj`, using LumiTex's released 12-view orthographic bake (512 px views,
2048 px atlas, metrics at 1024 px).
* A case is scored only if **every** model's render silhouette matches the canonical one
  (IoU ≥ 0.9 in all 12 views).
* A case that fails for any model is dropped for all models. In the paper run, TRELLIS.2 failed
  on one test200 case (IoU 0.8953), hence n = 199.
* The dropped cases and their reasons are in `RESULTS/texture_gt/gate_report.json`.

(d) is a reimplementation of the TRELLIS.2 paper's supplementary D.1.2 protocol. TRELLIS.2 did
not release that script, the CLIP checkpoint or the lighting, so these numbers are comparable
only between runs of this code.

## Install

```bash
bash setup.sh              # third_party/ at pinned upstream commits + patches, envs, checkpoints
```

`setup.sh` does four things:

* Clones every scorer from its original repository at the commit used for the paper:
  HY3D-Bench, LumiTex, ULIP, Uni3D, cmmd-pytorch, KNN_CUDA, Pointnet2_PyTorch, TRELLIS.2.
* Applies the small compatibility patches in `patches/`.
* Builds the CUDA extensions.
* Downloads the six scorer checkpoints from their original public hosts, checking their
  SHA-256.

Texture-metric weights (LPIPS-Alex, CLIP ViT-B/32, Inception, CLIP ViT-L/14-336 for CMMD) are
pre-fetched into the usual torch and HF caches. There are two envs:

* `blip3d-bench`: all scoring.
* `blip3d-bench-trellis2`: only for rendering the TRELLIS.2-E2E track with the TRELLIS.2 PBR
  renderer.

Requirements: Linux, NVIDIA GPU, CUDA 12.x toolkit, conda. open3d needs the system libraries
`libegl1 libgl1 libgomp1 libusb-1.0-0` (e.g. `apt-get install libegl1 libgl1 libgomp1 libusb-1.0-0`).

## Run

```bash
bash score_test200.sh \
    --data   /path/BLIP-3D-data/benchmark/test200 \
    --results runs/test200 \
    --model mymodel=/path/outputs/mymodel:zup \
    --model trellis2=/path/outputs/trellis2 \
    --model hunyuan3d21=/path/outputs/hunyuan3d21:yup \
    --gpus 0,1,2,3 \
    --python  "$(conda run -n blip3d-bench which python)" \
    --trellis2-python "$(conda run -n blip3d-bench-trellis2 which python)"
```

Options:

* `--split val200` scores the dev set.
* `--stages manifest,shape,texture,hy3d,trellis2,summary` runs a subset of stages.
* `--cpu-workers N` sets the Shape-GT and texture-preparation processes.
* `--reference NAME` adds paired Wilcoxon p-values to the summary.

All paths can also come from env vars: `BENCH_PY`, `TRELLIS2_PY`, `BENCH_THIRD_PARTY`,
`BENCH_CHECKPOINTS`, `CPU_WORKERS`. Logs go to `RESULTS/logs/`.

To reproduce the paper numbers exactly, use the paper's model names: `sepC` (BLIP-3D),
`trellis2` (TRELLIS.2-4B) and `hunyuan3d21` (Hunyuan3D 2.1). The name seeds the Shape-GT point
sampling and the TRELLIS.2-E2E SSAO noise. Any other name gives a statistically equivalent
draw, not a byte-identical one.

## Outputs

```
RESULTS/
  manifest.jsonl (+ .report.json)    cases scored, skipped cases with reasons
  configs/                           per-run Shape-GT/Texture-GT configs, x_minus_90_models.txt
  shape_gt/metrics.json              {protocol, summary[model][metric] = {mean, median, bootstrap95}, detail[model][case]}
  shape_gt/validation.json
  texture_gt/metrics.json            {protocol, summary[model] = {count, lumitex_release{CLIP-I,LPIPS}{mean,median},
                                      masked_diagnostics{PSNR,SSIM,valid_fraction}}, dataset_level[model]{FID,CLIP-FID,CMMD}, detail}
  texture_gt/gate_report.json, manifest_gated.jsonl, validation.json
  e2e_hy3d_shape/<model>_metrics.json  {<sha256>: {ulip_score, uni3d_score}, ..., average: {...}}
  e2e_hy3d_full/<model>_metrics.json
  e2e_trellis2/metrics.json          {protocol, summary[model]{clip, clip_n, ulip2_i_color, ulip2_i_gray, uni3d_i_color, uni3d_i_gray, n}, cases}
  summary.md (+ .json)               the tables below
```

`summarize.py --results RESULTS [--models a,b] [--reference m]` rebuilds `summary.md` at any
time.

## Paper reference numbers (test200)

(a) Geometry (n = 200), (b) material on reference geometry (n = 199):

| Model | CD↓ | F@0.01↑ | F@0.05↑ | NC↑ | HD95↓ | LPIPS↓ | CLIP-I↑ | PSNR↑ | SSIM↑ | FID↓ | CLIP-FID↓ | CMMD↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BLIP-3D (`sepC`) | .0248 | .654 | .960 | .746 | .0395 | .165 | .957 | 16.04 | .569 | 81.8 | 4.08 | .022 |
| TRELLIS.2 | .0284 | .624 | .948 | .732 | .0466 | .191 | .948 | 15.18 | .524 | 90.0 | 4.38 | .041 |
| Hunyuan3D 2.1 | .0328 | .584 | .931 | .752 | .0540 | .212 | .949 | 13.88 | .463 | 93.8 | 4.60 | .049 |

(c) Reference-free HY3D-Bench alignment (n = 200):

| Model | Shape ULIP-2 | Shape Uni3D | Full ULIP-2 | Full Uni3D |
|---|---|---|---|---|
| BLIP-3D (`sepC`) | .176 | .367 | .173 | .355 |
| TRELLIS.2 | .175 | .368 | .172 | .355 |
| Hunyuan3D 2.1 | .169 | .366 | .169 | .365 |

The released GT files were re-decoded with the released code. They are deterministic, but their meshes
differ from the internal GT used for the paper by 0.01–0.3% in vertex/face count (CUDA-extension build
differences), so re-scoring gives numbers close to, not byte-identical with, the tables above.

## Licences

`setup.sh` checks out the third-party scorers (HY3D-Bench, LumiTex, ULIP, Uni3D, cmmd-pytorch,
KNN_CUDA, Pointnet2_PyTorch, TRELLIS.2) from their original repositories. Each keeps its own
licence; see `third_party/<repo>/LICENSE*`. The checkpoints are downloaded from, and licensed by,
their original publishers.
