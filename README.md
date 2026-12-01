![](assets/teaser.webp)

# BLIP-3D: Fully Open Recipe and Data for Unified Text-to-3D and Image-to-3D Generation

<a href="paper/BLIP-3D.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b.svg" alt="Paper"></a>
<a href="docs/TRAIN.md"><img src="https://img.shields.io/badge/Docs-Training-blue" alt="Training"></a>
<a href="docs/EVAL.md"><img src="https://img.shields.io/badge/Docs-Evaluation-blue" alt="Evaluation"></a>
<a href="data_toolkit/README.md"><img src="https://img.shields.io/badge/Docs-Data%20Toolkit-blue" alt="Data toolkit"></a>
<a href="LICENSE.txt"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey" alt="License"></a>

Weikai Huang, An Yan, Luyu Yang, Jieyu Zhang, Ziqi Ma, Hongqiao Chen, Jared Darlington, Bohao Chen, Chenhao Zheng,
Letian Zhang, Sijun Li, Georgia Gkioxari, Zhongzheng Ren, Silvio Savarese, Ranjay Krishna, Zeyuan Chen, Ran Xu

<sub>University of Washington · Caltech · UNC-Chapel Hill · Salesforce AI Research</sub>

**BLIP-3D** is a single 3D generative model that turns a **text prompt**, a **single image**, or **two to four
unposed images** into a 3D asset with full PBR materials. It conditions the TRELLIS.2 sparse-structure, shape and
texture flows on a frozen Qwen3-VL-2B and DINOv3 encoder pair through a trained connector. The training recipe and
the code are released here; checkpoints and data follow (see the roadmap).


## ✨ Features

### 1. One Model, Three Kinds of Input
Text-to-3D, image-to-3D and multi-image-to-3D share the same weights and the same sampler. Multi-image input needs
no camera poses.

### 2. Full PBR Assets
Every generation exports a textured mesh with base color, metallic and roughness (`full.glb`), plus the untextured
geometry (`shape.glb`, `shape.obj`).

### 3. Open Recipe
The three training stages (connector warm-up, per-flow fine-tuning, unified model) are released as configs, with
the data format and the hyperparameters documented in [docs/TRAIN.md](docs/TRAIN.md).

### 4. New Data
BLIP-3D is trained on 1.92M assets, including two new collections: **BLIP3D-Real** (646K real assets with
multi-granularity captions and per-part material descriptions) and **BLIP3D-Synthetic** (482K synthetic assets for
concepts that real collections lack).


## 🗺️ Roadmap

- [x] Paper
- [x] Inference code (text, single image, multi-image)
- [x] Training code and configs
- [x] Benchmark runner
- [x] Data toolkit: conversion, quality filtering, captioning, synthetic data ([data_toolkit/](data_toolkit/README.md))
- [x] Throughput tooling ([docs/PERFORMANCE.md](docs/PERFORMANCE.md))
- [ ] Pretrained checkpoints
- [ ] BLIP3D-Real and BLIP3D-Synthetic data
- [ ] blip3d-test200 benchmark and scoring code
- [ ] Gradio demo


## 🛠️ Installation

### Prerequisites
- **System**: The code is tested on **Linux** only.
- **Hardware**: An NVIDIA GPU. The code has been run on NVIDIA H200 GPUs.
- **Software**:
  - The [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive) 12.4 is needed to compile the extensions.
  - [Conda](https://docs.anaconda.com/miniconda/install/#quick-command-line-install) is recommended for managing dependencies.
  - Python 3.10.

### Installation Steps
1. Clone the repo. TRELLIS.2 is a submodule under `third_party/`:
    ```sh
    git clone --recursive https://github.com/weikaih04/BLIP-3D.git
    cd BLIP-3D
    ```

2. Create the environment and install the core dependencies (pinned in `requirements.txt`):
    ```sh
    conda create -n blip3d python=3.10 && conda activate blip3d
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    pip install -e .
    ```

3. Install the compiled extensions, built against torch 2.6 / CUDA 12.4 as in TRELLIS.2. Its
   [setup script](third_party/TRELLIS.2/setup.sh) installs most of them:
    - `flash-attn` 2.7.3 (training additionally uses FlashAttention-3 from its `hopper/` directory)
    - `flex_gemm`, `cumesh`, `spconv-cu124`, `nvdiffrast`
    - `o_voxel`: `pip install -e third_party/TRELLIS.2/o-voxel`

4. Tell the code where things live. Package code contains no absolute paths; everything is read from one file:
    ```sh
    cp configs/paths.example.yaml configs/paths.yaml
    ```
    | Key | What it points to |
    | :--- | :--- |
    | `hf_cache` | `HF_HOME` holding the pinned Qwen3-VL-2B and DINOv3 snapshots |
    | `trellis2_ckpt` | the released [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) (decoders, flow initialisation) |
    | `ss_decoder` | the TRELLIS (v1) sparse-structure decoder |
    | `runs` | training outputs; relative checkpoint paths resolve here |
    | `data_root`, `manifests` | training data and manifests (training only) |
    | `uni3d_ckpt`, `voxel_table` | ROAD teacher and voxel-balance table (training only) |


## 📦 Pretrained Weights

Checkpoints are not released yet. This table will be filled in when they are.

| Model | Input | Flows | Link |
| :--- | :--- | :--- | :--- |
| **BLIP-3D** (three flows) | text, image, multi-image | structure 64³ → shape 512³ → material 512³ | coming soon |
| **BLIP-3D-Unified** | text, image, multi-image | one model for all three | coming soon |


## 🚀 Usage

All three kinds of input go through the same script and the same pipeline. `--separate` takes the three flow
checkpoints; `--unified CKPT` runs the single unified model instead.

### 1. Text to 3D

```sh
python tools/infer.py --text "a red wooden chair" --out out/chair --separate SS_CKPT SHAPE_CKPT TEX_CKPT
```

### 2. Image to 3D

```sh
python tools/infer.py --image photo.png --out out/x --separate SS_CKPT SHAPE_CKPT TEX_CKPT
```

The image must be RGBA with the object on a transparent background. Background removal is not built in.

### 3. Multi-Image to 3D

```sh
python tools/infer.py --image a.png b.png c.png --out out/y --separate SS_CKPT SHAPE_CKPT TEX_CKPT
```

Two to four views of the same object, in any order and without camera poses.

### Options

* `--text` / `--image`: the prompt, or one to four RGBA images.
* `--out`: output directory.
* `--separate SS SHAPE TEX` / `--unified CKPT`: which model to run.
* `--mode`: sampler of the unified model, `refine` (default), `joint` or `interleave`.
* `--seed`: sampling seed (default 0).

Sampler settings are chosen from the input type (`blip3d/infer/presets.py`); every stage runs 24 steps:

| Stage | Image input (cfg, guidance interval) | Text input (cfg, guidance interval) |
|---|---|---|
| Sparse structure | 7.5, [0.6, 1.0] | 10.0, [0.6, 1.0] |
| Shape | 7.5, [0.6, 1.0] | 7.5, [0.6, 1.0] |
| Texture | 3.5, [0.9, 1.0] | 7.5, [0.9, 1.0] |

The released TRELLIS.2 settings (`RELEASED_SS`, `RELEASED_SHAPE`, `RELEASED_TEX`, 12 steps) stay in the same file for
reproducing earlier numbers.

Upon execution, the script writes:
 - `full.glb`: the PBR asset (base color, metallic, roughness).
 - `shape.glb`, `shape.obj`: the geometry without material.

### Minimal Example

```python
from blip3d.utils import backend; backend.setup("eval")
from blip3d.infer.pipeline import Pipeline

# 1. Load the pipeline
pipe = Pipeline.separate(ss_ckpt, shape_ckpt, tex_ckpt)        # or Pipeline.unified(ckpt, mode="refine")

# 2. Build the condition: text, one image, or several images
cond = pipe.prep_text("a red wooden chair")
# cond = pipe.prep_render("photo.png")
# cond = pipe.prep_renders(["a.png", "b.png", "c.png"])

# 3. Generate and export
lat = pipe.generate(cond, seed=0)
pipe.export(lat, "out/chair")                                  # full.glb, shape.glb, shape.obj
```


## 🧩 Method

<p align="center"><img src="assets/architecture.jpg" width="70%"></p>

Frozen Qwen3-VL and DINOv3 encoders and a trained connector turn text or one or more images into condition tokens.
Three DiTs read them by cross-attention and denoise structure, geometry and material one after another, and frozen
TRELLIS.2 decoders produce the asset.

## 📊 Results

**Text-to-3D.** Colors, counts, parts and materials land on the intended components (shaded render and normal map, seed 0).

<p align="center"><img src="assets/text_to_3d.jpg" width="100%"></p>

**Image-to-3D.** Per method: normal map, shaded render, base color, metallic, roughness.

<p align="center"><img src="assets/image_to_3d.jpg" width="100%"></p>

**Multi-view.** Four unposed views let the model follow the real back of the object.

<p align="center"><img src="assets/multiview.jpg" width="70%"></p>

Image-to-3D on blip3d-test200 (200 held-out assets, scored against the reference asset):

| Method | CD ↓ | F@0.01 ↑ | F@0.05 ↑ | LPIPS ↓ | PSNR ↑ |
|---|---|---|---|---|---|
| **BLIP-3D** | **.0248** | **.654** | **.960** | **.165** | **16.04** |
| TRELLIS.2 | .0284 | .624 | .948 | .191 | 15.18 |
| Hunyuan3D 2.1 | .0328 | .584 | .931 | .212 | 13.88 |

The full tables, the text-to-3D and multi-view comparisons and the analysis are in the [paper](paper/BLIP-3D.pdf).

## 📚 Data

<p align="center"><img src="assets/data.jpg" width="49%"> <img src="assets/data_gallery.jpg" width="49%"></p>

BLIP-3D is trained on 1.92M assets. Two collections are new: **BLIP3D-Real**, 646K real assets from Sketchfab and
Software Heritage, filtered, cleaned and captioned at several granularities with per-part material descriptions, and
**BLIP3D-Synthetic**, 482K synthetic assets for concepts that real collections lack.

## 🏋️ Training

We provide the full training code and the configs of every stage. The complete reference (hyperparameters, data
format, checkpoint contents) is [docs/TRAIN.md](docs/TRAIN.md).

### 1. Data Preparation

Training reads precomputed TRELLIS.2 latents and conditioning renders, listed in JSONL manifests with one asset per
line (`sha256`, `captions`, `ss_latent_64`, `shape_latent_512`, `pbr_latent_512`, `renders_dir`).

> 📂 The [data toolkit](data_toolkit/README.md) turns a folder of meshes into latents, renders, quality scores,
> captions and the manifest, on one machine or a cluster. The manifest fields and the task mixture
> (`configs/data/*.yaml`) are described in [docs/TRAIN.md](docs/TRAIN.md#data).

### 2. Running Training

Every run is one YAML file in `configs/train/`, launched with `tools/train.py` under `torchrun` on every node:

```sh
torchrun --nnodes 4 --nproc_per_node 8 --node_rank $RANK --master_addr $HOST --master_port 29500 \
    tools/train.py configs/train/s2_ss.yaml
```

* `config`: the training config.
* `--set key.sub=value ...`: override any config field, e.g. `--set compute.per_gpu_bs=4 compute.nodes=2`.
* `--dry-run`: build the model and the data and run no step. Use it to check paths and manifests first.

Training resumes automatically from the latest checkpoint in the output directory. All stages use an effective
batch of 256: `compute.nodes × 8 × compute.per_gpu_bs` must divide 256, and gradient accumulation makes up the rest.

To see where a step spends its time and what each optimisation buys on your hardware, run
`python tools/throughput.py configs/train/s2_shape.yaml`; see [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

### Stage 1: Connector Warm-up

The TRELLIS.2 flows stay frozen and only the connector is trained, once per flow (26k steps, LR 1e-4):

```sh
torchrun ... tools/train.py configs/train/s1_ss.yaml      # sparse structure
torchrun ... tools/train.py configs/train/s1_shape.yaml   # shape
torchrun ... tools/train.py configs/train/s1_tex.yaml     # material
```

### Stage 2: Full Fine-tuning

Everything is trained, starting from the Stage 1 EMA at 20k steps (106k steps, LR 2e-5):

```sh
torchrun ... tools/train.py configs/train/s2_ss.yaml
torchrun ... tools/train.py configs/train/s2_shape.yaml
torchrun ... tools/train.py configs/train/s2_tex.yaml
```

The sparse-structure flow with the ROAD loss needs about 135 GB per GPU at batch 8, so its config runs at batch 4
on four nodes.

### Stage 3: Unified Model

The three Stage 2 models are joined into one and trained together (32k steps, LR 2e-5):

```sh
torchrun ... tools/train.py configs/train/s3_unify.yaml
```


## 📏 Evaluation

`tools/bench.py` reads a benchmark manifest and writes one asset per case; `tools/readout.py` gives a quick
sparse-structure score for following a training run. Manifest format and all options are in
[docs/EVAL.md](docs/EVAL.md).

```sh
# image-to-3D with the three flows
python tools/bench.py --manifest test200.jsonl --output out/image --mode image --separate SS_CKPT SHAPE_CKPT TEX_CKPT

# text-to-3D with the unified model
python tools/bench.py --manifest test200.jsonl --output out/text --mode text --unified UNIFIED_CKPT

# sparse-structure readout of a checkpoint
python tools/readout.py SS_CKPT --n 24 --out readout.json
```

The scoring code behind the tables in the paper is not in this repository yet (see the roadmap).


## 🗂️ Repository Layout

```
blip3d/cond     Qwen3-VL + DINOv3 encoder, preprocessing, position / segment / view codes, connector, CFG assembly
blip3d/models   TRELLIS.2 flows and decoders, Blip3DTower, the unified model, ROAD
blip3d/losses   flow matching per tower, ROAD, the unified-model loss
blip3d/data     manifests, latents, tasks (text / single image / multi image), mixture, voxel balance, collate
blip3d/train    trainer (HF Trainer + DeepSpeed ZeRO-1), EMA, callbacks, configs, model builders
blip3d/infer    sampler presets, cascade and unified samplers, export, Pipeline
configs/        train/ · data/ · model/ · deepspeed/ · infer/ · paths.example.yaml
tools/          train.py · infer.py · bench.py · readout.py · throughput.py
data_toolkit/   meshes -> latents, renders, scores, captions, manifest; synthetic data
docs/           TRAIN.md · EVAL.md · PERFORMANCE.md
paper/          the paper
assets/         figures used on this page
```

## ⚖️ License

BLIP-3D project code is released under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](LICENSE.txt). The pinned TRELLIS.2 submodule and
vendored ROAD/Uni3D code retain their own licenses and notices; see [Third-Party Notices](THIRD_PARTY_NOTICES.md).
External encoder and teacher weights are obtained from their original providers.


## 📜 Citation

```bibtex
@article{huang2026blip3d,
  title  = {BLIP-3D: Fully Open Recipe and Data for Unified Text-to-3D and Image-to-3D Generation},
  author = {Huang, Weikai and Yan, An and Yang, Luyu and Zhang, Jieyu and Ma, Ziqi and Chen, Hongqiao and
            Darlington, Jared and Chen, Bohao and Zheng, Chenhao and Zhang, Letian and Li, Sijun and
            Gkioxari, Georgia and Ren, Zhongzheng and Savarese, Silvio and Krishna, Ranjay and Chen, Zeyuan and Xu, Ran},
  year   = {2026}
}
```
