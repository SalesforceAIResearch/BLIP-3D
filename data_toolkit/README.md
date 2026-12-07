# BLIP-3D data toolkit

Turns a folder of 3D assets into BLIP-3D training data: TRELLIS.2 latents, conditioning renders, quality scores,
captions and a training manifest. It is the pipeline that built BLIP3D-Real, with the fixes we made along the way
switched on by default.

```
 meshes (glb, fbx, obj, blend, ...)
    │
    ├─ voxelize (CPU) ──► encode (GPU) ──► ss / shape / PBR latents
    ├─ render (CPU or GPU) ──────────────► 16 conditioning views per asset
    │
    └─ on the renders:  aesthetic · judge · caption_holistic · caption_texture · consistency   (GPU)
                                   │
                          collect ─► select ─► manifest ─► tools/train.py
```

## One machine or a cluster: the same commands

Every stage is a queue of chunk files under `DATA/_queue/STAGE/`. A worker claims a chunk by renaming it, works on
it in node-local scratch, and publishes the result. Nothing else coordinates the workers, so:

* **one machine**: `python -m data_toolkit run STAGE --root DATA --workers N`
* **a cluster**: run that same command on every node (or `sbatch --array` the template in `slurm/worker.sbatch`).
  The only requirement is that all nodes see `DATA`.

Workers can be added, killed or preempted at any time. A chunk held by a dead worker goes back to the queue after
`B3D_STALE_S` seconds (default 3600); a live worker keeps its claim fresh. Every stage skips work that is already on
disk, so re-running any command is safe.

## Quick start

```sh
# 0. put the meshes under DATA/raw/ and index them (sha256 of the file is the asset id; duplicates collapse)
python -m data_toolkit index --root DATA

# 1. conversion
python -m data_toolkit seed voxelize --root DATA
python -m data_toolkit seed render   --root DATA
python -m data_toolkit run voxelize --root DATA --workers 48                    # CPU
python -m data_toolkit run render   --root DATA --workers 12                    # CPU, 4 threads each
python -m data_toolkit run encode   --root DATA --workers 8 --gpus 0,1,2,3,4,5,6,7

# 2. scoring and captions (after the renders exist)
for s in aesthetic judge caption_holistic caption_texture consistency; do
    python -m data_toolkit seed $s --root DATA
    python -m data_toolkit run  $s --root DATA --workers 8 --gpus 0,1,2,3,4,5,6,7
done

# 3. selection and manifest
python -m data_toolkit collect  --root DATA
python -m data_toolkit select   --root DATA --out DATA/keep.txt
python -m data_toolkit manifest --root DATA --out DATA/train.jsonl --only DATA/keep.txt

python -m data_toolkit status --root DATA          # queue / claimed / done / failed per stage
python -m data_toolkit retry voxelize --root DATA  # failed chunks back to the queue
```

`voxelize` feeds `encode`: start the encoders at the same time, they wait for chunks. Voxelize workers pause when
more than `B3D_ENCODE_BACKLOG` (400) chunks of staged voxels are waiting, so the staging area stays bounded.

## What each stage writes

| Stage | Hardware | Output under `DATA/` |
|---|---|---|
| `voxelize` | CPU, 1 core per worker | `_voxel_staging/<chunk>/` (consumed and deleted by `encode`) |
| `encode` | 1 GPU per worker | `shape_latents/shape_enc_next_dc_f16c32_fp16_{512,1024}/<sha>.npz` (`coords` N×3 uint8, `feats` N×32), `pbr_latents/tex_enc_next_dc_f16c32_fp16_512/<sha>.npz` (same coords), `ss_latents/ss_enc_conv3d_16l8_fp16_64/<sha>.npz` (`z` 8×16³) |
| `render` | CPU (default) or GPU | `renders_cond/<sha>/{000..015}.webp`, `transforms.json` |
| `aesthetic` | 1 GPU | LAION aesthetic score of view 000 |
| `judge` | 1 GPU (vLLM) | six 1-10 scores, validity, style, issues, recommendation |
| `caption_holistic`, `caption_texture` | 1 GPU (vLLM) | what it is and looks like; per-part materials |
| `consistency` | 1 GPU | does the render show the material stored in the PBR latent |
| `collect` | CPU | `scores.jsonl`, `captions.jsonl` (four tiers: long, medium, short, long + texture) |
| `select` | CPU | the list of assets that pass the BLIP-3D filter |
| `manifest` | CPU | the JSONL that `tools/train.py` reads ([docs/TRAIN.md](../docs/TRAIN.md)) |

The selection used for BLIP-3D: LAION aesthetic ≥ 4.5, the judge answers `recommended: yes` and
`validity: single_object`, and the consistency verdict is not `BUG`, `BUG_partial`, `REVERSE` or `MISMATCH`.
The prompts are in [`stages/prompts.py`](stages/prompts.py), word for word as used.

## What differs from the stock TRELLIS.2 toolkit

Conversion calls the TRELLIS.2 data toolkit in `third_party/TRELLIS.2/data_toolkit` (with `third_party/patches/trellis2-blip3d.patch` applied, see `tools/setup_third_party.sh`). On top of upstream:

| Problem | Effect on the data | Fix |
|---|---|---|
| Blender kept render data across the assets of one process (`use_persistent_data`) | later assets were rendered with an earlier asset's texture: 25 of 43 in a controlled chunk, 30–45% of two of our collections | off in `blender/batch_cond.py`; `consistency` flags the pairs that remain |
| Render and material dump disagree (materials lost on one side) | grey input with a colourful target, or the reverse; the model learns to ignore its input | `consistency` verdicts, dropped by `select` |
| Flat base-colour factors were stored as if they were sRGB | flat-coloured assets came out darker and more saturated than their render | `PBR_SRGB_FIX` in `voxelize_pbr.py`, on by default. Never mix fixed and unfixed files in one `pbr_voxels_*` directory |
| Missing texture paths | untextured dumps and renders | textures are re-linked before dumping and rendering |
| Blender 4.5 renamed the OBJ/STL/PLY importers | every such asset crashed | importer names updated |
| One degenerate mesh hangs a C call forever | a whole shard stalls | hard per-asset time limit (`TRELLIS_DUAL_GRID_TIMEOUT`, `TRELLIS_VOXELIZE_TIMEOUT`) |
| One degenerate asset kills the CUDA context | the rest of the encode job is lost | encoders run in subprocess batches (`B3D_ENCODE_BATCH`, 50; use 5 for very dirty sources) |
| Several workers install Blender at once on first use | workers see a half-extracted Blender and dump nothing | one locked install per machine |
| 32-sample renders | slow | 16 samples with denoising, about 1.7× faster (`COND_SAMPLES`) |
| `o_voxel` imports a GPU library | voxelization could not run on CPU-only nodes | `env/cpu_shim` (a no-op when a GPU is present) |

## Settings

All settings are environment variables; none is required on a machine where `blender` is on the `PATH`.

| Variable | Default | |
|---|---|---|
| `B3D_SCRATCH` | `/dev/shm` | node-local scratch for the chunk in progress |
| `B3D_STALE_S` | 3600 | seconds before an untouched claim is requeued |
| `B3D_BLENDER_RENDER` | `blender` | Blender for conditioning renders. **Use 3.0.1**: 3.6 and 4.5 reload the denoiser on every frame and are about 2× slower |
| `B3D_BLENDER_DUMP` | downloaded | directory of Blender 4.5.1, used by the mesh and PBR dumps |
| `B3D_BLENDER_LIBS` | unset | extra `LD_LIBRARY_PATH` for Blender on headless nodes. Without the X11/GL libraries Blender fails silently: the dump "succeeds" and writes nothing |
| `B3D_BLENDER_THREADS` | 4 | threads per render worker; workers × threads ≈ cores. Do not use 1 |
| `B3D_DUMP_WORKERS` | 4 | parallel Blender dumps inside one voxelize worker |
| `B3D_SHAPE_RES` | `512,1024` | shape voxel resolutions; `512` halves the voxelize and encode cost |
| `COND_SAMPLES`, `COND_VIEWS`, `COND_RESOLUTION`, `CYCLES_DEVICE` | 16, 16, 1024, `CPU` | render settings |
| `B3D_ENCODE_BATCH`, `B3D_ENCODE_TIMEOUT` | 50, 600 | assets and seconds per encoder subprocess |
| `B3D_AESTHETIC_HEAD` | required for `aesthetic` | path to LAION's `sac+logos+ava1-l14-linearMSE.pth` |
| `B3D_VLM_MODEL` | `Qwen/Qwen3.6-27B` | model of the judge and the captioners |
| `B3D_TRELLIS2_CKPT` | `microsoft/TRELLIS.2-4B` | decoders used by `consistency` |

## What has been run in this layout

The code is a reorganisation of the scripts that built the data. In this layout:

| Stage | Status |
|---|---|
| `index`, `seed`, `run`, `retry`, `status`, `collect`, `select`, `manifest` | run end to end |
| `voxelize` → `encode` | run end to end; latents match the production latents of the same assets (same coordinates, mean feature difference of about 0.1% or less) |
| `render`, `aesthetic`, `consistency` | run end to end |
| `judge`, `caption_holistic`, `caption_texture` | ported from the production runner with the same prompts and sampling; not yet re-run in this layout |
| `synth_gen`, `synth_qc`, `synth_recon` | ported from the production worker; not yet re-run in this layout |

## Synthetic data

BLIP3D-Synthetic is built by three more stages on the same queues: text → image (`synth_gen`), a VLM gate
(`synth_qc`), image → TRELLIS.2 latents (`synth_recon`). Each stage feeds the next, so all three run at once.

```sh
# prompts.jsonl: {"concept": "teapot", "prompt": "a blue ceramic teapot ...", "gen_model": "zimage", "vi": 0}
python -m data_toolkit synth-seed --root SYNTH --prompts prompts.jsonl
python -m data_toolkit run synth_gen   --root SYNTH --workers 2 --gpus 0,1
python -m data_toolkit run synth_qc    --root SYNTH --workers 1 --gpus 2
python -m data_toolkit run synth_recon --root SYNTH --workers 4 --gpus 3,4,5,6
```

Outputs: `SYNTH/gen/<uid>.webp` (the image, kept as the image half of the pair) and
`SYNTH/latent/<uid>/{ss,shape,tex}.npz`, in the format of the real-asset latents. `vi` is the generation seed, so any
image can be regenerated exactly from its row. About half of the generated images pass the gate. In production one
node ran 3 generation workers, 1 gate and 4 reconstruction workers.

## Numbers from the production run

Measured while building BLIP3D-Real on 192-core CPU nodes and 8×H200 GPU nodes:

* voxelize: 110–160 workers per CPU node, one core each
* render: 48 workers × 4 threads per node; a 25-asset chunk takes about 45 minutes
* judge: 0.72 s per asset per GPU (4 views at 1024 px)
* consistency: about 5.7 assets per second per GPU

## Things that will bite

* Start many vLLM workers with a gap (`run --stagger 120`): eight cold starts at once on shared storage can hang.
* A killed vLLM worker can leave an engine process holding GPU memory; check `nvidia-smi` before restarting.
* After re-rendering an asset, redo its scores and captions: they describe the old render.
* View 000 looks at the asset from below. The captioners and the judge use views spread around the sphere for
  that reason; the aesthetic score uses 000 only because that is what the 4.5 threshold was calibrated on.
