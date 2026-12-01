# Training

Every run is one YAML file in `configs/train/`, launched with `tools/train.py` under `torchrun` on every node.

```bash
torchrun --nnodes 4 --nproc_per_node 8 --node_rank $RANK --master_addr $HOST --master_port 29500 \
    tools/train.py configs/train/s2_ss.yaml
```

- `--set key.sub=value ...` overrides any config field, e.g. `--set compute.per_gpu_bs=4 compute.nodes=2`.
- `--dry-run` builds the model and the data and runs no step. Use it to check paths and manifests first.
- Resume is automatic: the latest `checkpoint-*` in the output directory, or the config's `resume` checkpoint if set.

## Setup

Copy `configs/paths.example.yaml` to `configs/paths.yaml` and fill it in:

| Key | What it points to |
|---|---|
| `data_root` | asset latents and renders referenced by the manifests |
| `manifests` | training manifests (JSONL); `${manifests}` in `configs/data/*.yaml` |
| `runs` | training outputs; relative checkpoint paths in configs resolve here |
| `hf_cache` | `HF_HOME` with the pinned Qwen3-VL-2B and DINOv3 snapshots |
| `trellis2_ckpt` | released TRELLIS.2-4B (flow initialisation and decoders) |
| `ss_decoder` | TRELLIS (v1) sparse-structure decoder |
| `uni3d_ckpt` | ROAD teacher (Uni3D-g), used by the sparse-structure tower |
| `voxel_table` | optional per-asset voxel counts for voxel-balanced batching |

## Stages

The recipe has three stages. The sparse-structure (ss), shape and texture (tex) towers are trained separately in
S1 and S2 and joined in S3. All stages use an effective batch of 256, AdamW (β 0.9 / 0.95, weight decay 0.01),
a warmup-stable-decay schedule with cosine decay, bf16 with fp32 gradient accumulation, and an EMA.

| Stage | Config | Trains | Init | LR | Steps (decay) | Default compute |
|---|---|---|---|---|---|---|
| S1 | `s1_{ss,shape,tex}` | connector only, flow frozen | TRELLIS.2-4B | 1e-4 | 26k (6k) | 2 nodes × 8 GPUs × bs 8 |
| S2 | `s2_{ss,shape,tex}` | everything | S1 EMA at 20k | 2e-5 | 106k (6k) | ss: 4 nodes × bs 4; shape, tex: 2 nodes × bs 8 |
| S3 | `s3_unify` | unified three-tower model | the three S2 finals (EMA) | 2e-5 | 32k (3k) | 4 nodes × bs 4 |

S2 starts from the S1 checkpoint at 20k, the end of the stable phase, not from the decayed S1 final.
`compute.nodes × 8 × compute.per_gpu_bs` must divide 256; gradient accumulation makes up the rest.
The sparse-structure tower with ROAD needs about 135 GB per GPU at batch 8, so it runs at batch 4.

## Data

`configs/data/*.yaml` defines the task mixture of a tower. Each task has a modality, a sampling weight and a manifest:

| Modality | Condition | Notes |
|---|---|---|
| `t` | caption | caption tier sampled from `[long, medium, short, long+texture]` |
| `i1` | one render | view sampled uniformly from the asset's renders |
| `im` | two to four renders | number of views fixed per batch |

A manifest is a JSONL file with one asset per line:

| Field | Meaning |
|---|---|
| `sha256` | asset id |
| `captions` | list in the tier order above (text tasks) |
| `ss_latent_64` | sparse-structure latent |
| `shape_latent_512`, `pbr_latent_512` | TRELLIS.2 shape and PBR latents |
| `renders_dir` | directory of conditioning renders `000.webp` … (image tasks) |
| `n_views` | number of renders, default 16 |
| `aesthetic_score` | optional; rows below `min_aesthetic` are dropped, rows without a score are kept |
| `n_vox` | optional voxel count |

Latents, renders and the manifest are produced by the [data toolkit](../data_toolkit/README.md). Rows that could only fail at load
time (missing latent, missing renders, over-cap voxel count) are dropped when the manifest is read, and the count is printed.

## Checkpoints

Each `checkpoint-N` holds the DeepSpeed state, `ema.safetensors` with its update count, the gradient-clip state and
`blip3d_config.json` (the full training config and the encoder identities). Inference reads the EMA weights.
Logging goes to Weights & Biases (`report_to` in the config).

To follow a sparse-structure run, `tools/readout.py` scores a checkpoint on held-out assets; see [EVAL.md](EVAL.md).
