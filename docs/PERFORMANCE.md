# Training throughput

What the training code does to keep the GPUs busy, how to switch each piece, and how to measure it on your hardware.

## Measure first

```bash
python tools/throughput.py configs/train/s2_shape.yaml --steps 40
```

runs forward and backward on real batches on one GPU, without an optimizer step or a checkpoint, and prints

```
[throughput] blip3d-v12-s2-shape | bs 8 | attn flash_attn_3 | fused True | prefetch True | NVIDIA H200
  step   ... ms   = fetch (data + unhidden cond encode) ... ms + model ... ms
  ... samples/s   ...k tokens/s   (... tokens/sample)
  peak memory ... GB
  model FLOP/s ... TFLOP/s   MFU ...% of 989
```

Each optimisation below has a switch, so its effect is one extra run:

| Run | What it isolates |
|---|---|
| `--attn flash_attn` | FlashAttention-3 against FlashAttention-2 |
| `--no-fused` | the fused norm-modulate / gate-residual kernels |
| `--no-prefetch` | hiding the condition encode behind the previous step |
| `--set compute.per_gpu_bs=4` | batch size (memory against tokens per step) |

MFU is model FLOPs per second over the GPU's peak (`--peak-tflops`, default 989 for H100/H200 in bf16). FLOPs are
counted analytically for the flow, as 3 × forward: linear layers on every token, plus self-attention (quadratic in
the tokens of a sample) and cross-attention to the condition. Gradient-checkpoint recomputation is not counted. Use it
to compare settings of one config; it is not a hardware benchmark. Sparse-latent batches vary a lot in token count, so
compare runs with the same `--steps` and seed.

The tool measures one GPU. What only exists in a multi-GPU run (gradient all-reduce, ranks waiting for each other)
shows up as the gap between `samples/s × GPUs` and the rate the trainer logs.

## What is in the code

| Optimisation | Where | What it removes |
|---|---|---|
| FlashAttention-3, variable-length | `blip3d/utils/backend.py` (`ATTN_BACKEND=flash_attn_3` for training) | padding: sparse latents of different sizes are attended as one packed sequence |
| Fused norm-modulate and gate-residual kernels; fp32 segment-sum broadcast | `third_party/TRELLIS.2` (`FUSED_MODULATE=1`) | several elementwise passes over the token array per block, with identical results |
| Condition encoded one batch ahead | `blip3d/train/prefetch.py` | the frozen Qwen3-VL + DINOv3 encode runs on a second CUDA stream while the previous step trains, instead of in front of every step |
| Fused joint attention in the unified model | `blip3d/models/unified/` | the shape and material lanes share one attention call per block |
| Voxel-balanced batches (S3) | `blip3d/data/balance.py`, `voxel_table` in `configs/paths.yaml` | rank skew: each rank regroups its stream so every batch costs about the same, so no rank waits for the slowest one |
| Rank-sharded data without re-sharding | `blip3d/data/dist.py` | accelerate's default loads `world` batches per rank and keeps one |
| `gc.freeze()` after the manifests are loaded | `tools/train.py` | full garbage-collection passes over ~13M manifest objects, each stalling one rank and through it all the others. On the 4-node unified run this took a step from 16.9 s to 8.9 s |
| Elastic gradient checkpointing | `blip3d/models/blip3d.py` (`elastic` in the config) | out-of-memory on the largest sparse batches, without checkpointing every batch |
| bf16 weights with fp32 gradient accumulation, DeepSpeed ZeRO-1 | `configs/deepspeed/` | memory, at full-precision optimizer state |

`torch.compile` is not used: the ROAD loss hooks the sparse-structure flow, and compiling it is not supported.

## Choosing the batch

All stages train at an effective batch of 256. `compute.nodes × 8 × compute.per_gpu_bs` must divide 256; gradient
accumulation makes up the rest, so more nodes or a larger per-GPU batch means fewer accumulation steps, not a
different optimisation problem. The sparse-structure flow with ROAD needs about 135 GB per GPU at batch 8, so its
configs use batch 4. Shape and material flows fit batch 8 on 141 GB GPUs.
