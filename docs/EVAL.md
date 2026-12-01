# Evaluation

Two tools ship with the code: a benchmark runner that generates one asset per benchmark case, and a quick
sparse-structure readout for following a training run.

## Benchmark runner

`tools/bench.py` reads a benchmark manifest and writes one directory per case.

```bash
# image-to-3D, three separate towers
python tools/bench.py --manifest test200.jsonl --output out/image --mode image \
    --separate SS_CKPT SHAPE_CKPT TEX_CKPT

# text-to-3D, unified model
python tools/bench.py --manifest test200.jsonl --output out/text --mode text \
    --unified UNIFIED_CKPT --sampler refine
```

| Option | Meaning |
|---|---|
| `--mode image` / `text` | condition on the input render or on the prompt |
| `--separate SS SHAPE TEX` / `--unified CKPT` | which model to run |
| `--sampler refine` / `joint` / `interleave` | unified sampler |
| `--seed` | sampling seed, default 0 |
| `--start-index`, `--count` | slice of the manifest, for running one slice per GPU |

Manifest rows (JSONL):

| Field | Used by | Meaning |
|---|---|---|
| `case_id` | both | name of the output directory |
| `renders_dir`, `input_view_index` | image | the input is `<renders_dir>/<index:03d>.webp` |
| `prompt` | text | the text prompt |
| `sha256` | optional | asset id of the reference |

Output per case: `full.glb` (textured PBR asset), `shape.glb`, `shape.obj` and `status.json` (model, seed, sampler
preset, voxel and face counts, seconds). A case whose sparse structure comes out empty writes `error.json` and no
asset, so it counts as a failure rather than disappearing. The runner is resumable: finished cases are skipped.

## Sparse-structure readout

```bash
python tools/readout.py SS_CKPT --n 24 --out readout.json
```

Reports the 64³ occupancy IoU against the reference structure for image and for text conditioning, and the text
self-consistency (same caption, two seeds), on held-out assets (`<manifests>/val200_capT.jsonl` by default,
`--manifest` to change). It uses the EMA weights; `--raw` reads the raw weights.
