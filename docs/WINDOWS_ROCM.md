# Inference on Windows + AMD ROCm

BLIP-3D inference runs on Windows with an AMD GPU through PyTorch-ROCm, without the CUDA-only extensions
(flash-attn, FlexGEMM, cumesh, nvdiffrast, the compiled `o_voxel`). Training still needs the Linux + CUDA setup.
Tested on the Radeon 8060S integrated GPU (Ryzen AI Max+ 395 "Strix Halo", gfx1151), Windows 11, ROCm 7.2.1.

## Install

```bat
git clone https://github.com/SalesforceAIResearch/BLIP-3D.git && cd BLIP-3D
bash tools/setup_third_party.sh
python -m venv .venv && .venv\Scripts\activate
set B=https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1
pip install %B%/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl %B%/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl ^
    %B%/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl %B%/rocm-7.2.1.tar.gz ^
    "%B%/torch-2.9.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl" "%B%/torchvision-0.24.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl"
pip install -r requirements-windows-rocm.txt
pip install --no-deps -e .
```

Then fill in `configs/paths.yaml` and download the weights as in the main README. Run with `tools/infer.py` as usual.

## What changes

`blip3d.utils.backend.setup()` switches to `blip3d/portable` when `flex_gemm` is not installed (or
`BLIP3D_PORTABLE=1`): PyTorch SDPA attention (a new `sdpa` sparse-attention backend in the TRELLIS.2 patch), unfused
modulation, `TORCHDYNAMO_DISABLE=1`, and plain-PyTorch stand-ins for the sparse convolution, sparse grid sampling and
`o_voxel` voxel hashmap. `tests/test_portable.py` checks them against dense PyTorch references.

Outputs differ from the CUDA path in two ways:

- **GLB export** (`blip3d/portable/glb.py`): decimation with fast-simplification and UV unwrap with xatlas, then the
  PBR volume is sampled per texel. There is no dual-contouring remesh and no `fill_holes` (logged as a warning), so
  `full.glb` can keep small holes the CUDA export would close. `shape.obj` is unaffected.
- **Random numbers**: the HIP generator draws different noise from CUDA for the same seed.

## Performance (Radeon 8060S, single image)

512³ (`--separate ss_ema shape_ema tex_ema`): about 6 minutes end to end, including model loading.

`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` (set by default) routes SDPA to AMD's flash attention; without it, consumer
GPUs fall back to the math kernel and run out of memory at 1024³.
