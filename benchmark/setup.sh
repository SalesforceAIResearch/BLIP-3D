#!/usr/bin/env bash
# Set up the BLIP-3D benchmark scorers.
#
#   bash setup.sh [--env-prefix DIR] [--no-env] [--no-trellis2-env] [--no-checkpoints] [--no-code]
#
# 1. checks out every third-party scorer from its ORIGINAL upstream repository at the exact
#    commit used for the paper, into ./third_party (patches from ./patches are applied);
# 2. creates the scoring env "blip3d-bench" (python 3.11, torch 2.6.0+cu124) and builds the
#    CUDA extensions (LumiTex rasterizer, pointnet2_ops, KNN_CUDA);
# 3. creates a separate TRELLIS.2 env (via TRELLIS.2's own setup.sh), used only to render the
#    TRELLIS.2-protocol E2E track;
# 4. downloads the scorer checkpoints from their original public sources into ./checkpoints and
#    verifies their SHA-256 (they are the exact files used for the paper).
#
# Requires: conda, git, a CUDA 12.x toolkit (nvcc) matching the driver, a C++ compiler, ~40 GB disk.
set -eo pipefail   # no -u: conda activate/deactivate hooks reference unset variables
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TP=${HERE}/third_party
CK=${HERE}/checkpoints
ENV_NAME=blip3d-bench
T2_ENV_NAME=blip3d-bench-trellis2
DO_ENV=1; DO_T2=1; DO_CK=1; DO_CODE=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-env) DO_ENV=0 ;; --no-trellis2-env) DO_T2=0 ;; --no-checkpoints) DO_CK=0 ;; --no-code) DO_CODE=0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac; shift
done
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-"8.0;8.6;8.9;9.0"}

# ------------------------------------------------------------------ 1. upstream code (pinned)
clone() {  # clone DIR URL COMMIT
  local dir=$1 url=$2 commit=$3
  if [[ ! -d "${TP}/${dir}/.git" ]]; then git clone "${url}" "${TP}/${dir}"; fi
  git -C "${TP}/${dir}" fetch --quiet origin "${commit}" 2>/dev/null || git -C "${TP}/${dir}" fetch --quiet origin
  git -C "${TP}/${dir}" checkout --quiet "${commit}"
  git -C "${TP}/${dir}" submodule update --init --recursive --quiet   # e.g. TRELLIS.2 o-voxel needs its pinned eigen
  echo "${dir}: $(git -C "${TP}/${dir}" rev-parse HEAD)"
}
apply_patch() {  # apply_patch DIR PATCH (idempotent)
  if git -C "${TP}/$1" apply --check "${HERE}/patches/$2" 2>/dev/null; then git -C "${TP}/$1" apply "${HERE}/patches/$2"
  elif git -C "${TP}/$1" apply --reverse --check "${HERE}/patches/$2" 2>/dev/null; then echo "$2 already applied"
  else echo "cannot apply $2" >&2; exit 1; fi
}
if (( DO_CODE )); then
  mkdir -p "${TP}"
  clone HY3D-Bench      https://github.com/Tencent-Hunyuan/HY3D-Bench.git    49bbb54cb034a87fec2ea5557799531c7eaca85d
  clone LumiTex         https://github.com/LumiTexPBR/LumiTex.git            bf297538610f77ecd2bf1c5d2f5da9f72f1d1ad1
  clone ULIP            https://github.com/salesforce/ULIP.git               95d480fe2b16c06d0558c60b5cfea981b4cdc8eb
  clone Uni3D           https://github.com/baaivision/Uni3D.git              64e03c3c42c196e8cb5ed03857810af9fc9ac39c
  clone cmmd            https://github.com/sayakpaul/cmmd-pytorch.git        f7673a9f46320ac958878c19f7686e203376ad9d
  clone KNN_CUDA        https://github.com/altaykacan/KNN_CUDA_reborn.git    0018912df598ec41159dbf3bdaab1ed9f703378c
  clone Pointnet2_PyTorch https://github.com/erikwijmans/Pointnet2_PyTorch.git b5ceb6d9ca0467ea34beb81023f96ee82228f626
  clone TRELLIS.2       https://github.com/microsoft/TRELLIS.2.git           5565d240c4a494caaf9ece7a554542b76ffa36d3
  # HY3D-Bench/evaluate/README: "replace string_classes" + "config path" fixes in ULIP
  apply_patch ULIP ULIP.patch
  # keep the caller's TORCH_CUDA_ARCH_LIST instead of the hard-coded pre-Ampere list
  apply_patch Pointnet2_PyTorch Pointnet2_PyTorch.patch
  # HY3D-Bench's wrappers import ULIP / Uni3D from evaluate/ (its README: clone them there)
  ln -sfn ../../ULIP  "${TP}/HY3D-Bench/evaluate/ULIP"
  ln -sfn ../../Uni3D "${TP}/HY3D-Bench/evaluate/Uni3D"
fi

# ------------------------------------------------------------------ 2. scoring env
if (( DO_ENV )); then
  eval "$(conda shell.bash hook)"
  conda env list | grep -q "^${ENV_NAME} " || conda create -y -n "${ENV_NAME}" python=3.11
  conda activate "${ENV_NAME}"
  pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
  pip install -r "${HERE}/requirements.txt"
  # openai/CLIP: the internal env installed it unpinned from git; pinned here to upstream main as of release prep
  pip install "git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
  # LumiTex renderer (Hunyuan3D-2.1 rasterizer + inpaint processor), as in LumiTex/README.md
  (cd "${TP}/LumiTex/Renderer/custom_rasterizer" && pip install --no-build-isolation -e .)
  (cd "${TP}/LumiTex/Renderer/DifferentiableRenderer" && bash compile_mesh_painter.sh)
  # point-cloud ops for ULIP-2 / Uni3D
  pip install --no-build-isolation "${TP}/Pointnet2_PyTorch/pointnet2_ops_lib"
  pip install --no-build-isolation "${TP}/KNN_CUDA"
  conda deactivate
fi

# ------------------------------------------------------------------ 3. TRELLIS.2 env (renderer for the TRELLIS.2-E2E track)
if (( DO_T2 )); then
  eval "$(conda shell.bash hook)"
  if ! conda env list | grep -q "^${T2_ENV_NAME} "; then
    # TRELLIS.2's setup.sh creates/uses an env named "trellis2"; we run it in a fresh env instead.
    conda create -y -n "${T2_ENV_NAME}" python=3.11
  fi
  conda activate "${T2_ENV_NAME}"
  # pin torch first: TRELLIS.2 setup.sh --basic does not, and its unpinned deps would pull a newer CUDA build
  pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
  rm -rf /tmp/extensions   # TRELLIS.2 setup.sh clones its extensions there and fails if they already exist
  (cd "${TP}/TRELLIS.2" && . ./setup.sh --basic --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm)
  pip install fpsample OpenEXR "opencv-python-headless"
  conda deactivate
fi

# ------------------------------------------------------------------ 4. checkpoints (original public sources)
fetch() {  # fetch DEST URL SHA256
  local dest=${CK}/$1 url=$2 sha=$3
  mkdir -p "$(dirname "${dest}")"
  if [[ ! -f "${dest}" ]]; then curl -L --fail -o "${dest}.part" "${url}" && mv "${dest}.part" "${dest}"; fi
  echo "${sha}  ${dest}" | sha256sum -c -
}
if (( DO_CK )); then
  HF=https://huggingface.co
  # HY3D-Bench scorers (URLs from HY3D-Bench/evaluate/README.md)
  fetch hy3dbench/ulip2-pointbert-8k.pt \
    "${HF}/datasets/SFXX/ulip/resolve/main/ULIP-2/pretrained_models/ULIP-2-PointBERT-8k-xyz-pc-slip_vit_b-objaverse-pretrained.pt" \
    cfc38991c6727a3eac0f96ee06982247d1e755a863fea8d293c1c6c9387cb95a
  fetch hy3dbench/uni3d-g-model.pt "${HF}/BAAI/Uni3D/resolve/main/modelzoo/uni3d-g/model.pt" \
    aa1f163bb8c34d7eb4bbb7187e8aaf78879b29df02d08acfbeb0671e2a218c3f
  fetch hy3dbench/eva02-openclip.bin \
    "${HF}/timm/eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k/resolve/main/open_clip_pytorch_model.bin" \
    1e215717b06f1cb61315f3bda24bfeacb8a5d6ad04c1ea5b58693b78f0220541
  # TRELLIS.2-protocol E2E scorers
  fetch trellis2_e2e/ULIP-2-PointBERT-10k-xyzrgb.pt \
    "${HF}/datasets/SFXX/ulip/resolve/main/ULIP-2/pretrained_models/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt" \
    a4b5ed9799d5841a1646e0fb7d24cb8dcdd3b3e6fab2e2575de2531f71274adb
  fetch trellis2_e2e/open_clip_vit_bigG14_laion2b.safetensors \
    "${HF}/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k/resolve/main/open_clip_model.safetensors" \
    db71bd27925917762c506c1b8a08e191d236e5586b5cd99f77d11aced578ec34
  fetch trellis2_e2e/openai_clip_vit_l14.pt \
    "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt" \
    b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836
  # Texture metrics download their own weights on first use (cached under $TORCH_HOME / $HF_HOME):
  #   LPIPS(alex) linear layers ship with the lpips package; AlexNet backbone from download.pytorch.org;
  #   CLIP-I uses openai/CLIP ViT-B/32; FID uses clean-fid's Inception (pt_inception-2015-12-05);
  #   CLIP-FID uses clean-fid "clip_vit_b_32"; CMMD uses openai/clip-vit-large-patch14-336 (HF).
  # Pre-fetch them now so scoring can run offline:
  if (( DO_ENV )); then
    eval "$(conda shell.bash hook)"; conda activate "${ENV_NAME}"
    python - <<'EOF'
import clip, lpips, torch
from cleanfid import fid
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
clip.load("ViT-B/32", device="cpu")           # CLIP-I and clean-fid's "clip_vit_b_32" (CLIP-FID)
lpips.LPIPS(net="alex")                        # LPIPS
fid.build_feature_extractor("clean", torch.device("cpu"), use_dataparallel=False)  # FID Inception
CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")             # CMMD
CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14-336")
print("texture-metric weights cached")
EOF
    conda deactivate
  fi
fi
echo "setup done."
echo "  scoring python  : conda env ${ENV_NAME}    (pass as --python or BENCH_PY)"
echo "  TRELLIS.2 python: conda env ${T2_ENV_NAME} (pass as --trellis2-python or TRELLIS2_PY)"
