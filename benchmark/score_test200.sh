#!/usr/bin/env bash
# BLIP-3D benchmark scoring driver (test200 / val200).
#
# Runs the four metric families of the paper on N models' generated outputs:
#   1. Shape-GT v3       geometry vs gt_shape.obj (CPU)
#   2. Texture-GT        material on reference geometry vs gt_reconstruction.glb (GPU, LumiTex)
#   3. HY3D-Bench E2E    reference-free image-shape alignment, ULIP-2 / Uni3D (GPU)
#   4. TRELLIS.2 E2E     4 PBR renders + 10k colored points: CLIP, CLIP-N, ULIP-2-I, Uni3D-I (GPU)
# and writes RESULTS/summary.md.  See README.md for the input layout and the conventions.
#
# Example:
#   bash score_test200.sh --data /path/BLIP-3D-data/benchmark/test200 --results runs/test200 \
#        --model mymodel=/path/outputs/mymodel:zup --model trellis2=/path/outputs/trellis2 --gpus 0,1,2,3
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPLIT=test200
DATA=""
RESULTS=""
MODEL_SPECS=()
GPUS="${CUDA_VISIBLE_DEVICES:-0}"
STAGES="manifest,shape,texture,hy3d,trellis2,summary"
PY="${BENCH_PY:-python}"
TRELLIS2_PY="${TRELLIS2_PY:-}"
THIRD_PARTY="${BENCH_THIRD_PARTY:-${HERE}/third_party}"
CHECKPOINTS="${BENCH_CHECKPOINTS:-${HERE}/checkpoints}"
CPU_WORKERS="${CPU_WORKERS:-8}"
STRICT=0
REFERENCE=""

usage() {
  cat <<EOF
Usage: $0 --data DIR --results DIR --model NAME=DIR[:zup|yup] [--model ...] [options]

  --data DIR            folder with <case_id>/{input.webp,gt_shape.obj,gt_reconstruction.glb}
                        (e.g. BLIP-3D-data/benchmark/test200)
  --results DIR         output folder
  --model NAME=DIR[:C]  model outputs DIR/<case_id>/{shape.obj,full.glb,texture_gt_shape.glb};
                        C = shape.obj convention: zup (TRELLIS.2 decoder-native, default) or yup
                        (glTF-style Y-up, like Hunyuan3D-2.1). Repeat for every model.
  --split S             test200 (default) or val200
  --gpus LIST           comma-separated GPU ids (default: \$CUDA_VISIBLE_DEVICES or 0)
  --stages LIST         subset of: ${STAGES}
  --python PY           python of the scoring env (default: \$BENCH_PY or python)
  --trellis2-python PY  python of the TRELLIS.2 env, used only to render the TRELLIS.2-E2E track
                        (default: \$TRELLIS2_PY, else --python)
  --third-party DIR     upstream code checked out by setup.sh (default: ${HERE}/third_party)
  --checkpoints DIR     scorer checkpoints downloaded by setup.sh (default: ${HERE}/checkpoints)
  --cpu-workers N       processes for Shape-GT and texture preparation (default: 8)
  --reference NAME      model for paired Wilcoxon tests in summary.md
  --strict              abort if any case lacks GT or a model output (default: skip + report)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data) DATA=$2; shift 2 ;;
    --results) RESULTS=$2; shift 2 ;;
    --model) MODEL_SPECS+=("$2"); shift 2 ;;
    --split) SPLIT=$2; shift 2 ;;
    --gpus) GPUS=$2; shift 2 ;;
    --stages) STAGES=$2; shift 2 ;;
    --python) PY=$2; shift 2 ;;
    --trellis2-python) TRELLIS2_PY=$2; shift 2 ;;
    --third-party) THIRD_PARTY=$2; shift 2 ;;
    --checkpoints) CHECKPOINTS=$2; shift 2 ;;
    --cpu-workers) CPU_WORKERS=$2; shift 2 ;;
    --reference) REFERENCE=$2; shift 2 ;;
    --strict) STRICT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ -n "${DATA}" && -n "${RESULTS}" && ${#MODEL_SPECS[@]} -gt 0 ]] || { usage >&2; exit 2; }
[[ "${SPLIT}" == test200 || "${SPLIT}" == val200 ]] || { echo "--split must be test200 or val200" >&2; exit 2; }
TRELLIS2_PY=${TRELLIS2_PY:-${PY}}
IFS=, read -r -a GPU_LIST <<< "${GPUS}"
NGPU=${#GPU_LIST[@]}
has_stage() { [[ ",${STAGES}," == *",$1,"* ]]; }

mkdir -p "${RESULTS}/logs" "${RESULTS}/models"
RESULTS="$(cd "${RESULTS}" && pwd)"
LOG=${RESULTS}/logs
MODELS_ROOT=${RESULTS}/models          # <name> -> model output dir (symlinks; prepare_texture needs one root)
MANIFEST=${RESULTS}/manifest.jsonl
RUNCFG=${RESULTS}/configs
SCRIPTS=${HERE}/scripts
LUMITEX=${THIRD_PARTY}/LumiTex
HY3D_EVAL=${THIRD_PARTY}/HY3D-Bench/evaluate

MODELS=(); CONV_ARGS=()
for spec in "${MODEL_SPECS[@]}"; do
  name=${spec%%=*}; rest=${spec#*=}; conv=""
  if [[ "${rest}" =~ ^(.*):(zup|yup)$ ]]; then rest=${BASH_REMATCH[1]}; conv=${BASH_REMATCH[2]}; fi
  [[ -d "${rest}" ]] || { echo "model dir not found: ${rest}" >&2; exit 2; }
  ln -sfn "$(cd "${rest}" && pwd)" "${MODELS_ROOT}/${name}"
  MODELS+=("${name}"); CONV_ARGS+=(--model "${name}${conv:+:${conv}}")
done

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "${LOG}/driver.log"; }
pids=(); names=()
launch() {  # launch NAME GPU|cpu CMD...
  local name=$1 gpu=$2; shift 2; say "launch ${name} (${gpu})"
  if [[ "${gpu}" == cpu ]]; then "$@" > "${LOG}/${name}.log" 2>&1 &
  else CUDA_VISIBLE_DEVICES=${gpu} "$@" > "${LOG}/${name}.log" 2>&1 & fi
  pids+=("$!"); names+=("${name}")
}
wait_all() {
  local fail=0 i
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then say "done ${names[$i]}"; else say "FAILED ${names[$i]} (see ${LOG}/${names[$i]}.log)"; fail=1; fi
  done
  pids=(); names=(); return "${fail}"
}
count_lines() { wc -l < "$1" | tr -d ' '; }
shards() {  # shards PREFIX gpu|cpu WORKERS MANIFEST CMD... (appends --start-index/--count)
  local prefix=$1 kind=$2 workers=$3 man=$4; shift 4
  local total; total=$(count_lines "${man}")
  local chunk=$(((total + workers - 1) / workers)) w s c dev
  for ((w = 0; w < workers; w++)); do
    s=$((w * chunk)); (( s >= total )) && break
    c=$((total - s)); (( c > chunk )) && c=${chunk}
    if [[ "${kind}" == cpu ]]; then dev=cpu; else dev=${GPU_LIST[$((w % NGPU))]}; fi
    launch "${prefix}_${s}_${c}" "${dev}" "$@" --start-index "${s}" --count "${c}"
  done
}
model_pairs() { local m; for m in "${MODELS[@]}"; do printf -- '--model\n%s\n%s\n' "${m}" "${MODELS_ROOT}/${m}"; done; }
model_names() { local m; for m in "${MODELS[@]}"; do printf -- '--model\n%s\n' "${m}"; done; }
mapfile -t MARGS < <(model_pairs)
mapfile -t MNAMES < <(model_names)

say "split=${SPLIT} models=${MODELS[*]} gpus=${GPUS} stages=${STAGES}"

# ---------------------------------------------------------------- manifest + per-run configs
if has_stage manifest || [[ ! -f "${MANIFEST}" ]]; then
  extra=(); (( STRICT )) && extra+=(--strict)
  "${PY}" "${SCRIPTS}/build_manifest.py" --split "${SPLIT}" --data-root "${DATA}" \
    --derived-dir "${RESULTS}/gt_derived" --output "${MANIFEST}" --stages "${STAGES}" "${MARGS[@]}" "${extra[@]}" \
    > "${LOG}/manifest.log" 2>&1 || { tail -n 5 "${LOG}/manifest.log"; exit 1; }
  tail -n 1 "${LOG}/manifest.log" | tee -a "${LOG}/driver.log"
  "${PY}" "${SCRIPTS}/make_run_configs.py" --split "${SPLIT}" --models-root "${MODELS_ROOT}" \
    --out-dir "${RUNCFG}" "${CONV_ARGS[@]}" | tee -a "${LOG}/driver.log"
fi
COUNT=$(count_lines "${MANIFEST}")
X90ARGS=(); while read -r m; do [[ -n "${m}" ]] && X90ARGS+=(--x-minus-90-model "${m}"); done < "${RUNCFG}/x_minus_90_models.txt"
say "scoring ${COUNT} cases"

# ---------------------------------------------------------------- 1. Shape-GT v3 (CPU)
if has_stage shape; then
  launch shape_gt cpu env SHAPE_GT_KDTREE_WORKERS="${CPU_WORKERS}" "${PY}" "${SCRIPTS}/score_shape_gt_v3.py" \
    --manifest "${MANIFEST}" --config "${RUNCFG}/shape_gt_v3.json" --count "${COUNT}" "${MARGS[@]}" \
    --workers "${CPU_WORKERS}" --output "${RESULTS}/shape_gt/metrics.json"
  wait_all || exit 1
  "${PY}" "${SCRIPTS}/validate_shape_gt_v3.py" --manifest "${MANIFEST}" --metrics "${RESULTS}/shape_gt/metrics.json" \
    "${MNAMES[@]}" --count "${COUNT}" --output "${RESULTS}/shape_gt/validation.json" > "${LOG}/shape_gt_validate.log" 2>&1 \
    || say "VALIDATION FAILED shape_gt (see ${LOG}/shape_gt_validate.log)"
fi

# ---------------------------------------------------------------- 2. Texture-GT (LumiTex)
if has_stage texture; then
  TEX=${RESULTS}/texture_gt; TEXCFG=${RUNCFG}/texture_gt.json; mkdir -p "${TEX}"
  shards texture_prepare cpu "${CPU_WORKERS}" "${MANIFEST}" "${PY}" "${SCRIPTS}/prepare_texture_gt_v2.py" \
    --manifest "${MANIFEST}" --config "${TEXCFG}" --lumitex-repo "${LUMITEX}" --results "${MODELS_ROOT}" \
    --output "${TEX}/testset" --resume
  wait_all || exit 1
  shards texture_standardize gpu "${NGPU}" "${MANIFEST}" "${PY}" "${SCRIPTS}/run_texture_gt_v2_standardize.py" \
    --manifest "${MANIFEST}" --config "${TEXCFG}" --lumitex-repo "${LUMITEX}" \
    --testset "${TEX}/testset" --output "${TEX}/scoring" --continue-on-gate-failure
  wait_all || exit 1
  "${PY}" "${SCRIPTS}/make_gated_manifest.py" --manifest "${MANIFEST}" --config "${TEXCFG}" \
    --scoring-layout "${TEX}/scoring" --output "${TEX}/manifest_gated.jsonl" --report "${TEX}/gate_report.json" \
    | tee -a "${LOG}/driver.log"
  TCOUNT=$(count_lines "${TEX}/manifest_gated.jsonl")
  i=0; INPUTS=()
  for m in "${MODELS[@]}"; do
    launch "texture_score_${m}" "${GPU_LIST[$((i % NGPU))]}" "${PY}" "${SCRIPTS}/score_texture_gt_v2.py" \
      --manifest "${TEX}/manifest_gated.jsonl" --config "${TEXCFG}" --lumitex-repo "${LUMITEX}" \
      --scoring-layout "${TEX}/scoring" --output "${TEX}/metrics_${m}.json" --count "${TCOUNT}" --model "${m}"
    INPUTS+=(--input "${TEX}/metrics_${m}.json"); i=$((i + 1))
    if (( i % NGPU == 0 )); then wait_all || exit 1; fi
  done
  wait_all || exit 1
  "${PY}" "${SCRIPTS}/merge_texture_gt_model_metrics.py" --config "${TEXCFG}" "${INPUTS[@]}" --output "${TEX}/metrics.json"
  "${PY}" "${SCRIPTS}/validate_texture_gt_v2.py" --metrics "${TEX}/metrics.json" --config "${TEXCFG}" \
    --scoring-layout "${TEX}/scoring" --testset "${TEX}/testset" --expected-count "${TCOUNT}" \
    --output "${TEX}/validation.json" > "${LOG}/texture_validate.log" 2>&1 \
    || say "VALIDATION FAILED texture_gt (see ${LOG}/texture_validate.log)"
fi

# ---------------------------------------------------------------- 3. HY3D-Bench E2E (ULIP-2 / Uni3D)
if has_stage hy3d; then
  HY=("${PY}" "${SCRIPTS}/run_hy3d_e2e.py" --manifest "${MANIFEST}" --hy3d-evaluate "${HY3D_EVAL}"
      --ulip-checkpoint "${CHECKPOINTS}/hy3dbench/ulip2-pointbert-8k.pt"
      --uni3d-checkpoint "${CHECKPOINTS}/hy3dbench/uni3d-g-model.pt"
      --open-clip-checkpoint "${CHECKPOINTS}/hy3dbench/eva02-openclip.bin" --count "${COUNT}" --seed 0 "${MARGS[@]}")
  launch e2e_hy3d_shape "${GPU_LIST[0]}" "${HY[@]}" --artifact shape "${X90ARGS[@]}" --output "${RESULTS}/e2e_hy3d_shape"
  if (( NGPU < 2 )); then wait_all || exit 1; fi
  launch e2e_hy3d_full "${GPU_LIST[$((1 % NGPU))]}" "${HY[@]}" --artifact full --output "${RESULTS}/e2e_hy3d_full"
  wait_all || exit 1
  for t in shape full; do
    "${PY}" "${SCRIPTS}/validate_hy3d_e2e_v12.py" --manifest "${MANIFEST}" --metrics-dir "${RESULTS}/e2e_hy3d_${t}" \
      "${MNAMES[@]}" --count "${COUNT}" --expected-artifact "${t}" --output "${RESULTS}/e2e_hy3d_${t}/validation.json" \
      > "${LOG}/e2e_hy3d_${t}_validate.log" 2>&1 || say "VALIDATION FAILED hy3d ${t}"
  done
fi

# ---------------------------------------------------------------- 4. TRELLIS.2-protocol E2E
if has_stage trellis2; then
  T2=${RESULTS}/e2e_trellis2
  shards e2e_trellis2_prepare gpu "${NGPU}" "${MANIFEST}" "${TRELLIS2_PY}" "${SCRIPTS}/prepare_trellis2_e2e.py" \
    --manifest "${MANIFEST}" --trellis2-repo "${THIRD_PARTY}/TRELLIS.2" --output "${T2}" "${MARGS[@]}"
  wait_all || exit 1
  launch e2e_trellis2_score "${GPU_LIST[0]}" "${PY}" "${SCRIPTS}/score_trellis2_e2e.py" \
    --manifest "${MANIFEST}" --prepared "${T2}" --output "${T2}/metrics.json" --count "${COUNT}" --metric all \
    --clip-checkpoint "${CHECKPOINTS}/trellis2_e2e/openai_clip_vit_l14.pt" \
    --bigg-checkpoint "${CHECKPOINTS}/trellis2_e2e/open_clip_vit_bigG14_laion2b.safetensors" \
    --ulip-root "${THIRD_PARTY}/ULIP" \
    --ulip-checkpoint "${CHECKPOINTS}/trellis2_e2e/ULIP-2-PointBERT-10k-xyzrgb.pt" \
    --hy3d-evaluate "${HY3D_EVAL}" \
    --uni3d-clip-checkpoint "${CHECKPOINTS}/hy3dbench/eva02-openclip.bin" \
    --uni3d-checkpoint "${CHECKPOINTS}/hy3dbench/uni3d-g-model.pt" "${MNAMES[@]}"
  wait_all || exit 1
  "${PY}" "${SCRIPTS}/validate_trellis2_e2e.py" --manifest "${MANIFEST}" --prepared "${T2}" --metrics "${T2}/metrics.json" \
    --count "${COUNT}" "${MNAMES[@]}" --output "${T2}/validation.json" > "${LOG}/e2e_trellis2_validate.log" 2>&1 \
    || say "VALIDATION FAILED trellis2 e2e (see ${LOG}/e2e_trellis2_validate.log)"
fi

# ---------------------------------------------------------------- summary
if has_stage summary; then
  "${PY}" "${HERE}/summarize.py" --results "${RESULTS}" --models "$(IFS=,; echo "${MODELS[*]}")" \
    ${REFERENCE:+--reference "${REFERENCE}"} --output "${RESULTS}/summary.md" > /dev/null
  say "summary: ${RESULTS}/summary.md"
fi
say "SCORING DONE"
