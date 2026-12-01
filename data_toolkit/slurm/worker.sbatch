#!/bin/bash
# One node of workers for one stage. Submit as many copies (or an array) as you have nodes; they share the queue.
#
#   sbatch --array=0-15 --export=ALL,STAGE=voxelize,ROOT=/data/my_set,WORKERS=96 data_toolkit/slurm/worker.sbatch
#   sbatch --array=0-3  --export=ALL,STAGE=encode,ROOT=/data/my_set,WORKERS=8,GPUS=0,1,2,3,4,5,6,7 --gres=gpu:8 \
#          data_toolkit/slurm/worker.sbatch
#
# Preemption is safe: add --requeue. A chunk a killed worker held returns to the queue after B3D_STALE_S seconds.
#SBATCH --job-name=b3d-data
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
: "${STAGE:?}" "${ROOT:?}" "${WORKERS:?}"
cd "${SLURM_SUBMIT_DIR:-.}"
exec python -m data_toolkit run "$STAGE" --root "$ROOT" --workers "$WORKERS" ${GPUS:+--gpus "$GPUS"}
