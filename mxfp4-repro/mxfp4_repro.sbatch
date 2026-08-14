#!/bin/bash
# Cheap repro/probe: for each candidate --moe-runner-backend, export gpt-oss-20b
# via save_sharded_state.py and compare exported safetensors size against the
# original checkpoint. If expert w13_weight/w2_weight survive, the export size
# should be close to the 13GB original; if they're dropped (the triton_kernel
# bug), it drops to ~4GB.
#
# Uses lmsysorg/sglang:v0.5.10 (same container as the rest of fp4-experiment/,
# see ../sglang.toml) -- NOT lmsysorg/sglang:latest/:dev, since the v0.5.10
# CLI's --moe-runner-backend choices are narrower ('marlin' from the main-branch
# fork used to write mxfp4-presharding-fix-design.md doesn't exist in v0.5.10;
# confirmed by the argparse error when it was tried). Available choices here:
# auto, deep_gemm, triton, triton_kernel, flashinfer_trtllm,
# flashinfer_trtllm_routed, flashinfer_cutlass, flashinfer_mxfp4,
# flashinfer_cutedsl, cutlass.
#SBATCH --job-name=mxfp4-repro-backends
#SBATCH --partition=debug
#SBATCH --account=a-infra02
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=2
#SBATCH --time=00:40:00
#SBATCH --output=/iopsstor/scratch/cscs/yboughizane/cold-start-elimination/servekit-verify/scratch/fp4-experiment/mxfp4-repro/logs/%x-%j.out

set -euo pipefail

SCRIPT_DIR=/iopsstor/scratch/cscs/yboughizane/cold-start-elimination/servekit-verify/scratch/fp4-experiment/mxfp4-repro
EDF=/iopsstor/scratch/cscs/yboughizane/cold-start-elimination/servekit-verify/scratch/fp4-experiment/sglang.toml
MODEL=/capstor/store/cscs/swissai/infra01/hf_models/models/openai/gpt-oss-20b
OUT_BASE=/iopsstor/scratch/cscs/yboughizane/cold-start-experiments/mxfp4-repro-out

mkdir -p "${SCRIPT_DIR}/logs"

# native mxfp4 (no bf16 upcast) candidates, safe order to try; triton_kernel
# (broken) and plain triton (upcast, safe but not 4bit) included as controls.
BACKENDS="${BACKENDS:-flashinfer_mxfp4 cutlass deep_gemm triton_kernel triton}"

for BACKEND in ${BACKENDS}; do
  OUT_DIR="${OUT_BASE}/${BACKEND}"
  rm -rf "${OUT_DIR}"
  mkdir -p "${OUT_DIR}"
  echo "=== moe-runner-backend=${BACKEND} ==="
  srun --nodes=1 --ntasks=1 --ntasks-per-node=1 \
    --cpus-per-task="${SLURM_CPUS_PER_TASK}" --gpus-per-task=2 \
    --environment="${EDF}" \
    bash -c "bash ${SCRIPT_DIR}/repro_mxfp4_sharded_state_loss.sh '${MODEL}' '${OUT_DIR}' '${BACKEND}'" || echo "*** ${BACKEND} FAILED ***"
  echo
done
