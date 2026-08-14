#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:?usage: $0 /path/to/openai/gpt-oss-20b [out_dir] [moe_runner_backend]}"
OUT_DIR="${2:-$(mktemp -d -t mxfp4-repro-XXXXXX)}"
MOE_BACKEND="${3:-}"

python3 -c "import sglang; print('sglang version:', sglang.__version__)"
SGLANG_ROOT=$(python3 -c "import os, sglang; print(os.path.dirname(os.path.dirname(os.path.dirname(sglang.__file__))))")

EXTRA_ARGS=()
if [ -n "${MOE_BACKEND}" ]; then
  EXTRA_ARGS+=(--moe-runner-backend "${MOE_BACKEND}")
fi

python3 "${SGLANG_ROOT}/examples/runtime/engine/save_sharded_state.py" \
  --model-path "${MODEL_PATH}" \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --mem-fraction-static 0.7 \
  --attention-backend triton \
  --output "${OUT_DIR}" \
  "${EXTRA_ARGS[@]}"

echo "original checkpoint (safetensors only):"
du -ch "${MODEL_PATH}"/*.safetensors | tail -1
echo "sharded_state export (safetensors only):"
du -ch "${OUT_DIR}"/*.safetensors | tail -1
