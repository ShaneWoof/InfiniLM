#!/bin/bash
# Quantize FM-9G-70B (bf16) to msmodelslim W8A8.
# Usage:
#   bash quant_fm9g_70b_w8a8.sh <bf16_model_dir> <w8a8_output_dir>
# Optional environment variables:
#   ASCEND_RT_VISIBLE_DEVICES  NPU devices used for quantization (default: 0,1,2,3,4,5,6,7)
#   PER_NPU_GIB                Per-NPU memory cap in GiB, 0 means no cap (default: 0)
#   QUANT_LOG                  Log file path (default: ./quant_fm9g_70b_w8a8_<timestamp>.log)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="${1:-${MODEL_PATH:-/path/to/models/FM9G_70B_SFT_MHA}}"
SAVE_PATH="${2:-${SAVE_PATH:-/path/to/models/FM9G_70B_SFT_MHA-w8a8}}"
QUANT_LOG="${QUANT_LOG:-./quant_fm9g_70b_w8a8_$(date +%Y%m%d_%H%M%S).log}"

if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export Q4_PER_NPU_GIB="${PER_NPU_GIB:-0}"

mkdir -p "$(dirname "$QUANT_LOG")"
echo "[quant] model=$MODEL_PATH save=$SAVE_PATH log=$QUANT_LOG"
python3 "$SCRIPT_DIR/quant_wrapper.py" quant \
    --model_path "$MODEL_PATH" \
    --save_path "$SAVE_PATH" \
    --device npu --model_type FM9G_70B_SFT_MHA \
    --config_path "$SCRIPT_DIR/fm9g-70b-w8a8.yaml" \
    --trust_remote_code True 2>&1 | tee "$QUANT_LOG"
