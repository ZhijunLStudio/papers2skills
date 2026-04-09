#!/usr/bin/env bash
# papers2skills pipeline runner
# Usage:
#   bash run.sh              # run all steps (0,1,2,3,4)
#   bash run.sh 2            # only step 2
#   bash run.sh 2,3,4        # steps 2,3,4
#   bash run.sh 0,1 0        # steps 0,1 with custom CUDA device

set -e

STEP="${1:-0,1,2,3,4}"
CONFIG="${2:-config/pipeline.yaml}"
PROMPT="${3:-config/prompts/general.yaml}"

# Load .env if present
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

# Default CUDA device (override with CUDA_VISIBLE_DEVICES env var)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "============================================"
echo "  papers2skills pipeline"
echo "  Step(s): ${STEP}"
echo "  Config:  ${CONFIG}"
echo "============================================"

python run_pipeline.py --step "${STEP}" --config "${CONFIG}" --prompt "${PROMPT}"
