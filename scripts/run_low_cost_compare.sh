#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET_DIR="${1:-/Users/lipingfan/研究生/实验/数据集/USTC-TFC2016}"
OUTPUT_DIR="${2:-$ROOT_DIR/out/ustc_low_cost_compare}"
KEY="${3:-rdpg-demo-key}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONPATH="$ROOT_DIR/src"

"$PYTHON_BIN" -m rdpg.cli run-sweep \
  --dataset "$DATASET_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --key "$KEY" \
  --seeds 42,43,44 \
  --modes sparse-pad,sparse-xor-shuffle,saliency-guided-xor-shuffle \
  --block-sizes 16 \
  --edit-fractions 0.25 \
  --fixed-length 256 \
  --min-payload-bytes 1 \
  --max-packets-per-class 80 \
  --epochs 2 \
  --batch-size 32 \
  --test-size 0.2
