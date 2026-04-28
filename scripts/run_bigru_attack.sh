#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EVAL_ARTIFACT="${1:-$ROOT_DIR/out/saliency_highacc_seed42_v2/evaluation_data.npz}"
OUTPUT_DIR="${2:-$ROOT_DIR/out/bigru_attack}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONPATH="$ROOT_DIR/src"

"$PYTHON_BIN" -m rdpg.cli run-bigru \
  --eval-artifact "$EVAL_ARTIFACT" \
  --output-dir "$OUTPUT_DIR" \
  --seq-length 512 \
  --embedding-dim 32 \
  --gru-units 64 \
  --dropout 0.2 \
  --epochs 5 \
  --batch-size 128 \
  --learning-rate 0.001 \
  --seed 42
