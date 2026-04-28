#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EVAL_ARTIFACT="${1:-$ROOT_DIR/out/saliency_highacc_seed42_v2/evaluation_data.npz}"
OUTPUT_DIR="${2:-$ROOT_DIR/out/ngram_svm_attack}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.conda-envs/et-bert/bin/python}"

export PYTHONPATH="$ROOT_DIR/src"

"$PYTHON_BIN" -m rdpg.cli run-ngram-svm \
  --eval-artifact "$EVAL_ARTIFACT" \
  --output-dir "$OUTPUT_DIR" \
  --max-bytes 512 \
  --ngram-min 1 \
  --ngram-max 2 \
  --max-features 50000 \
  --c-value 1.0
