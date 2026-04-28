#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET_DIR="${1:-/Users/lipingfan/研究生/实验/数据集/USTC-TFC2016}"
OUTPUT_DIR="${2:-$ROOT_DIR/out/ustc_formal}"
KEY="${3:-rdpg-demo-key}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONPATH="$ROOT_DIR/src"

"$PYTHON_BIN" -m rdpg.cli run-deeppacket \
  --dataset "$DATASET_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --key "$KEY" \
  --fixed-length 1500 \
  --min-payload-bytes 1 \
  --max-packets-per-class 1000 \
  --epochs 8 \
  --batch-size 64 \
  --test-size 0.2 \
  --seed 42
