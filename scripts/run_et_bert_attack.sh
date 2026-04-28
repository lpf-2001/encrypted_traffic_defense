#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EVAL_ARTIFACT="${1:-$ROOT_DIR/out/saliency_highacc_seed42_v2/evaluation_data.npz}"
OUTPUT_DIR="${2:-$ROOT_DIR/out/et_bert_attack}"
CONFIG_PATH="${3:-${ET_BERT_CONFIG_PATH:-/Users/lipingfan/研究生/实验/HAAD-GA/DLWF_pytorch/ET_BERT/models/bert/mini_config.json}}"
VOCAB_PATH="${4:-${ET_BERT_VOCAB_PATH:-/Users/lipingfan/研究生/实验/HAAD-GA/DLWF_pytorch/ET_BERT/models/encryptd_vocab.txt}}"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.conda-envs/et-bert/bin/python}"

export PYTHONPATH="$ROOT_DIR/src"
export KMP_DUPLICATE_LIB_OK=TRUE

"$PYTHON_BIN" -m rdpg.cli run-et-bert \
  --eval-artifact "$EVAL_ARTIFACT" \
  --output-dir "$OUTPUT_DIR" \
  --config-path "$CONFIG_PATH" \
  --vocab-path "$VOCAB_PATH" \
  --epochs 3 \
  --batch-size 128 \
  --learning-rate 0.001 \
  --seed 42
