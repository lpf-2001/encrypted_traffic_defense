# Experiment Workflow

This repository currently supports a two-stage workflow:

1. build an offline dataset from packet captures and evaluate reversible payload morphing,
2. reuse the saved `evaluation_data.npz` artifact to benchmark multiple downstream attack models.

## Stage 1: Build Clean vs Morphed Payload Evaluation Data

Use either the plain DeepPacket pipeline or the saliency-guided defense pipeline.

### DeepPacket baseline

```bash
PYTHONPATH=src python3 -m rdpg.cli run-deeppacket \
  --dataset "$DATASET_DIR" \
  --output-dir ./out/ustc_deeppacket \
  --key rdpg-demo-key \
  --mode xor-shuffle \
  --block-size 16 \
  --edit-fraction 1.0 \
  --fixed-length 1500 \
  --max-packets-per-class 1000 \
  --epochs 8
```

### Saliency-guided defense

```bash
PYTHONPATH=src python3 -m rdpg.cli run-saliency-defense \
  --dataset "$DATASET_DIR" \
  --output-dir ./out/saliency_highacc_seed42 \
  --key rdpg-demo-key \
  --block-size 16 \
  --edit-fraction 0.25 \
  --fixed-length 1500 \
  --max-packets-per-class 1000 \
  --epochs 8 \
  --seed 42
```

Main exported artifact:

- `evaluation_data.npz`

That artifact contains:

- clean training payloads,
- clean test payloads,
- morphed test payloads,
- labels,
- sample IDs,
- perturbation-cost metadata.

## Stage 2: Reuse the Same Artifact Across Attack Models

### ET-BERT-style Transformer

```bash
bash scripts/run_et_bert_attack.sh \
  ./out/saliency_highacc_seed42/evaluation_data.npz \
  ./out/et_bert_attack_saliency_seed42
```

### BiGRU byte-sequence classifier

```bash
bash scripts/run_bigru_attack.sh \
  ./out/saliency_highacc_seed42/evaluation_data.npz \
  ./out/bigru_attack_saliency_seed42
```

### Byte n-gram Linear SVM

```bash
bash scripts/run_ngram_svm_attack.sh \
  ./out/saliency_highacc_seed42/evaluation_data.npz \
  ./out/ngram_svm_attack_saliency_seed42
```

## Formal Comparison Settings

### High-accuracy main setting

- dataset: `USTC-TFC2016`
- fixed length: `1500`
- max packets per class: `1000`
- seed: `42`
- edit fraction: `0.25`
- block size: `16`

Run the DeepPacket-side sweep:

```bash
bash scripts/run_high_accuracy_compare.sh "$DATASET_DIR"
```

### Low-cost smoke / pilot setting

```bash
bash scripts/run_low_cost_compare.sh "$DATASET_DIR"
```

## Output Files

Typical output directories contain:

- `metrics.json`
- `summary.md`
- `predictions.csv`
- `confusion_clean.csv`
- `confusion_morphed.csv`

Additional model files:

- `deeppacket_like.keras`
- `et_bert_attack.pt`
- `bigru_attack.keras`
- `ngram_svm_attack.joblib`

## Summary Table

After running the selected attack models, build the consolidated markdown and PDF table:

```bash
python3 scripts/build_attack_model_summary.py
```

Outputs:

- `out/attack_model_summary.md`
- `out/attack_model_summary_table.md`
- `out/attack_model_summary_table.pdf`
