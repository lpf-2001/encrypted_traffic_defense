# Encrypted Traffic Defense

Research code for reversible `payload-only` traffic morphing against encrypted-traffic classifiers.

This repository implements the current offline stage of the project:

1. parse `pcap` / `pcapng` captures,
2. extract transport-layer payload bytes,
3. apply reversible payload morphing before payload parsing,
4. rebuild morphed captures or datasets,
5. train attack models on clean payloads,
6. evaluate how well the morphed payloads mislead those classifiers.

The design target is a controlled two-endpoint deployment setting where both endpoints can run a local proxy, sidecar, local VPN, or overlay-tunnel style component. The outer payload can be morphed, while the receiver restores it before the protected encrypted application payload is parsed.

## Threat Model

- Attacker is a `black-box` encrypted-traffic classifier.
- Attacker observes `payload bytes only`.
- Packet length, timing, and other side channels are currently out of scope.
- Attacker may classify offline or online; the current evaluation pipeline focuses on `offline` classification.
- Attacker does not perform adversarial training.

## Main Defense

Current main method:

- `saliency-guided-xor-shuffle`

Core idea:

1. train a surrogate `DeepPacket`-style classifier on clean payloads,
2. compute block saliency on payload bytes,
3. select the most salient blocks under a perturbation budget,
4. apply a keyed reversible `xor + block shuffle` transform only to those selected blocks.

The defense tracks perturbation cost explicitly:

- `touched ratio`: fraction of payload bytes touched by the defense
- `value ratio`: fraction of payload bytes whose values change
- `position ratio`: fraction of payload bytes whose positions change

## Implemented Attack Models

- `DeepPacket`-style `1D-CNN`
- `ET-BERT`-style hex-token Transformer
- `BiGRU` byte-sequence classifier
- `byte n-gram + Linear SVM`

See [docs/ATTACK_MODELS.md](docs/ATTACK_MODELS.md) for details and current results.

## Repository Layout

```text
encrypted_traffic_defense/
├── docs/
│   ├── ATTACK_MODELS.md
│   └── EXPERIMENTS.md
├── envs/
│   └── et_bert.yml
├── results/
│   └── summary.md
├── scripts/
│   ├── build_attack_model_summary.py
│   ├── run_bigru_attack.sh
│   ├── run_et_bert_attack.sh
│   ├── run_high_accuracy_compare.sh
│   ├── run_low_cost_compare.sh
│   ├── run_ngram_svm_attack.sh
│   └── run_ustc_experiment.sh
├── src/
│   └── rdpg/
│       ├── artifacts.py
│       ├── bigru_attack.py
│       ├── cli.py
│       ├── dataset.py
│       ├── deeppacket.py
│       ├── et_bert_attack.py
│       ├── experiments.py
│       ├── hex_transformer.py
│       ├── morphing.py
│       ├── ngram_svm_attack.py
│       ├── pcap_io.py
│       ├── plotting.py
│       └── saliency_defense.py
├── .gitignore
├── environment.yml
├── requirements.txt
└── README.md
```

## Setup

### Option 1: Conda

```bash
conda env create -f environment.yml
conda activate encrypted-traffic-defense
```

### Option 2: Virtualenv

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Optional ET-BERT-specific environment

```bash
conda env create -f envs/et_bert.yml -p ./.conda-envs/et-bert
conda activate ./.conda-envs/et-bert
```

## Data Assumptions

The offline experiments expect a directory tree of `pcap` / `pcapng` files, for example:

```bash
export DATASET_DIR=/path/to/USTC-TFC2016
```

The current formal experiments were run primarily on:

- `USTC-TFC2016`
- `ISCX-Tor2016`

## Quick Start

Inspect captures:

```bash
PYTHONPATH=src python3 -m rdpg.cli inspect --input "$DATASET_DIR"
```

Morph captures:

```bash
PYTHONPATH=src python3 -m rdpg.cli morph \
  --input "$DATASET_DIR" \
  --output ./out/morphed \
  --key rdpg-demo-key \
  --mode xor-shuffle
```

Restore morphed captures:

```bash
PYTHONPATH=src python3 -m rdpg.cli restore \
  --input ./out/morphed \
  --output ./out/restored \
  --key rdpg-demo-key \
  --mode xor-shuffle
```

Run the DeepPacket baseline:

```bash
PYTHONPATH=src python3 -m rdpg.cli run-deeppacket \
  --dataset "$DATASET_DIR" \
  --output-dir ./out/ustc_deeppacket \
  --key rdpg-demo-key \
  --fixed-length 1500 \
  --max-packets-per-class 1000 \
  --epochs 8
```

Run the saliency-guided defense:

```bash
PYTHONPATH=src python3 -m rdpg.cli run-saliency-defense \
  --dataset "$DATASET_DIR" \
  --output-dir ./out/saliency_highacc \
  --key rdpg-demo-key \
  --block-size 16 \
  --edit-fraction 0.25 \
  --fixed-length 1500 \
  --max-packets-per-class 1000 \
  --epochs 8
```

Run ET-BERT on a saved evaluation artifact:

```bash
bash scripts/run_et_bert_attack.sh \
  ./out/saliency_highacc/evaluation_data.npz \
  ./out/et_bert_attack
```

Run BiGRU on a saved evaluation artifact:

```bash
bash scripts/run_bigru_attack.sh \
  ./out/saliency_highacc/evaluation_data.npz \
  ./out/bigru_attack
```

Run byte n-gram Linear SVM on a saved evaluation artifact:

```bash
bash scripts/run_ngram_svm_attack.sh \
  ./out/saliency_highacc/evaluation_data.npz \
  ./out/ngram_svm_attack
```

Build the aggregate markdown and PDF summary table:

```bash
python3 scripts/build_attack_model_summary.py
```

## Main CLI Commands

- `inspect`
- `morph`
- `restore`
- `export-payloads`
- `run-deeppacket`
- `run-sweep`
- `plot-tradeoff`
- `run-saliency-defense`
- `run-hex-transformer`
- `run-et-bert`
- `run-bigru`
- `run-ngram-svm`

## Current Results Snapshot

Formal completed comparisons at roughly the same perturbation cost:

- `DeepPacket`: clean `0.9540`, morphed `0.2160`, ASR `0.7741`
- `ET-BERT mini`: clean `0.9515`, morphed `0.1155`, ASR `0.8807`
- `byte n-gram + Linear SVM`: clean `0.9085`, morphed `0.3895`, ASR `0.5861`

Validated third neural attack model:

- `BiGRU`: clean `0.9485`, morphed `0.1195`, ASR `0.8777`

See [results/summary.md](results/summary.md) for a compact written summary and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the actual experiment workflow.

## Notes

- This repository is for the `offline validation` stage, not the final online proxy implementation.
- `ET-BERT` here is evaluated through the integrated local ET-BERT-style pipeline and config-driven attack wrapper. Do not overclaim use of an official pretrained checkpoint unless you actually add one.
- Large local artifacts under `out/` are intentionally ignored by Git.
