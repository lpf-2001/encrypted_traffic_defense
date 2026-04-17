# Encrypted Traffic Defense

Offline research codebase for encrypted traffic classification experiments.

This repository currently focuses on:

1. building packet-level datasets from `NonVPN-PCAPs-01`
2. simulating an encryption process `B` on TCP payload bytes
3. training attacker models on encrypted packet content
4. comparing `payload-only` and `header + encrypted-payload` settings

The repository does not include raw datasets, generated `.npy` arrays, or trained model checkpoints. Those artifacts remain local and are summarized in [`results/`](./results).

## Repository Layout

```text
encrypted_traffic_defense/
├── docs/
│   └── EXPERIMENTS.md
├── results/
│   ├── metrics/
│   └── summary.md
├── src/
│   ├── models/
│   │   ├── byte_cnn.py
│   │   └── deeppacket_cnn.py
│   ├── build_dataset.py
│   ├── build_packet_dataset.py
│   ├── crypto_sim.py
│   ├── data_loading.py
│   ├── pcap_utils.py
│   ├── train_classifier.py
│   └── train_deeppacket.py
├── environment.yml
├── requirements.txt
└── README.md
```

## Task Definitions

### 1. Payload-only

- Extract `TCP payload`
- Apply the simulated encryption process `B` to the payload only
- Train a classifier on encrypted payload bytes

### 2. Header + Encrypted Payload

- Keep `IP/TCP` headers in cleartext
- Apply the simulated encryption process `B` to `TCP payload` only
- Rebuild packet bytes as `IP/TCP header + encrypted TCP payload`
- Train a classifier on the resulting packet bytes

This second setting is closer to realistic packet classification, because protocol headers remain visible while application content is encrypted.

## Environment

Two environment descriptions are included:

- [`requirements.txt`](./requirements.txt) for pip
- [`environment.yml`](./environment.yml) for conda

The original local environment used Python `3.10`.

## Installation

### Conda

```bash
conda env create -f environment.yml
conda activate encrypted-traffic-lab
```

### Pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Source

The code expects a local copy of:

- `NonVPN-PCAPs-01`

Example local path used in experiments:

- `/Users/lipingfan/研究生/实验/数据集/NonVPN-PCAPs-01`

Application classes used in the current experiments:

- `aim_chat`
- `email`
- `facebook_audio`
- `facebook_video`
- `facebook_chat`

## Main Commands

### Build encrypted payload-only dataset

```bash
python -m src.build_dataset \
  --input-dir /path/to/NonVPN-PCAPs-01 \
  --output-dir ./data/processed \
  --max-packets-per-file 500 \
  --payload-bytes 128
```

### Build header + encrypted-payload dataset

```bash
python -m src.build_packet_dataset \
  --input-dir /path/to/NonVPN-PCAPs-01 \
  --output-dir ./data/processed_packet_256_500 \
  --max-packets-per-file 500 \
  --packet-bytes 256
```

### Train ByteCNN baseline

```bash
python -m src.train_classifier \
  --data-dir ./data/processed \
  --epochs 10 \
  --batch-size 256
```

### Train DeepPacket-style PyTorch attacker

```bash
python -m src.train_deeppacket \
  --data-dir ./data/processed_packet_256_500 \
  --epochs 6 \
  --batch-size 128 \
  --dense-dims 600 500 400 300 200 100 50 \
  --output-dir ./data/models_deeppacket_packet256_500
```

### Train 1500-byte full-packet variant

```bash
python -m src.train_deeppacket \
  --data-dir ./data/processed_packet_1500_500 \
  --epochs 10 \
  --batch-size 96 \
  --dense-dims 600 500 400 300 200 100 50 \
  --output-dir ./data/models_deeppacket_packet1500_500_e10
```

## Results

Current uploaded experiment summaries are in:

- [`results/summary.md`](./results/summary.md)
- [`results/metrics/`](./results/metrics)

Best result currently uploaded:

- `header + encrypted-payload`
- `DeepPacket-style CNN`
- `256-byte packet input`
- `test_acc = 0.7945`

## Notes

- The simulated encryption process uses AES-CTR with a fixed experiment key and a per-sample nonce derived from packet metadata.
- Packet bytes are converted to fixed-length arrays using truncation and zero padding.
- `src.train_deeppacket` is a PyTorch port of the CNN branch from the original `deeppacket` TensorFlow/Keras codebase.
- The local `data/` directory is intentionally ignored from Git tracking because it contains generated datasets and model checkpoints.
