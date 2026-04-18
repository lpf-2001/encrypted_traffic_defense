# Encrypted Traffic Defense

Offline research codebase for encrypted traffic classification on local `NonVPN-PCAPs-01` packet captures.

This repository focuses on two settings:

1. `payload-only`: classify from encrypted TCP payload bytes only
2. `header + encrypted-payload`: keep IP/TCP headers visible and classify from `header + encrypted payload`

The second setting is the main local workflow on this machine and currently gives the best result.

## Working Directory

The local working directory used for the completed GPU run is:

```text
/home/xuke/lpf/encrypted_traffic_defense
```

The local dataset path is:

```text
/home/xuke/lpf/dataset/NonVPN-PCAPs-01
```

The conda environment used for the GPU run is:

```text
lpftorch2.0
```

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
│   ├── constants.py
│   ├── crypto_sim.py
│   ├── data_loading.py
│   ├── labeling.py
│   ├── pcap_utils.py
│   ├── train_classifier.py
│   └── train_deeppacket.py
├── environment.yml
├── requirements.txt
└── README.md
```

## File Descriptions

- `src/build_dataset.py`: build `payload-only` numpy datasets from local PCAP or PCAPNG files.
- `src/build_packet_dataset.py`: build `header + encrypted-payload` numpy datasets by rebuilding each packet after encrypting only the TCP payload.
- `src/pcap_utils.py`: low-level packet readers for `pcap` and `pcapng`, with TCP payload and full IP-packet iteration helpers.
- `src/labeling.py`: infer one of the five experiment labels from the PCAP filename.
- `src/crypto_sim.py`: simulate the encryption process with AES-CTR, a fixed experiment key, and a per-packet nonce derived from `source_name + packet_index`.
- `src/data_loading.py`: load `.npy` splits and build PyTorch dataloaders.
- `src/models/byte_cnn.py`: lightweight byte-level CNN baseline.
- `src/models/deeppacket_cnn.py`: PyTorch DeepPacket-style CNN used for the main attack model.
- `src/train_classifier.py`: train the ByteCNN baseline. It now defaults to `--device cuda` and raises an error if CUDA is requested but unavailable.
- `src/train_deeppacket.py`: train the DeepPacket-style model. It now defaults to `--device cuda` and raises an error if CUDA is requested but unavailable.
- `results/summary.md`: tracked summary of selected experiment results that are safe to upload.
- `results/metrics/*.json`: tracked metric snapshots copied out of local runs.

## Dataset and Classes

The current local experiments use the uploaded directory:

- `/home/xuke/lpf/dataset/NonVPN-PCAPs-01`

The active class set is:

- `aim_chat`
- `email`
- `facebook_audio`
- `facebook_video`
- `facebook_chat`

`src/labeling.py` maps filenames with prefixes such as `aimchat*`, `email*`, `facebook_audio*`, `facebook_video*`, and `facebookchat*` into these five labels.

## Environment Setup

The repository includes both:

- [`requirements.txt`](./requirements.txt)
- [`environment.yml`](./environment.yml)

The completed local run used the already-created conda environment `lpftorch2.0`.

Activate it with:

```bash
source ~/.bashrc
conda activate lpftorch2.0
cd /home/xuke/lpf/encrypted_traffic_defense
```

## Local GPU Run Procedure

### 1. Build the header + encrypted-payload dataset

This is the main dataset used for the best local result:

```bash
source ~/.bashrc
conda activate lpftorch2.0
cd /home/xuke/lpf/encrypted_traffic_defense

python -m src.build_packet_dataset \
  --input-dir /home/xuke/lpf/dataset/NonVPN-PCAPs-01 \
  --output-dir ./data/processed_packet_256_1000_real \
  --packet-bytes 256 \
  --max-packets-per-file 1000 \
  --seed 42
```

The generated dataset metadata is stored at:

```text
/home/xuke/lpf/encrypted_traffic_defense/data/processed_packet_256_1000_real/metadata.json
```

That local dataset contains:

- `num_samples = 17469`
- `packet_bytes = 256`
- `max_packets_per_file = 1000`

### 2. Train the DeepPacket-style model on GPU

```bash
source ~/.bashrc
conda activate lpftorch2.0
cd /home/xuke/lpf/encrypted_traffic_defense

python -m src.train_deeppacket \
  --data-dir ./data/processed_packet_256_1000_real \
  --device cuda \
  --epochs 12 \
  --batch-size 128 \
  --dense-dims 600 500 400 300 200 100 50 \
  --output-dir ./data/models_deeppacket_packet256_1000_real_e12
```

### 3. Read the saved outputs

Checkpoint:

```text
/home/xuke/lpf/encrypted_traffic_defense/data/models_deeppacket_packet256_1000_real_e12/deeppacket_cnn.pt
```

Metrics:

```text
/home/xuke/lpf/encrypted_traffic_defense/data/models_deeppacket_packet256_1000_real_e12/metrics.json
```

## Local Result Summary

The best completed local run on this machine is:

- input mode: `header + encrypted-payload`
- model: `DeepPacket-style CNN`
- dataset: `processed_packet_256_1000_real`
- device: `cuda`
- epochs: `12`
- test accuracy: `0.8813429988553987`
- best validation accuracy: `0.8702290076335878`

This result comes from the local file:

```text
/home/xuke/lpf/encrypted_traffic_defense/data/models_deeppacket_packet256_1000_real_e12/metrics.json
```

## Additional Commands

### Build the payload-only dataset

```bash
python -m src.build_dataset \
  --input-dir /home/xuke/lpf/dataset/NonVPN-PCAPs-01 \
  --output-dir ./data/processed \
  --payload-bytes 128 \
  --max-packets-per-file 500 \
  --seed 42
```

### Train the ByteCNN baseline on GPU

```bash
python -m src.train_classifier \
  --data-dir ./data/processed \
  --device cuda \
  --epochs 10 \
  --batch-size 256 \
  --output-dir ./data/models
```

### Train the 1500-byte packet variant

```bash
python -m src.train_deeppacket \
  --data-dir ./data/processed_packet_1500_500 \
  --device cuda \
  --epochs 10 \
  --batch-size 96 \
  --dense-dims 600 500 400 300 200 100 50 \
  --output-dir ./data/models_deeppacket_packet1500_500_e10
```

## GPU Notes

- `src/train_classifier.py` and `src/train_deeppacket.py` default to `--device cuda`.
- If `--device cuda` is requested and CUDA is unavailable, training now fails fast instead of silently falling back to CPU.
- Use `--device auto` only when fallback behavior is actually desired.

## Notes

- The local `data/` directory is intentionally ignored by Git except for the specific tracked artifacts that were already present in this repository.
- Packet bytes are converted to fixed-length arrays with truncation and zero padding.
- `src/train_deeppacket.py` is a PyTorch implementation of the DeepPacket-style CNN branch adapted to the current five-class setup.
