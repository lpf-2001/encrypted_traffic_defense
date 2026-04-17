# Encrypted Traffic Lab

Offline research project for:

1. extracting TCP payload packets from `NonVPN-PCAPs-01`
2. simulating an encryption process `B`
3. training a packet-content classifier on encrypted payload bytes

This project intentionally stops at offline classification and evaluation. It does not implement any evasion or perturbation pipeline.

## Dataset

Source directory:

- `/Users/lipingfan/研究生/实验/数据集/NonVPN-PCAPs-01`

Application classes used in this project:

- `aim_chat`
- `email`
- `facebook_audio`
- `facebook_video`
- `facebook_chat`

## Environment

Local conda prefix environment:

- `/Users/lipingfan/研究生/实验/数据集/lpf`

Activate it with:

```bash
conda activate /Users/lipingfan/研究生/实验/数据集/lpf
```

## Workflow

Build the encrypted packet dataset:

```bash
python -m src.build_dataset \
  --input-dir /Users/lipingfan/研究生/实验/数据集/NonVPN-PCAPs-01 \
  --output-dir /Users/lipingfan/研究生/实验/数据集/encrypted_traffic_lab/data/processed \
  --max-packets-per-file 2000 \
  --payload-bytes 256
```

Build the header + encrypted-payload packet dataset:

```bash
python -m src.build_packet_dataset \
  --input-dir /Users/lipingfan/研究生/实验/数据集/NonVPN-PCAPs-01 \
  --output-dir /Users/lipingfan/研究生/实验/数据集/encrypted_traffic_lab/data/processed_packet \
  --max-packets-per-file 500 \
  --packet-bytes 256
```

Train the classifier:

```bash
python -m src.train_classifier \
  --data-dir /Users/lipingfan/研究生/实验/数据集/encrypted_traffic_lab/data/processed \
  --epochs 10 \
  --batch-size 256
```

Train the DeepPacket-style PyTorch attacker model:

```bash
python -m src.train_deeppacket \
  --data-dir /Users/lipingfan/研究生/实验/数据集/encrypted_traffic_lab/data/processed_packet \
  --epochs 12 \
  --batch-size 128
```

## Notes

- The simulated encryption uses AES-CTR with a fixed experiment key and per-sample nonce derived from packet metadata.
- Packet inputs are length-preserving encrypted TCP payloads truncated or padded to a fixed byte length.
- The training task is packet-level closed-set classification on encrypted payload content.
- `src.train_deeppacket` is a PyTorch port of the CNN branch in `/Users/lipingfan/研究生/实验/RDPG/deeppacket`, adapted to the local encrypted dataset.
