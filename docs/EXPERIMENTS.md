# Experiments

## Scope

This repository currently supports offline packet-level experiments built on top of local PCAP files. The codebase is organized around a simple pipeline:

1. parse packets from PCAP/PCAPNG files
2. define a simulated encryption process `B`
3. serialize fixed-length packet inputs
4. train attacker models on those inputs

## Definitions

### Simulated Encryption Process `B`

`B` is implemented in [`src/crypto_sim.py`](../src/crypto_sim.py).

- The payload is encrypted with AES-CTR
- A fixed experiment key is used
- The nonce is derived from `source_name + packet_index`
- The transformation is length-preserving

This design is intended for controlled offline experiments, not for protocol-accurate replay of TLS or Tor.

## Input Modes

### Payload-only

Implemented through [`src/build_dataset.py`](../src/build_dataset.py).

- Extract only `TCP payload`
- Apply `B(payload)`
- Pad or truncate to a fixed byte length

This setting isolates the attacker to encrypted content bytes only.

### Header + Encrypted Payload

Implemented through [`src/build_packet_dataset.py`](../src/build_packet_dataset.py).

- Extract packet bytes from the IP layer onward
- Keep the IP/TCP header unencrypted
- Encrypt only the `TCP payload`
- Rebuild the packet bytes with encrypted payload
- Pad or truncate to a fixed packet length

This setting is closer to realistic packet classification because the attacker sees visible headers plus encrypted content.

## Models

### ByteCNN Baseline

Implemented in [`src/models/byte_cnn.py`](../src/models/byte_cnn.py).

- Embedding-based byte sequence encoder
- 1D convolutions + adaptive pooling
- Lightweight baseline for encrypted payload classification

### DeepPacket-style CNN

Implemented in [`src/models/deeppacket_cnn.py`](../src/models/deeppacket_cnn.py).

This is a PyTorch port of the CNN branch in the original TensorFlow/Keras `deeppacket` code:

- `Conv1d(1 -> 200, kernel=5)`
- `Conv1d(200 -> 100, kernel=4)`
- `MaxPool1d(2)`
- deep fully connected stack

The architecture is adapted only where necessary:

- input length is inferred from the dataset
- output size matches the current number of classes

## Current Dataset Split

Classes:

- `aim_chat`
- `email`
- `facebook_audio`
- `facebook_video`
- `facebook_chat`

Typical split used in the current code:

- train: 70%
- valid: 15%
- test: 15%

## Reproducibility Notes

- The code runs on CPU by default and will use MPS/CUDA only if available.
- Generated `data/` artifacts are not committed to Git.
- Uploaded experiment summaries are copied into [`results/`](../results).
