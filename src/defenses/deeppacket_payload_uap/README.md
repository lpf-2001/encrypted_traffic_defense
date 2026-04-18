# DeepPacket Payload UAP

This folder contains a payload-only universal perturbation pipeline for the DeepPacket classifier.

The perturbation does not assume any specific encryption scheme. Instead, it works from observed payload-byte distributions:

- locate TCP payload starts for each fixed-length packet sample
- measure which payload-relative byte positions are most class-discriminative
- replace a small number of those positions with the same consensus byte in every packet

This makes different traffic classes look more similar at the most informative payload locations while keeping the number of modified bytes small.

Main entrypoint:

- `python3 -m src.defenses.deeppacket_payload_uap.pipeline`

Outputs:

- a perturbed dataset directory with `x/y/len/src_{split}.npy`
- `perturbation.json` with selected payload-relative offsets and replacement bytes
- `metrics.json` with clean-vs-perturbed DeepPacket evaluation results
