# Result Summary

This directory contains uploaded summaries of selected local experiments. The raw `.npy` datasets and `.pt` checkpoints are intentionally excluded from Git tracking.

## Uploaded Experiments

| Experiment | Input Mode | Input Length | Model | Epochs | Test Accuracy |
| --- | --- | ---: | --- | ---: | ---: |
| `payload_only_deeppacket_dp128_500_origfc` | payload-only | 128 | DeepPacket-style CNN | 6 | 0.3886 |
| `header_payload_deeppacket_packet256_500` | header + encrypted payload | 256 | DeepPacket-style CNN | 6 | 0.7945 |
| `header_payload_deeppacket_packet1500_500_e10` | header + encrypted payload | 1500 | DeepPacket-style CNN | 10 | 0.7779 |
| `payload_only_bytecnn_smoke` | payload-only | 128 | ByteCNN | 2 | 0.3130 |

## Main Observation

Under the current simulated encryption setting:

- `payload-only` classification is much harder
- keeping IP/TCP headers visible raises accuracy substantially
- the best uploaded result is the `256-byte` full-packet variant with `test_acc = 0.7945`

## Metric Files

See:

- [`results/metrics/payload_only_deeppacket_dp128_500_origfc.json`](./metrics/payload_only_deeppacket_dp128_500_origfc.json)
- [`results/metrics/header_payload_deeppacket_packet256_500.json`](./metrics/header_payload_deeppacket_packet256_500.json)
- [`results/metrics/header_payload_deeppacket_packet1500_500_e10.json`](./metrics/header_payload_deeppacket_packet1500_500_e10.json)
- [`results/metrics/payload_only_bytecnn_smoke.json`](./metrics/payload_only_bytecnn_smoke.json)
