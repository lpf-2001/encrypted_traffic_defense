# Results Summary

Current formal comparison focuses on the high-accuracy `USTC-TFC2016` setting with:

- fixed length `1500`
- max packets per class `1000`
- seed `42`
- edit fraction `0.25`
- block size `16`

## Main Defense

- `saliency-guided-xor-shuffle`

## DeepPacket

- clean `0.9540`
- morphed `0.2160`
- ASR `0.7741`
- touched ratio `0.2453`

Baselines:

- `sparse-pad`: morphed `0.8530`, ASR `0.1074`
- `sparse-xor-shuffle`: morphed `0.8775`, ASR `0.0802`

## ET-BERT (`mini_config.json`)

- clean `0.9515`
- morphed `0.1155`
- ASR `0.8807`
- touched ratio `0.2453`

Baselines:

- `sparse-pad`: morphed `0.8430`, ASR `0.1151`
- `sparse-xor-shuffle`: morphed `0.8435`, ASR `0.1151`

## BiGRU

Validated on the main saliency artifact:

- clean `0.9485`
- morphed `0.1195`
- ASR `0.8777`

## Byte N-Gram Linear SVM

- clean `0.9085`
- morphed `0.3895`
- ASR `0.5861`

Baselines:

- `sparse-pad`: morphed `0.8655`, ASR `0.0699`
- `sparse-xor-shuffle`: morphed `0.8770`, ASR `0.0512`

## Short Takeaway

At nearly identical perturbation cost, the saliency-guided reversible defense remains substantially stronger than the two sparse random baselines across:

- DeepPacket,
- ET-BERT,
- BiGRU,
- byte n-gram Linear SVM.
