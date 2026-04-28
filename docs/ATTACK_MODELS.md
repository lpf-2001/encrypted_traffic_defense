# Attack Models

This project now evaluates the defense against multiple payload-only attack models with different inductive biases.

## 1. DeepPacket-style 1D-CNN

File:

- `src/rdpg/deeppacket.py`

Role:

- surrogate model for saliency computation,
- first formal attack model in the comparison.

Main result under the current high-accuracy setting:

- clean `0.9540`
- morphed `0.2160`
- ASR `0.7741`

## 2. ET-BERT-style Transformer

Files:

- `src/rdpg/hex_transformer.py`
- `src/rdpg/et_bert_attack.py`

Role:

- second formal attack model,
- architecture-diverse comparison against a tokenized Transformer.

Current formal setting:

- config: `mini_config.json`

Main result:

- clean `0.9515`
- morphed `0.1155`
- ASR `0.8807`

## 3. BiGRU Byte Sequence Classifier

File:

- `src/rdpg/bigru_attack.py`

Role:

- sequence-model attack with recurrent inductive bias,
- complements CNN and Transformer attack families.

Validated result on the main saliency artifact:

- sequence length `1500`
- clean `0.9485`
- morphed `0.1195`
- ASR `0.8777`

A faster `512`-byte version is also supported for CPU-heavy environments.

## 4. Byte N-Gram Linear SVM

File:

- `src/rdpg/ngram_svm_attack.py`

Role:

- traditional non-neural attack model,
- tests whether the defense only fools neural classifiers or also affects classic feature-based models.

Current setting:

- max bytes `512`
- n-gram range `(1, 2)`
- max features `50000`

Main result on the saliency artifact:

- clean `0.9085`
- morphed `0.3895`
- ASR `0.5861`

## Why This Set Matters

These attack models cover four distinct families:

- convolutional neural networks,
- Transformers,
- recurrent neural networks,
- traditional linear feature-based classifiers.

That makes the current evaluation significantly stronger than a single-model payload attack benchmark.
