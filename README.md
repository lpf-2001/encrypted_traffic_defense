# Encrypted Traffic Defense

Reversible `payload-only` traffic morphing for misleading encrypted-traffic classifiers in a controlled two-endpoint deployment setting.

面向加密流量分类防御的可逆 `payload-only` 扰动研究代码库。目标是在业务可用、数据包正常转发、接收端可在协议解析前完整复原的前提下，稳定误导基于 `payload` 的流量分类器。

## Overview | 项目概述

This repository contains the current offline research pipeline for encrypted-traffic defense under a restricted but practically meaningful threat model:

- the attacker is a `black-box` classifier,
- the attacker sees `payload bytes only`,
- side-channel features such as packet length, timing, and direction statistics are currently out of scope,
- both protected endpoints are deployable and can run a local proxy / sidecar / overlay-tunnel style component.

本仓库实现的是论文当前阶段的 `离线验证 + 可部署原型前置代码`。核心场景是：

- 攻击者是 `黑盒` 模型，
- 攻击者只看 `payload 字节序列`，
- 暂不考虑包长、时序等侧信道，
- 防御双方端点可控，可通过本地代理、sidecar、透明转发或 overlay tunnel 部署。

## Research Goal | 研究目标

We study whether a defender can modify encrypted payload bytes in a `reversible` manner so that:

1. packets remain forwardable,
2. the receiver can restore the original encrypted payload before application parsing,
3. business semantics are preserved,
4. payload-based classifiers are misled at low perturbation cost.

我们关注的问题是：能否在 `完全可逆`、`低开销`、`不破坏业务语义` 的条件下，仅通过修改加密流量的 `payload`，让基于 `payload` 的流量分类器稳定失效。

## Main Defense | 核心防御方法

Current main method:

- `saliency-guided-xor-shuffle`

Pipeline:

1. train a surrogate `DeepPacket`-style classifier on clean payloads,
2. compute payload block saliency,
3. select the most salient blocks under a perturbation budget,
4. apply a keyed reversible `xor + block shuffle` transform only to those blocks.

当前主方法流程：

1. 用干净样本训练 `DeepPacket` 风格替代模型，
2. 计算 payload 分块显著性，
3. 在预算约束下选取最重要的块，
4. 仅对这些块施加 `可逆 XOR + 分块置换`。

## Threat Model | 威胁模型

### Attacker

- black-box encrypted-traffic classifier
- input: raw payload byte sequence
- inference: offline by default, but the defense is designed to remain meaningful for online settings with endpoint control
- no adversarial training

### Defender

- controls both endpoints
- may deploy a local proxy, sidecar, local VPN, or overlay tunnel
- may perturb payload before it enters the normal protocol stack
- may restore the original encrypted payload before the receiver parses it

### Out of Scope

- packet length side channels
- inter-packet timing
- burst patterns
- adaptive adversarial retraining

## Implemented Attack Models | 已实现攻击模型

The repository now includes multiple architecture-diverse attack models:

- `DeepPacket`-style `1D-CNN`
- `ET-BERT`-style hex-token Transformer
- `BiGRU` byte-sequence classifier
- `byte n-gram + Linear SVM`

这样做的目的不是单纯堆模型数量，而是覆盖不同归纳偏置：

- `CNN`
- `Transformer`
- `RNN`
- `传统机器学习`

See [docs/ATTACK_MODELS.md](docs/ATTACK_MODELS.md).

For deployment interpretation and prototype planning, see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Current Results | 当前结果

Main completed setting:

- dataset: `USTC-TFC2016`
- payload length: `1500`
- max packets per class: `1000`
- edit fraction: `0.25`
- block size: `16`
- seed: `42`

### Main defense under different attack models

| Attack Model | Clean Acc | Morphed Acc | ASR |
|---|---:|---:|---:|
| DeepPacket | 0.9540 | 0.2160 | 0.7741 |
| ET-BERT `mini` | 0.9515 | 0.1155 | 0.8807 |
| BiGRU | 0.9485 | 0.1195 | 0.8777 |
| Byte N-Gram Linear SVM | 0.9085 | 0.3895 | 0.5861 |

Interpretation:

- `clean accuracy`: attack-model accuracy on clean payloads
- `morphed accuracy`: attack-model accuracy after defense perturbation, lower is better for the defender
- `ASR`: fraction of clean-correct samples that become wrong after perturbation, higher is better for the defender

详细结果见 [results/summary.md](results/summary.md) 和 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## Repository Layout | 目录结构

```text
encrypted_traffic_defense/
├── docs/
│   ├── ATTACK_MODELS.md
│   ├── DEPLOYMENT.md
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

## Installation | 环境安装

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

### Optional ET-BERT environment

```bash
conda env create -f envs/et_bert.yml -p ./.conda-envs/et-bert
conda activate ./.conda-envs/et-bert
```

Note:

- `ET-BERT` evaluation additionally needs a local ET-BERT vocabulary and config file.
- The current repository integrates an `ET-BERT-style` evaluation path. Do not claim official pretrained checkpoint usage unless one is actually added.

## Quick Start | 快速开始

Assume:

```bash
export DATASET_DIR=/path/to/USTC-TFC2016
```

### 1. Inspect captures

```bash
PYTHONPATH=src python3 -m rdpg.cli inspect --input "$DATASET_DIR"
```

### 2. Run the DeepPacket baseline

```bash
PYTHONPATH=src python3 -m rdpg.cli run-deeppacket \
  --dataset "$DATASET_DIR" \
  --output-dir ./out/ustc_deeppacket \
  --key rdpg-demo-key \
  --fixed-length 1500 \
  --max-packets-per-class 1000 \
  --epochs 8
```

### 3. Run the saliency-guided defense

```bash
PYTHONPATH=src python3 -m rdpg.cli run-saliency-defense \
  --dataset "$DATASET_DIR" \
  --output-dir ./out/saliency_highacc \
  --key rdpg-demo-key \
  --block-size 16 \
  --edit-fraction 0.25 \
  --fixed-length 1500 \
  --max-packets-per-class 1000 \
  --epochs 8 \
  --seed 42
```

### 4. Evaluate additional attack models on the same artifact

ET-BERT:

```bash
bash scripts/run_et_bert_attack.sh \
  ./out/saliency_highacc/evaluation_data.npz \
  ./out/et_bert_attack
```

BiGRU:

```bash
bash scripts/run_bigru_attack.sh \
  ./out/saliency_highacc/evaluation_data.npz \
  ./out/bigru_attack
```

N-gram SVM:

```bash
bash scripts/run_ngram_svm_attack.sh \
  ./out/saliency_highacc/evaluation_data.npz \
  ./out/ngram_svm_attack
```

### 5. Build the final comparison table

```bash
python3 scripts/build_attack_model_summary.py
```

## Deployment Interpretation | 部署含义

This repository is not yet the final online tunnel prototype, but its defense logic is designed for a deployment story where:

1. the sender-side proxy morphs the outer protected payload,
2. intermediate devices only forward packets and do not need to understand the transform,
3. the receiver-side proxy restores the original encrypted payload before further parsing,
4. the application then processes the restored traffic normally.

这正对应论文里更容易自洽的“`受保护端点之间的 overlay tunnel / 双端代理`”场景，而不是要求公网第三方服务器直接理解你的扰动。

更完整的部署边界、组件职责、原型阶段规划见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。

## What Is Tracked in Git | 仓库中保留什么

The repository tracks:

- source code,
- scripts,
- environment files,
- experiment documentation,
- compact result summaries.

The repository does not track:

- large local `out/` artifacts,
- model checkpoints,
- local caches,
- temporary environments.

## Limitations | 当前局限

- side channels are not yet modeled,
- no adaptive adversarial retraining yet,
- current repository focuses on offline validation rather than the full online prototype,
- ET-BERT integration is config-driven and local-resource dependent.

## Suggested Citation Note | 引用说明建议

If this repository is used in a paper draft, describe it conservatively as:

> a research codebase for reversible payload morphing against payload-only encrypted-traffic classifiers under a controlled two-endpoint deployment model

不要把当前实现写成“已完成通用互联网场景部署”，也不要把本地 ET-BERT 风格实验写成“官方预训练 ET-BERT 完整复现”，除非后续确实补齐。
