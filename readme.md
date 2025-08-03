# 🤖 Muon Optimizer + HuggingFace Trainer (Single GPU)

**Muon** is a state-of-the-art optimization technique that augments traditional SGD + Momentum updates with **Newton-Schulz-based orthogonalization**.
Notably, it gained significant attention by being used in training the **Kimi K2** model, which was trained on trillions of tokens.
Instead of simply replacing AdamW, Muon was introduced as a **hybrid structure**, applying Muon only to hidden layer weights while continuing to use AdamW elsewhere.

* ✅ Hidden layer weights → Muon (parameters with 2 or more dimensions)
* ✅ Biases, LayerNorm, Embeddings, Output heads → AdamW

📄 Original implementation: [Muon GitHub Repository](https://github.com/KellerJordan/Muon/tree/master)

📖 Kimi.ai Tech Report: [arXiv:2502.16982](https://arxiv.org/abs/2502.16982v1)

🧵 Design Philosophy: [Kimi Moonshot / Jianlin Su on X](https://x.com/Kimi_Moonshot/status/1897929976948965870)

---

## 🔍 Repository Introduction

This repository contains experimental code integrating the **Muon Optimizer** with Hugging Face’s `Trainer`. It optimizes hidden layers using Muon and applies AdamW to other parameters.
The optimizer provided, `SingleDeviceMuonWithAuxAdam`, is specifically customized to be executable in a single-GPU environment.

It is designed to demonstrate improvements in performance and stability compared to training exclusively with AdamW.

---

## 🚀 How to Run

This repository is based on Hugging Face’s documented example for [`sequence_classification`](https://huggingface.co/docs/transformers/tasks/sequence_classification).
It trains a BERT model using the GLUE SST-2 dataset.

### 🔧 Installation

```bash
bash install.sh
```

### Run

```bash
# test adamw
python adamw_test.py
# test muon
python muon_test.py
```