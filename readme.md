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


---


### ⚙️ Hyperparameter Settings

| Item                    | AdamW Configuration                | Muon Configuration                  |
| ----------------------- | ---------------------------------- | ----------------------------------- |
| Model                   | `bert-base-uncased`                | `bert-base-uncased`                 |
| Dataset                 | GLUE `sst2`                        | GLUE `sst2`                         |
| Max Sequence Length     | 128                                | 128                                 |
| Batch Size (train/eval) | 32 / 8                             | 32 / 8                              |
| Optimizer               | AdamW                              | SingleDeviceMuonWithAuxAdam         |
| Learning Rate           | 5e-5 (uniform for all parameters)  | 2e-4 (hidden layers), 5e-5 (others) |
| Weight Decay            | 0.01                               | 0.01                                |
| Number of Epochs        | 3                                  | 3                                   |
| Scheduler               | Linear scheduler (10 warmup steps) | Linear scheduler (10 warmup steps)  |
| Seed                    | 42                                 | 42                                  |
| Evaluation Strategy     | Every 10 steps (`eval_steps=10`)   | Every 10 steps (`eval_steps=10`)    |
| Saving Strategy         | Save per epoch                     | Save per epoch                      |

💡 **Key differences of Muon optimizer:**

* Applies **Muon only to hidden layer parameters** with 2 or more dimensions (`lr=2e-4`)
* Uses **AdamW as an auxiliary optimizer** for all other parameters (`lr=5e-5`, `betas=(0.9, 0.95)`)

---

### 📌 Additional Notes

* Muon is applied **only to parameters with two or more dimensions**, while components such as LayerNorm and Bias are still optimized using AdamW.

