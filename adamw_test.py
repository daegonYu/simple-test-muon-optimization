import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, get_scheduler, set_seed
)
from sklearn.metrics import accuracy_score

set_seed(42)
    

# [1] metric 함수 정의
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc}

# [2] 데이터셋 전처리
model_ckpt = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_ckpt)
dataset = load_dataset("glue", "sst2")

def preprocess(example):
    return tokenizer(example["sentence"], truncation=True, padding="max_length", max_length=128)

encoded = dataset.map(preprocess, batched=True)
encoded.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
train_dataset = encoded["train"]
eval_dataset = encoded["validation"]

# [3] 학습 스텝 수 계산 (공통)
train_batch_size = 32
num_train_epochs = 3
train_steps = (len(train_dataset) // train_batch_size) * num_train_epochs

from torch.optim import AdamW

# 모델
model_adamw = AutoModelForSequenceClassification.from_pretrained(model_ckpt, num_labels=2)

# Optimizer & Scheduler
optimizer_adamw = AdamW(model_adamw.parameters(), lr=5e-5, weight_decay=0.01)
lr_scheduler_adamw = get_scheduler(
    "linear", optimizer=optimizer_adamw,
    num_warmup_steps=10,
    num_training_steps=train_steps
)

# TrainingArguments
args_adamw = TrainingArguments(
    output_dir="./results_adamw",
    per_device_train_batch_size=train_batch_size,
    per_device_eval_batch_size=8,
    num_train_epochs=num_train_epochs,
    eval_strategy="steps",
    eval_steps=10,
    logging_steps=1,
    save_strategy="epoch",
    logging_dir="./logs_adamw",
    # report_to="wandb",
    seed=42,
)

# Trainer
trainer_adamw = Trainer(
    model=model_adamw,
    args=args_adamw,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    optimizers=(optimizer_adamw, lr_scheduler_adamw),
    compute_metrics=compute_metrics
)

# wandb 시작 및 학습
trainer_adamw.train()
