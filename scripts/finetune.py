import gc
import time
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model


# ======================================================================
# Clear memory & set seed
# ======================================================================

gc.collect()
torch.cuda.empty_cache()
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

MODEL_ID = "Qwen/Qwen3.5-0.8B"
OUT_DIR = Path("/content/drive/MyDrive/benchmark_output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================================
# Load public dataset
# ======================================================================


try:
    ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
except Exception:
    ds = load_dataset("rotten_tomatoes")
train_ds = ds["train"].shuffle(seed=SEED).select(range(800))
test_ds = ds["test"].shuffle(seed=SEED).select(range(200))

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

def build_prompt(text: str) -> str:
    return (
        "Classify the sentiment of the movie review as 0 (Negative) or 1 (Positive).\n"
        f"Review: {text}\n"
        "Answer (0 or 1):"
    )


# ======================================================================
# Load model in float16
# ======================================================================


model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto",
)


# ======================================================================
# Benchmark
# ======================================================================


def evaluate_causal_classifier(eval_model, dataset_split, stage_name: str):
    eval_model.eval()
    texts = [str(x) for x in dataset_split["text"]]
    labels = [int(y) for y in dataset_split["label"]]

    id_0 = tokenizer.encode("0", add_special_tokens=False)[-1]
    id_1 = tokenizer.encode("1", add_special_tokens=False)[-1]

    preds, confs, latencies = [], [], []
    batch_size = 8

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        prompts = [build_prompt(t) for t in batch_texts]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=160).to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.inference_mode():
            logits = eval_model(**enc).logits[:, -1, :]
            pair_logits = torch.stack([logits[:, id_0], logits[:, id_1]], dim=-1)
            probs = torch.softmax(pair_logits.float(), dim=-1)
            batch_preds = torch.argmax(probs, dim=-1).cpu().tolist()
            batch_confs = torch.max(probs, dim=-1).values.cpu().tolist()

        if device.type == "cuda":
            torch.cuda.synchronize()
        per_ms = ((time.perf_counter() - t0) * 1000.0) / len(batch_texts)

        preds.extend(batch_preds)
        confs.extend(batch_confs)
        latencies.extend([per_ms] * len(batch_texts))

    summary = {
        "stage": stage_name,
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "f1_weighted": round(float(f1_score(labels, preds, average="weighted", zero_division=0)), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 3),
    }
    detail = pd.DataFrame({
        "stage": stage_name,
        "text_len_words": [len(t.split()) for t in texts],
        "is_correct": [int(p == y) for p, y in zip(preds, labels)],
        "confidence": [round(float(c), 4) for c in confs],
    })
    return summary, detail

summary_before, detail_before = evaluate_causal_classifier(model, test_ds, "Before Fine-Tuning")
print("BEFORE:", summary_before)


# ======================================================================
# Prepare tokenized data for Supervised Fine-Tuning + LoRA
# ======================================================================


tokenizer.padding_side = "right"

def tokenize_sft(example):
    prompt = build_prompt(example["text"])
    target = f" {example['label']}{tokenizer.eos_token}"
    prompt_ids = tokenizer(prompt, truncation=True, max_length=160, add_special_tokens=True)["input_ids"]
    target_ids = tokenizer(target, truncation=True, max_length=8, add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}

train_tok = train_ds.map(tokenize_sft, remove_columns=train_ds.column_names)
test_tok = test_ds.map(tokenize_sft, remove_columns=test_ds.column_names)

lora_cfg = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

train_args = TrainingArguments(
    output_dir="/content/qwen_lora_tmp",
    num_train_epochs=2,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    per_device_eval_batch_size=4,
    learning_rate=2e-4,
    eval_strategy="epoch",
    logging_strategy="epoch",
    save_strategy="no",
    fp16=True,
    seed=SEED,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=train_args,
    train_dataset=train_tok,
    eval_dataset=test_tok,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
)
trainer.train()


# ======================================================================
# Extract loss history
# ======================================================================


epoch_logs = {}
for row in trainer.state.log_history:
    if "epoch" in row:
        ep = int(round(row["epoch"]))
        epoch_logs.setdefault(ep, {"epoch": ep})
        if "loss" in row:
            epoch_logs[ep]["train_loss"] = round(float(row["loss"]), 4)
        if "eval_loss" in row:
            epoch_logs[ep]["val_loss"] = round(float(row["eval_loss"]), 4)
loss_df = pd.DataFrame(sorted(epoch_logs.values(), key=lambda x: x["epoch"]))

tokenizer.padding_side = "left"
summary_after, detail_after = evaluate_causal_classifier(model, test_ds, "After Fine-Tuning")
print("AFTER:", summary_after)


# ======================================================================
# Saving 3 CSV file
# ======================================================================


pd.DataFrame([summary_before, summary_after]).to_csv(OUT_DIR / "summary_benchmark.csv", index=False)
loss_df.to_csv(OUT_DIR / "loss_history.csv", index=False)
pd.concat([detail_before, detail_after], ignore_index=True).to_csv(OUT_DIR / "detail_benchmark.csv", index=False)

print("Selesai! CSV tersimpan di:", OUT_DIR)
