"""
LoRA Fine-tuning: Mistral-7B-Instruct on Interview Q&A Dataset
Using: "ali-alkhars/interviews" from HuggingFace
Run: python train.py
"""

import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from transformers import Trainer

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_ID      = "mistralai/Mistral-7B-Instruct-v0.2"
DATASET_ID    = "ali-alkhars/interviews"          # ← replaced Falah dataset (removed from Hub)
OUTPUT_DIR    = "./mistral-lora-interview"
MAX_SEQ_LEN   = 512
BATCH_SIZE    = 1          # reduced for 12GB VRAM
GRAD_ACCUM    = 8          # effective batch = 8
EPOCHS        = 3
LR            = 2e-4

# ── 4-bit quantisation (QLoRA) ────────────────────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    llm_int8_enable_fp32_cpu_offload=True,
)

# ── Load tokenizer ────────────────────────────────────────────────────────────
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "right"

# ── Load model with memory limits for RTX 4070 (12GB) ────────────────────────
print("Loading Mistral-7B-Instruct (4-bit, GPU capped at 10GB)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="cuda:0",
    max_memory={0: "10GiB", "cpu": "30GiB"},
    trust_remote_code=True,
)
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False

# ── LoRA config ───────────────────────────────────────────────────────────────
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ── Dataset ───────────────────────────────────────────────────────────────────
print("Loading dataset...")
dataset = load_dataset(DATASET_ID, split="train")

# Print columns once so we can verify the field names
print(f"Dataset columns: {dataset.column_names}")
print(f"Sample row: {dataset[0]}")

def format_and_tokenize(sample):
    # Robust: handles question/Question/input and answer/Answer/output
    question = (
        sample.get("question") or
        sample.get("Question") or
        sample.get("input") or
        sample.get("prompt") or
        ""
    )
    answer = (
        sample.get("answer") or
        sample.get("Answer") or
        sample.get("output") or
        sample.get("response") or
        ""
    )
    text = (
        f"<s>[INST] You are an expert interview coach. "
        f"Answer the following interview question clearly and concisely.\n\n"
        f"Question: {question} [/INST] {answer} </s>"
    )
    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=MAX_SEQ_LEN,
        padding="max_length",
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

dataset   = dataset.map(format_and_tokenize, remove_columns=dataset.column_names)
split     = dataset.train_test_split(test_size=0.1, seed=42)
train_ds  = split["train"]
eval_ds   = split["test"]
print(f"Train: {len(train_ds)} | Eval: {len(eval_ds)}")

# ── Training args ─────────────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    fp16=False,
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=2,
    load_best_model_at_end=True,
    report_to="none",
    dataloader_pin_memory=False,
)

# ── Trainer (native HF — no trl dependency) ───────────────────────────────────
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        pad_to_multiple_of=8,
        return_tensors="pt",
        padding=True,
    ),
)

print("Starting LoRA fine-tuning...")
trainer.train()

# ── Save ──────────────────────────────────────────────────────────────────────
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n✓ LoRA adapter saved → {OUTPUT_DIR}")
print("  Now run: streamlit run app.py")
