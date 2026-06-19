#!/usr/bin/env ./venv/bin/python3
"""
MLX-VLM LoRA fine-tuning launcher.
Patches mlx_vlm.lora.main to use load_dataset('json') for our local JSONL.
"""
import sys, os, argparse, types

# ── Config ──────────────────────────────────────────────────────────────────
MODEL       = "mlx-community/Qwen2-VL-2B-Instruct-bf16"
JSONL_FILE  = "data/train.jsonl"
BATCH_SIZE  = 2
LORA_RANK   = 4
LORA_ALPHA  = 16
ITERS       = 200
OUTPUT_PATH = "checkpoints/qwen2vl_coco_lora/adapters.safetensors"

os.makedirs("checkpoints/qwen2vl_coco_lora", exist_ok=True)
print(f"Starting MLX LoRA fine-tuning...\n  Model: {MODEL}\n  Iters: {ITERS}\n")

# ── Patch load_dataset so 'json' loader is used ─────────────────────────────
from datasets import load_dataset as _original_load_dataset

def _patched_load_dataset(path, config=None, split="train", **kwargs):
    print(f"[patch] Loading local JSONL: {JSONL_FILE}  split={split}")
    return _original_load_dataset("json", data_files=JSONL_FILE, split=split)

import mlx_vlm.lora as lora_mod
lora_mod.load_dataset = _patched_load_dataset

# ── Build args namespace ─────────────────────────────────────────────────────
args = argparse.Namespace(
    model_path               = MODEL,
    dataset                  = JSONL_FILE,
    split                    = "train",
    dataset_config           = None,
    image_resize_shape       = None,
    custom_prompt_format     = None,
    learning_rate            = 5e-6,
    batch_size               = BATCH_SIZE,
    iters                    = ITERS,
    epochs                   = None,
    steps_per_report         = 10,
    steps_per_eval           = 200,
    steps_per_save           = 100,
    val_batches              = 0,
    max_seq_length           = 1024,
    grad_checkpoint          = True,
    grad_clip                = 1.0,
    train_on_completions     = True,
    gradient_accumulation_steps = 1,
    assistant_id             = 77091,
    lora_rank                = LORA_RANK,
    lora_alpha               = LORA_ALPHA,
    lora_dropout             = 0.0,
    train_mode               = "sft",
    beta                     = 0.1,
    eps                      = 1e-8,
    output_path              = OUTPUT_PATH,
    adapter_path             = None,
    full_finetune            = False,
    train_vision             = False,
)

lora_mod.main(args)
print(f"\nDone. Adapter saved to {OUTPUT_PATH}")
