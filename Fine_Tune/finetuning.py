"""finetuning.py

QLoRA fine-tuning of Qwen2.5-3B-Instruct on Nepali curriculum QA.
Hardware:
    RTX 4090 24GB VRAM (or Colab GPU)
Environment:
    Conda env: nepali-rag
First run:
    max_steps=5
After sanity check succeeds:
    comment out max_steps=5
    use num_train_epochs=3
"""

import os

# -----------------------------------------------------------------------
# CUDA memory configuration
# -----------------------------------------------------------------------
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
)
from trl import SFTConfig, SFTTrainer

# =======================================================================
# 1. Paths
# =======================================================================
DATA_DIR = "data/chatml_splits"
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
OUTPUT_DIR = "models/qwen2.5-3b-nepali"


# =======================================================================
# 2. Load JSONL data
# =======================================================================
def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    train_examples = load_jsonl(f"{DATA_DIR}/train.jsonl")
    val_examples = load_jsonl(f"{DATA_DIR}/val.jsonl")

    print("=" * 70)
    print("DATASET")
    print("=" * 70)
    print(f"Train examples: {len(train_examples)}")
    print(f"Val examples:   {len(val_examples)}")

    train_dataset = Dataset.from_list(train_examples)
    val_dataset = Dataset.from_list(val_examples)

    # ===================================================================
    # 3. Load tokenizer
    # ===================================================================
    print("\n" + "=" * 70)
    print("TOKENIZER")
    print("=" * 70)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )

    # Qwen normally already has a pad token, but make sure one exists.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Tokenizer loaded: {MODEL_NAME}")
    print(f"Pad token: {tokenizer.pad_token}")

    # ===================================================================
    # 4. 4-bit BitsAndBytes configuration
    # ===================================================================
    print("\n" + "=" * 70)
    print("4-BIT QUANTIZATION")
    print("=" * 70)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # ===================================================================
    # 5. Load Qwen2.5-3B
    # ===================================================================
    print("\n" + "=" * 70)
    print("LOADING MODEL")
    print("=" * 70)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    print(f"Memory footprint: {model.get_memory_footprint() / 1e9:.2f} GB")

    # Important when using gradient checkpointing
    model.config.use_cache = False

    # ===================================================================
    # 6. Prepare model for QLoRA
    # ===================================================================
    print("\n" + "=" * 70)
    print("PREPARING QLORA")
    print("=" * 70)
    model = prepare_model_for_kbit_training(model)

    # ===================================================================
    # 7. LoRA configuration
    # ===================================================================
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    print("\nTrainable parameters:")
    model.print_trainable_parameters()

    # ===================================================================
    # 8. Training configuration
    # ===================================================================
    print("\n" + "=" * 70)
    print("TRAINING CONFIGURATION")
    print("=" * 70)
    training_args = SFTConfig(
        # Output
        output_dir=OUTPUT_DIR,
        # Batch / gradient accumulation
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        # Training
        num_train_epochs=3,
        learning_rate=2e-4,
        warmup_steps=1,
        weight_decay=0.01,
        # Sequence length
        max_length=6144,
        # Precision / memory
        bf16=True,
        gradient_checkpointing=True,
        # Optimizer
        optim="paged_adamw_8bit",
        # Evaluation
        eval_strategy="steps",
        eval_steps=100,
        # Checkpoints
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        # Logging
        logging_strategy="steps",
        logging_steps=10,
        # Best checkpoint
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # Loss
        assistant_only_loss=True,
        loss_type="nll",
        # Reproducibility
        seed=42,
        # Reporting
        report_to="none",
    )

    # ===================================================================
    # 9. Build trainer
    # ===================================================================
    print("\n" + "=" * 70)
    print("BUILDING TRAINER")
    print("=" * 70)
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=3,
                early_stopping_threshold=0.0,
            )
        ],
    )

    # ===================================================================
    # 10. Train and save adapter
    # ===================================================================
    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)
    trainer.train()

    print("\n" + "=" * 70)
    print("TRAINING FINISHED")
    print("=" * 70)
    print(f"\nBest checkpoint:\n{trainer.state.best_model_checkpoint}")
    print(f"\nBest validation loss:\n{trainer.state.best_metric}")

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nModel/adapter saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()