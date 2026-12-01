# Nepali Curriculum QA Fine-Tuning (Qwen2.5-3B-Instruct + QLoRA)

This repository contains the data preparation, QLoRA fine-tuning, and evaluation pipeline for adapting **[Qwen/Qwen2.5-3B-Instruct](https://www.google.com/url?q=https%3A%2F%2Fhuggingface.co%2FQwen%2FQwen2.5-3B-Instruct)** to Grade 9–10 Nepali curriculum question answering using **[TRL](https://github.com/huggingface/trl)** and PEFT.

---

## Pipeline Overview

1. **Data Preparation (`prepare_data.py`)**
   - Loads `dineshkarki/textbook-qa-nepali-reasoning` (`5,196` total rows).
   - Filters to **Grades 9 and 10** (`2,238` rows), removes **Math / Optional Maths / Economics** variants (`550` rows dropped), and normalizes subject aliases (`nepali` → `Nepali`, `social` → `Social_Studies`, `health` → `Health_and_Physical_Education`), leaving **`1,688` rows**.
   - Performs a stratified **80 / 10 / 10** split (`1,350` train / `169` val / `169` test rows).
   - Expands multi-turn `conversations` into individual `(user, assistant)` ChatML QA examples (`3,995` train / `503` val / `501` test) while stripping `<think>...</think>` reasoning blocks from assistant responses.
   - Tokenizes with the `Qwen/Qwen2.5-3B-Instruct` chat template and filters sequences to **`MAX_SEQ_LENGTH = 6144`** (retaining `96.3%` of expanded train examples).

2. **QLoRA Fine-Tuning (`finetuning.py`)**
   - Loads the base model in **4-bit NF4** (`bnb_4bit_compute_dtype=torch.bfloat16`, double quantization enabled) via `BitsAndBytesConfig`.
   - Attaches a LoRA adapter (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`.
   - Trains with `SFTTrainer` / `SFTConfig` (`per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `learning_rate=2e-4`, `optim="paged_adamw_8bit"`, `assistant_only_loss=True`, `max_length=6144`, `num_train_epochs=3`, `seed=42`) with early stopping (`early_stopping_patience=3`) on `eval_loss`.

3. **Evaluation (`evaluate_finetuned.py`)**
   - Evaluates the fine-tuned adapter on the held-out test split (`481` examples) using deterministic decoding (`do_sample=False`, `repetition_penalty=1.05`, `max_new_tokens=2048`).
   - Computes **ROUGE-1**, **ROUGE-2**, **ROUGE-L**, **BLEU**, **METEOR**, and **BERTScore** (`lang="ne"`, `rescale_with_baseline=False`), saving predictions and metrics to `outputs/system1_finetuned/`.

---

## Dataset & Split Summary

| Stage | Train | Validation | Test | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Raw Filtered Rows** | `1,350` | `169` | `169` | Grade 9–10, non-Math/Economics (`1,688` total) |
| **Expanded QA Examples** | `3,995` | `503` | `501` | Multi-turn conversations split into individual QA pairs |
| **After `MAX_SEQ_LENGTH = 6144`** | **`3,847`** | **`492`** | **`481`** | Final ChatML JSONL splits in `data/chatml_splits/` |

---

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── prepare_data.py
├── finetuning.py
├── evaluate_finetuned.py
├── data/
│   ├── qa_splits/
│   └── chatml_splits/
├── models/
│   └── qwen2.5-3b-nepali/
└── outputs/
    └── system1_finetuned/

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt

### 2. Prepare the Dataset Splits

```bash
python prepare_data.py

### 3. Run QLoRA Fine-Tuning

```bash
python finetuning.py

### 4. Evaluate on the Test Set

```bash
python evaluate_finetuned.py


## Citation

This model is a fine-tuned version of [Qwen/Qwen2.5-3B-Instruct](https://www.google.com/url?q=https%3A%2F%2Fhuggingface.co%2FQwen%2FQwen2.5-3B-Instruct) trained on `dineshkarki/textbook-qa-nepali-reasoning` using [TRL](https://github.com/huggingface/trl) and PEFT.

If you use this fine-tuning setup or cite the training framework, please cite TRL:

```bibtex
@software{vonwerra2020trl,
  title   = {{TRL: Transformers Reinforcement Learning}},
  author  = {von Werra, Leandro and Belkada, Younes and Tunstall, Lewis and Beeching, Edward and Thrush, Tristan and Lambert, Nathan and Huang, Shengyi and Rasul, Kashif and Gallou{\'e}dec, Quentin},
  license = {Apache-2.0},
  url     = {https://github.com/huggingface/trl},
  year    = {2020}
}
