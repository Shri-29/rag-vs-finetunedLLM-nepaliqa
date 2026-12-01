"""eval_finetuned.py

Evaluation of Qwen/Qwen2.5-3B-Instruct + QLoRA fine-tuned adapter
on held-out Nepali curriculum QA test examples.

Run:
    python evaluate_finetuned.py

Outputs:
    <OUTPUT_DIR>/finetuned_predictions.jsonl
    <OUTPUT_DIR>/finetuned_metrics.json
"""

import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
import time
import nltk
import torch
from bert_score import BERTScorer
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from peft import PeftModel
from rouge_score import rouge_scorer
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

# =======================================================================
# 1. PATHS
# =======================================================================
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_PATH = "models/qwen2.5-3b-nepali"
TEST_PATH = "data/chatml_splits/test.jsonl"
OUTPUT_DIR = "outputs/system1_finetuned"
OUTPUT_PATH = f"{OUTPUT_DIR}/finetuned_predictions.jsonl"
METRICS_PATH = f"{OUTPUT_DIR}/finetuned_metrics.json"

# =======================================================================
# 2. EVALUATION SETTINGS
# =======================================================================
# Set to None to run on the FULL test set (481 examples).
# Set to a small int (e.g. 40) for a quick sanity/demo run.
MAX_TEST_EXAMPLES = None
BATCH_SIZE = 4

# Updated based on actual answer-length analysis on test.jsonl:
# 75th percentile of reference answers = ~2048 tokens.
MAX_NEW_TOKENS = 2048

# IMPORTANT: keep these generation settings identical across systems
# (baseline, fine-tuned, RAG, combined) for a fair comparison.
GENERATION_KWARGS = dict(
    do_sample=False,
    repetition_penalty=1.05,
)


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def extract_question_and_reference(example: dict) -> tuple[str | None, str | None]:
    question = None
    reference = None
    for message in example["messages"]:
        if message["role"] == "user":
            question = message["content"]
        elif message["role"] == "assistant":
            reference = message["content"]
    return question, reference


def make_prompt(question: str, tokenizer: AutoTokenizer) -> str:
    messages = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_batch(
    questions: list[str],
    model: PeftModel,
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> list[str]:
    prompts = [make_prompt(q, tokenizer) for q in questions]
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=6144,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            **GENERATION_KWARGS,
        )

    predictions: list[str] = []
    prompt_len = inputs["input_ids"].shape[1]  # left-padded, so uniform width
    for i in range(len(questions)):
        generated_tokens = outputs[i, prompt_len:]
        answer = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        predictions.append(answer.strip())
    return predictions


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load test data
    test_examples = load_jsonl(TEST_PATH)
    print("=" * 70)
    print("TEST DATA")
    print("=" * 70)
    print(f"Total test examples: {len(test_examples)}")
    if MAX_TEST_EXAMPLES is not None:
        test_examples = test_examples[:MAX_TEST_EXAMPLES]
    print(f"Evaluating: {len(test_examples)} examples")

    # 2. Load tokenizer
    print("\n" + "=" * 70)
    print("LOADING TOKENIZER")
    print("=" * 70)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    print("Tokenizer loaded.")
    print(f"Pad token: {tokenizer.pad_token}")

    # 3. Load base model in 4-bit
    print("\n" + "=" * 70)
    print("LOADING BASE MODEL")
    print("=" * 70)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    base_model.config.use_cache = True

    # 4. Load LoRA adapter
    print("\n" + "=" * 70)
    print("LOADING LoRA ADAPTER")
    print("=" * 70)
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()
    print(f"Adapter: {ADAPTER_PATH}")
    device = next(model.parameters()).device
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 5. Generate predictions
    print("\n" + "=" * 70)
    print("GENERATING PREDICTIONS")
    print("=" * 70)
    print(f"Examples:        {len(test_examples)}")
    print(f"Batch size:      {BATCH_SIZE}")
    print(f"Max new tokens:  {MAX_NEW_TOKENS}")
    print(f"Generation args: {GENERATION_KWARGS}")

    results: list[dict] = []
    start_time = time.time()
    total_batches = (len(test_examples) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_start in tqdm(
        range(0, len(test_examples), BATCH_SIZE), total=total_batches
    ):
        batch_examples = test_examples[batch_start : batch_start + BATCH_SIZE]
        questions, references, valid_examples = [], [], []
        for example in batch_examples:
            question, reference = extract_question_and_reference(example)
            if question is None or reference is None:
                continue
            questions.append(question)
            references.append(reference)
            valid_examples.append(example)

        if not questions:
            continue

        predictions = generate_batch(questions, model, tokenizer, device)
        for example, question, reference, prediction in zip(
            valid_examples, questions, references, predictions
        ):
            results.append(
                {
                    "id": example.get("id"),
                    "subject": example.get("subject"),
                    "grade": example.get("grade"),
                    "question": question,
                    "reference": reference,
                    "prediction": prediction,
                }
            )

        # Save incrementally after every batch
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

    # 6. Calculate metrics
    print("\n" + "=" * 70)
    print("CALCULATING METRICS")
    print("=" * 70)
    nltk.download("wordnet", quiet=True)

    scorer_rouge = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=False
    )
    smooth = SmoothingFunction().method1

    rouge1_scores, rouge2_scores, rougeL_scores = [], [], []
    bleu_scores, meteor_scores = [], []

    for result in results:
        reference = result["reference"]
        prediction = result["prediction"]

        scores = scorer_rouge.score(reference, prediction)
        rouge1_scores.append(scores["rouge1"].fmeasure)
        rouge2_scores.append(scores["rouge2"].fmeasure)
        rougeL_scores.append(scores["rougeL"].fmeasure)

        ref_tokens = reference.split()
        pred_tokens = prediction.split()
        bleu = (
            sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smooth)
            if pred_tokens
            else 0.0
        )
        meteor = meteor_score([ref_tokens], pred_tokens) if pred_tokens else 0.0
        bleu_scores.append(bleu)
        meteor_scores.append(meteor)

    predictions_list = [r["prediction"] for r in results]
    references_list = [r["reference"] for r in results]

    print("Computing BERTScore (this may take a while)...")
    bert_scorer = BERTScorer(lang="ne", rescale_with_baseline=False)
    print("\n" + "=" * 60)
    print("BERTScore Model Information")
    print("=" * 60)
    print("Model type:", bert_scorer._model_type)
    print("Model:", type(bert_scorer._model).__name__)
    print("Tokenizer:", type(bert_scorer._tokenizer).__name__)
    print("=" * 60)

    precision, recall, f1 = bert_scorer.score(predictions_list, references_list)
    print("BERTScore computation complete.")

    metrics = {
        "examples": len(results),
        "rouge1": average(rouge1_scores),
        "rouge2": average(rouge2_scores),
        "rougeL": average(rougeL_scores),
        "bleu": average(bleu_scores),
        "meteor": average(meteor_scores),
        "bertscore_precision": precision.mean().item(),
        "bertscore_recall": recall.mean().item(),
        "bertscore_f1": f1.mean().item(),
        "generation_kwargs": {**GENERATION_KWARGS, "max_new_tokens": MAX_NEW_TOKENS},
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 7. Print summary and sample predictions
    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print(f"Examples evaluated: {len(results)}")
    print(f"Time: {elapsed / 60:.2f} minutes")
    print("\nMetrics:")
    print(f"ROUGE-1:      {metrics['rouge1']:.4f}")
    print(f"ROUGE-2:      {metrics['rouge2']:.4f}")
    print(f"ROUGE-L:      {metrics['rougeL']:.4f}")
    print(f"BLEU:         {metrics['bleu']:.4f}")
    print(f"METEOR:       {metrics['meteor']:.4f}")
    print(f"BERTScore-F1: {metrics['bertscore_f1']:.4f}")
    print("\nSaved predictions:", OUTPUT_PATH)
    print("Saved metrics:", METRICS_PATH)

    print("\n" + "=" * 70)
    print("SAMPLE PREDICTIONS")
    print("=" * 70)
    for i, result in enumerate(results[:5], 1):
        print(f"\n{'=' * 70}")
        print(f"EXAMPLE {i}")
        print(f"Subject: {result['subject']}  Grade: {result['grade']}")
        print("\nQUESTION:\n", result["question"])
        print("\nREFERENCE:\n", result["reference"])
        print("\nPREDICTION:\n", result["prediction"])
    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()