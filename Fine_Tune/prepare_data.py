import json
import os
import re
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

DATASET_NAME = "dineshkarki/textbook-qa-nepali-reasoning"
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
RAW_SPLIT_DIR = "data/qa_splits"
CHATML_SPLIT_DIR = "data/chatml_splits"
MAX_SEQ_LENGTH = 6144
SEED = 42


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL).strip()


def conversation_to_pairs(conv) -> list[tuple[str, str]]:
    conv = list(conv)
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(conv) - 1:
        turn_a, turn_b = conv[i], conv[i + 1]
        if turn_a.get("from") == "human" and turn_b.get("from") == "gpt":
            question = str(turn_a.get("value", "")).strip()
            answer = strip_think(turn_b.get("value", ""))
            if question and answer:
                pairs.append((question, answer))
            i += 2
        else:
            i += 1
    return pairs


def row_to_chatml_examples(row: pd.Series) -> list[dict]:
    pairs = conversation_to_pairs(row["conversations"])
    return [
        {
            "id": row["id"],
            "subject": row["subject"],
            "grade": int(row["grade"]),
            "messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        }
        for q, a in pairs
    ]


def expand_split(df: pd.DataFrame) -> list[dict]:
    all_examples: list[dict] = []
    for _, row in df.iterrows():
        all_examples.extend(row_to_chatml_examples(row))
    return all_examples


def filter_by_length(
    examples: list[dict],
    tokenizer: AutoTokenizer,
    max_len: int,
) -> list[dict]:
    kept: list[dict] = []
    dropped = 0
    for ex in examples:
        text = tokenizer.apply_chat_template(
            ex["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        n_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if n_tokens <= max_len:
            kept.append(ex)
        else:
            dropped += 1
    print(f"Kept {len(kept)}, dropped {dropped} (max_len={max_len})")
    return kept


def save_jsonl(examples: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def main() -> None:
    # 1. Load dataset
    ds = load_dataset(DATASET_NAME)
    df = ds["train"].to_pandas()
    print(f"Total rows loaded: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(df["grade"].value_counts())

    # 2. Filter to Grade 9-10, drop Math/Economics variants, clean aliases
    df_secondary = df[df["grade"].isin([9, 10])].copy()
    print(f"\nGrade 9 and 10 rows: {len(df_secondary)}")

    subj_lower = df_secondary["subject"].astype(str).str.lower()
    drop_mask = subj_lower.str.contains("math", na=False) | subj_lower.str.contains(
        "econom", na=False
    )
    before_drop = len(df_secondary)
    df_secondary = df_secondary[~drop_mask].copy()
    print(f"\nDropped {before_drop - len(df_secondary)} rows from Math/Optional_Maths/Economics")
    print(f"Remaining rows: {len(df_secondary)}")

    alias_map = {
        "nepali": "Nepali",
        "social": "Social_Studies",
        "health": "Health_and_Physical_Education",
    }
    df_secondary["subject"] = df_secondary["subject"].replace(alias_map)

    # 3. Drop rows with missing required fields
    required_cols = [
        c for c in ["conversations", "rephrased_text"] if c in df_secondary.columns
    ]
    before_na = len(df_secondary)
    df_secondary = df_secondary.dropna(subset=required_cols).copy()
    print(f"\nDropped {before_na - len(df_secondary)} rows with missing required fields")
    print(f"Final filtered row count: {len(df_secondary)}")

    # 4. Stratified train/val/test split (80 / 10 / 10)
    strat_key = (
        df_secondary["subject"].astype(str) + "_" + df_secondary["grade"].astype(str)
    )
    combo_counts = strat_key.value_counts()
    rare_combos = combo_counts[combo_counts < 2].index
    safe_strat = strat_key.where(
        ~strat_key.isin(rare_combos), df_secondary["subject"]
    )

    train_df, temp_df = train_test_split(
        df_secondary,
        test_size=0.20,
        stratify=safe_strat,
        random_state=SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=safe_strat.loc[temp_df.index],
        random_state=SEED,
    )
    print(f"\nTrain: {len(train_df)}")
    print(f"Val:   {len(val_df)}")
    print(f"Test:  {len(test_df)}")

    # 5. Save raw row-level splits
    os.makedirs(RAW_SPLIT_DIR, exist_ok=True)
    train_df.to_json(
        f"{RAW_SPLIT_DIR}/train.jsonl", orient="records", lines=True, force_ascii=False
    )
    val_df.to_json(
        f"{RAW_SPLIT_DIR}/val.jsonl", orient="records", lines=True, force_ascii=False
    )
    test_df.to_json(
        f"{RAW_SPLIT_DIR}/test.jsonl", orient="records", lines=True, force_ascii=False
    )
    stats = pd.DataFrame(
        {
            "split": ["train", "val", "test"],
            "rows": [len(train_df), len(val_df), len(test_df)],
        }
    )
    stats.to_csv(f"{RAW_SPLIT_DIR}/split_stats.csv", index=False)

    # 6. Expand multi-turn conversations into individual ChatML QA examples
    train_examples = expand_split(train_df)
    val_examples = expand_split(val_df)
    test_examples = expand_split(test_df)
    print(
        f"\nExpanded examples -> train: {len(train_examples)}, "
        f"val: {len(val_examples)}, test: {len(test_examples)}"
    )

    # 7. Tokenize and inspect sequence length distribution
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    def token_len(messages: list[dict]) -> int:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    lengths = [token_len(ex["messages"]) for ex in train_examples]
    print(
        f"\nMin: {min(lengths)}  Max: {max(lengths)}  Mean: {np.mean(lengths):.0f}"
    )
    print(f"50th pct: {np.percentile(lengths, 50):.0f}")
    print(f"90th pct: {np.percentile(lengths, 90):.0f}")
    print(f"95th pct: {np.percentile(lengths, 95):.0f}")
    print(f"99th pct: {np.percentile(lengths, 99):.0f}")

    for max_len in [512, 1024, 2048, 4096, 6144]:
        kept = sum(1 for l in lengths if l <= max_len)
        print(
            f"max_seq_length={max_len}: keeps {kept}/{len(lengths)} "
            f"({kept / len(lengths) * 100:.1f}%)"
        )

    # 8. Filter by MAX_SEQ_LENGTH and save final ChatML splits
    train_examples_filtered = filter_by_length(
        train_examples, tokenizer, MAX_SEQ_LENGTH
    )
    val_examples_filtered = filter_by_length(
        val_examples, tokenizer, MAX_SEQ_LENGTH
    )
    test_examples_filtered = filter_by_length(
        test_examples, tokenizer, MAX_SEQ_LENGTH
    )

    os.makedirs(CHATML_SPLIT_DIR, exist_ok=True)
    save_jsonl(train_examples_filtered, f"{CHATML_SPLIT_DIR}/train.jsonl")
    save_jsonl(val_examples_filtered, f"{CHATML_SPLIT_DIR}/val.jsonl")
    save_jsonl(test_examples_filtered, f"{CHATML_SPLIT_DIR}/test.jsonl")

    print(f"\nSaved to {CHATML_SPLIT_DIR}")
    print(f"Train: {len(train_examples_filtered)}")
    print(f"Val:   {len(val_examples_filtered)}")
    print(f"Test:  {len(test_examples_filtered)}")


if __name__ == "__main__":
    main()