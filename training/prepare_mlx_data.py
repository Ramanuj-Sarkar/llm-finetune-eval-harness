"""
Convert data/train.jsonl and data/eval.jsonl (built by data/prepare_finetune_dataset.py)
into the chat-format JSONL files mlx_lm.lora expects, split into train/valid/test.

Why MLX and not the transformers+peft+bitsandbytes stack: bitsandbytes has no
supported Apple Silicon backend (bitsandbytes-foundation/bitsandbytes#252,
open and unresolved), so 4-bit QLoRA via that stack simply does not run on a
Mac. MLX is Apple's own array framework, built specifically for Apple
Silicon's unified memory, and mlx-lm's CLI (mlx_lm.lora) is the standard,
actively maintained way to LoRA/QLoRA fine-tune models like Mistral-7B on an
M-series Mac -- a 32GB M2 Max comfortably fits QLoRA (~7GB) or even full
LoRA (~14GB) for a 7B model.

data/eval.jsonl (already held out by NCT ID in prepare_finetune_dataset.py)
is split further here into valid.jsonl (used during training for
validation-loss checkpointing) and test.jsonl (kept completely untouched
during training -- this is what the eval harness will use for the real
base-vs-fine-tuned comparison, so training never sees it even indirectly).

Output: training/mlx_data/{train,valid,test}.jsonl
"""

import json
import random
from pathlib import Path

from prompts import EXTRACTION_SYSTEM_PROMPT, build_user_prompt

random.seed(0)

DATA_DIR = Path(__file__).parent.parent / "data"
OUT_DIR = Path(__file__).parent / "mlx_data"
VALID_FRACTION_OF_EVAL = 0.5  # split eval.jsonl 50/50 into valid vs. test


def to_chat_example(record: dict) -> dict:
    """mlx_lm.lora's 'chat' format: {"messages": [...]}"""
    return {
        "messages": [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(record["input"])},
            {"role": "assistant", "content": json.dumps(record["output"], indent=2)},
        ]
    }


def load_jsonl(path: Path) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, records: list) -> None:
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main():
    OUT_DIR.mkdir(exist_ok=True)

    train_records = load_jsonl(DATA_DIR / "train.jsonl")
    eval_records = load_jsonl(DATA_DIR / "eval.jsonl")

    random.shuffle(eval_records)
    split_idx = int(len(eval_records) * VALID_FRACTION_OF_EVAL)
    valid_records, test_records = eval_records[:split_idx], eval_records[split_idx:]

    write_jsonl(OUT_DIR / "train.jsonl", [to_chat_example(r) for r in train_records])
    write_jsonl(OUT_DIR / "valid.jsonl", [to_chat_example(r) for r in valid_records])
    write_jsonl(OUT_DIR / "test.jsonl", [to_chat_example(r) for r in test_records])

    print(f"train: {len(train_records)}, valid: {len(valid_records)}, test: {len(test_records)}")
    print(f"Wrote chat-format data to {OUT_DIR}")


if __name__ == "__main__":
    main()
