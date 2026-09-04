"""
Convert data/train.jsonl and data/eval.jsonl (built by data/prepare_finetune_dataset.py)
into the chat-format JSONL files mlx_lm.lora expects, split into train/valid/test.

Why MLX and not the transformers+peft+bitsandbytes stack: bitsandbytes has no
supported Apple Silicon backend (bitsandbytes-foundation/bitsandbytes#252,
open and unresolved), so 4-bit QLoRA via that stack simply does not run on a
Mac. MLX is Apple's own array framework, built specifically for Apple
Silicon's unified memory, and mlx-lm's CLI (mlx_lm.lora) is the standard,
actively maintained way to LoRA/QLoRA fine-tune models like Mistral-7B on an
M-series Mac.

IMPORTANT -- truncation fix: mlx_lm.lora truncates sequences longer than
--max-seq-length from the RIGHT. Our chat template puts the assistant's
JSON completion at the very end of the sequence, so a naive build (dump the
full eligibility text, whatever its length, into the prompt) let long
documents push the assistant completion past the cutoff entirely -- and
since loss is computed only over unmasked (assistant) tokens, an example
with zero surviving completion tokens divides by zero, producing NaN loss
that poisons the whole training run (this is exactly what happened on the
first run: mlx-lm/tuner/trainer.py sums cross-entropy over unmasked tokens
and divides by their count).

The fix here is to truncate the ELIGIBILITY TEXT itself -- using the real
tokenizer, per example -- to whatever's left of a fixed MAX_SEQ_LENGTH
token budget after accounting for the fixed system prompt, the user-prompt
scaffolding, and that specific example's assistant JSON. That guarantees
the assistant completion always survives mlx_lm.lora's truncation,
regardless of how long any one document's eligibility text is.

data/eval.jsonl (already held out by NCT ID in prepare_finetune_dataset.py)
is split further here into valid.jsonl (used during training for
validation-loss checkpointing) and test.jsonl (kept completely untouched
during training -- this is what the eval harness will use for the real
base-vs-fine-tuned comparison).

Output: training/mlx_data/{train,valid,test}.jsonl
"""

import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from prompts import EXTRACTION_SYSTEM_PROMPT, build_user_prompt, MAX_SEQ_LENGTH, BASE_MODEL_ID

random.seed(0)

DATA_DIR = Path(__file__).parent.parent / "data"
OUT_DIR = Path(__file__).parent / "mlx_data"
VALID_FRACTION_OF_EVAL = 0.5  # split eval.jsonl 50/50 into valid vs. test

# Extra slack for role markers / [INST]/[/INST] / BOS-EOS tokens the chat
# template adds beyond the raw text we can measure directly.
TEMPLATE_OVERHEAD_TOKENS = 32

_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    return _tokenizer


def count_tokens(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def truncate_to_tokens(tok, text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    return tok.decode(ids[:max_tokens])


def to_chat_example(record: dict, tok) -> tuple:
    """Build one {"messages": [...]} example, truncating the eligibility
    text (never the assistant completion) to guarantee it fits within
    MAX_SEQ_LENGTH. Returns (example, was_truncated)."""
    assistant_content = json.dumps(record["output"], indent=2)

    fixed_overhead = (
        count_tokens(tok, EXTRACTION_SYSTEM_PROMPT)
        + count_tokens(tok, build_user_prompt(""))  # scaffolding minus the eligibility text
        + count_tokens(tok, assistant_content)
        + TEMPLATE_OVERHEAD_TOKENS
    )
    budget_for_input = MAX_SEQ_LENGTH - fixed_overhead

    input_text = record["input"]
    was_truncated = count_tokens(tok, input_text) > budget_for_input
    if was_truncated:
        input_text = truncate_to_tokens(tok, input_text, budget_for_input)

    example = {
        "messages": [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(input_text)},
            {"role": "assistant", "content": assistant_content},
        ]
    }
    return example, was_truncated


def load_jsonl(path: Path) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, records: list) -> None:
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    tok = get_tokenizer()

    train_records = load_jsonl(DATA_DIR / "train.jsonl")
    eval_records = load_jsonl(DATA_DIR / "eval.jsonl")

    random.shuffle(eval_records)
    split_idx = int(len(eval_records) * VALID_FRACTION_OF_EVAL)
    valid_records, test_records = eval_records[:split_idx], eval_records[split_idx:]

    for name, records in [("train", train_records), ("valid", valid_records), ("test", test_records)]:
        examples, truncated_count = [], 0
        for r in records:
            ex, was_truncated = to_chat_example(r, tok)
            examples.append(ex)
            truncated_count += int(was_truncated)
        write_jsonl(OUT_DIR / f"{name}.jsonl", examples)
        print(f"{name}: {len(examples)} examples, {truncated_count} had eligibility text "
              f"truncated to fit MAX_SEQ_LENGTH={MAX_SEQ_LENGTH} "
              f"({truncated_count / max(len(examples), 1):.1%})")

    print(f"\nWrote chat-format data to {OUT_DIR}")


if __name__ == "__main__":
    main()
