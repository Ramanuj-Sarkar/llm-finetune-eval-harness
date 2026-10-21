"""Generate predictions on the held-out test set for three arms:

  base       Mistral-7B-Instruct-v0.3 (4-bit), zero-shot, same prompt as training
  fewshot    same weights, plus 2 worked examples from the TRAIN split as prior
             chat turns -- the fair baseline: "did fine-tuning beat just
             showing the model what you want?"
  finetuned  same 4-bit base weights + the LoRA adapter

All arms use the identical quantized weights (so the adapter is the only
difference), greedy decoding, and the identical instruction prompt from
prompts.py. Output: eval/results/predictions_<arm>.jsonl. Resumable: re-running
skips examples already done, so you can Ctrl+C and continue.

Usage (from repo root, with the training venv active):
    python eval/infer.py --limit 5            # quick smoke test
    python eval/infer.py                      # all three arms, full test set
    python eval/infer.py --arms finetuned     # one arm
Expect roughly 20-40 s per example per arm on an M2 Max (a few hours total).
"""

import argparse
import gc
import json
import sys
import time

from common import (ADAPTER_PATH, ARMS, QUANTIZED_MODEL_DIR, RESULTS_DIR,
                    TRAIN_PATH, load_predictions, load_test)

MAX_TOKENS_DEFAULT = 2400  # longest gold completion in test is ~1830 tokens


def pick_fewshot_examples(k: int = 2) -> list:
    """Deterministically pick k short, information-rich TRAIN examples: one with
    sex=ALL and both criteria sections populated, and (if available) one
    sex-restricted. Short ones only, to keep prompts well inside memory."""
    cands = []
    with open(TRAIN_PATH) as f:
        for line in f:
            msgs = json.loads(line)["messages"]
            gold = json.loads(msgs[-1]["content"])
            size = len(msgs[0]["content"]) + len(msgs[-1]["content"])
            if size > 4500:
                continue
            if not (gold["inclusion_criteria_text"] and gold["exclusion_criteria_text"]
                    and gold["min_age"]):
                continue
            cands.append((size, msgs, gold))
    cands.sort(key=lambda c: (c[0], c[1][0]["content"]))
    # prefer mid-sized (more instructive than the very shortest)
    cands = cands[len(cands) // 4:] or cands
    chosen, seen_sex = [], set()
    for _, msgs, gold in cands:  # first pass: prefer distinct `sex` values
        if gold["sex"] not in seen_sex:
            seen_sex.add(gold["sex"])
            chosen.append(msgs)
        if len(chosen) == k:
            break
    for _, msgs, _g in cands:  # second pass: fill up if needed
        if len(chosen) == k:
            break
        if msgs not in chosen:
            chosen.append(msgs)
    if len(chosen) < k:
        raise SystemExit("Could not find enough few-shot examples in train.jsonl")
    return [m for pair in chosen for m in pair]  # flat user/assistant turns


def build_prompt(tok, shots: list, user: str) -> str:
    messages = shots + [{"role": "user", "content": user}]
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def run_arm(arm, model, tok, items, shots, max_tokens, limit):
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"predictions_{arm}.jsonl"
    done = load_predictions(arm)
    todo = [it for it in items[:limit] if it["idx"] not in done]
    print(f"\n[{arm}] {len(done)} done, {len(todo)} to run")
    sampler = make_sampler(temp=0.0)
    with open(out_path, "a") as f:
        for n, it in enumerate(todo, 1):
            prompt = build_prompt(tok, shots if arm == "fewshot" else [], it["user"])
            t0 = time.time()
            raw = generate(model, tok, prompt=prompt, max_tokens=max_tokens, sampler=sampler)
            gen_tokens = len(tok.encode(raw, add_special_tokens=False))
            rec = {
                "idx": it["idx"], "arm": arm, "raw": raw, "gen_tokens": gen_tokens,
                "hit_max_tokens": gen_tokens >= max_tokens - 1,
                "seconds": round(time.time() - t0, 1),
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            print(f"  [{arm}] {n}/{len(todo)} idx={it['idx']} {rec['seconds']}s "
                  f"{gen_tokens} tok{' (HIT MAX)' if rec['hit_max_tokens'] else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--limit", type=int, default=None, help="only the first N test examples")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS_DEFAULT)
    args = ap.parse_args()

    from mlx_lm import load
    items = load_test()
    print(f"{len(items)} test examples")

    if "base" in args.arms or "fewshot" in args.arms:
        model, tok = load(str(QUANTIZED_MODEL_DIR))
        shots = pick_fewshot_examples() if "fewshot" in args.arms else []
        for arm in ("base", "fewshot"):
            if arm in args.arms:
                run_arm(arm, model, tok, items, shots, args.max_tokens, args.limit)
        del model
        gc.collect()

    if "finetuned" in args.arms:
        if not ADAPTER_PATH.exists():
            sys.exit(f"Adapter not found at {ADAPTER_PATH}")
        model, tok = load(str(QUANTIZED_MODEL_DIR), adapter_path=str(ADAPTER_PATH))
        run_arm("finetuned", model, tok, items, [], args.max_tokens, args.limit)

    print("\nDone. Next: python eval/judge.py && python eval/report.py")


if __name__ == "__main__":
    main()
