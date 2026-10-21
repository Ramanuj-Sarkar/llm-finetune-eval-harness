r"""
Turn clinical_trials_labeled_deepseek.jsonl into a fine-tuning-ready dataset
and CLEAN the DeepSeek gold labels (v2). The v1 evaluation exposed several
label artifacts that were being scored as model errors, so they are fixed here
at the source:

  1. Null strings   The literal STRING "null" (and "", "none", "n/a") appeared in
                    min_age/max_age (103 training rows). -> real null.
  2. Age formats    Ages were a mix of "18", "18 years", "15.0 years", "> 20 years",
                    "18 years (except in ...)" ... -> one canonical form,
                    "<N> <unit>" ("18 years", "6 months", "1 year"). Values that
                    are not a single number+unit ("Adult", "Postmenopausal",
                    "17 years 11 months", ...) become null rather than guesses.
  3. healthy_volunteers_accepted DROPPED from the schema. The labeler only saw the
                    eligibility text, which almost never states it (549 of 556
                    gold `false` labels do not even contain the word "healthy"),
                    so the label was the labeler's inference from "these are
                    patients", contradicting the prompt's own "only from the text"
                    rule. A model can't learn it from the text, only imitate that
                    bias. (The registry's own structured field still lives in the
                    raw file; it just isn't an extraction target.)
  4. Markdown escapes  Source text carries CommonMark escapes (\< \> \% ...); the
                    fine-tuned model once copied "\%" into its JSON, an invalid
                    escape that broke parsing. Escapes are removed from the input
                    text (and the few gold lines that kept them). Use
                    training/prompts.unescape_markdown on any new text at inference.
  5. Grounding audit  Reports (does not drop) gold criteria lines whose tokens are
                    mostly absent from the source text.

Criteria are still canonicalized into single text blocks, then split into
train/eval by NCT ID. The split is unchanged from v1 (same seed, same record
order, no records dropped), so the held-out test examples are the SAME trials as
before and old/new results are comparable trial-for-trial.

Input:  clinical_trials_labeled_deepseek.jsonl
Output: train.jsonl, eval.jsonl   (written next to this script)
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

random.seed(0)

HERE = Path(__file__).parent
EVAL_FRACTION = 0.15

NULLISH = {"", "null", "none", "n/a", "na", "unspecified", "not specified"}
UNITS = {"year": "year", "years": "year", "yr": "year", "yrs": "year", "y": "year",
         "month": "month", "months": "month", "mo": "month", "mos": "month",
         "week": "week", "weeks": "week", "wk": "week", "wks": "week",
         "day": "day", "days": "day"}
AGE_RE = re.compile(
    r"""^\s*
        (?:(?:>=|≥|>|<=|≤|<|over|under|above|below|at\s+least|at\s+most|greater\s+than|
              more\s+than|less\s+than|older\s+than|younger\s+than|up\s+to)\s*)?
        (\d+(?:\.\d+)?)\s*([a-z]+)?\s*(?:\(.*\))?\s*$""",
    re.IGNORECASE | re.VERBOSE | re.DOTALL,
)
_ESCAPE_RE = re.compile(r"\\([!-/:-@\[-`{-~])")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")


def unescape_markdown(text: str) -> str:
    """Keep identical to training/prompts.unescape_markdown."""
    return _ESCAPE_RE.sub(r"\1", text)


def canonical_age(value):
    """-> (canonical string or None, outcome) where outcome is one of
    'null' (was missing/nullish), 'same', 'reformatted', 'dropped'."""
    if value is None:
        return None, "null"
    s = str(value).strip()
    if s.lower() in NULLISH:
        return None, "nullstring" if s != "" or value != "" else "null"
    m = AGE_RE.match(s)
    if not m:
        return None, "dropped"
    num, unit = float(m.group(1)), (m.group(2) or "years").lower()
    if unit not in UNITS:
        return None, "dropped"
    n = int(num) if num == int(num) else num
    u = UNITS[unit]
    out = f"{n} {u}{'' if n == 1 else 's'}"
    return out, ("same" if out == s else "reformatted")


def canonicalize(criteria_list) -> str:
    """Join a list of criterion strings into one normalized text block.
    Keeps 100% of the content; removes granularity as a variable."""
    if not criteria_list:
        return ""
    cleaned = [unescape_markdown(c).strip().rstrip(".") for c in criteria_list if c.strip()]
    return "\n".join(f"- {c}" for c in cleaned if c)


def tokens(text):
    return _TOKEN_RE.findall(text.lower())


def ungrounded_lines(text_block: str, source: str) -> list:
    src = set(tokens(source))
    bad = []
    for line in text_block.split("\n"):
        line = line[2:] if line.startswith("- ") else line
        lt = tokens(line)
        if lt and sum(t in src for t in lt) / len(lt) < 0.8:
            bad.append(line)
    return bad


def to_training_example(record: dict, stats: Counter, audit: list) -> dict:
    ex = record["gold_extraction"]
    source_raw = record["eligibility_criteria"]
    source = unescape_markdown(source_raw)
    stats["source_changed_by_unescape"] += int(source != source_raw)

    ages = {}
    for field in ("min_age", "max_age"):
        ages[field], outcome = canonical_age(ex.get(field))
        stats[f"{field}:{outcome}"] += 1
        if outcome == "dropped":
            audit.append((record["nct_id"], field, ex.get(field)))

    stats["healthy_volunteers_label_dropped"] += int(ex.get("healthy_volunteers_accepted") is not None)

    out = {
        "min_age": ages["min_age"],
        "max_age": ages["max_age"],
        "sex": ex.get("sex"),
        "inclusion_criteria_text": canonicalize(ex.get("inclusion_criteria", [])),
        "exclusion_criteria_text": canonicalize(ex.get("exclusion_criteria", [])),
    }
    for f in ("inclusion_criteria_text", "exclusion_criteria_text"):
        bad = ungrounded_lines(out[f], source)
        stats["gold_ungrounded_lines"] += len(bad)
        stats["examples_with_ungrounded_gold_line"] += int(bool(bad))
    return {"nct_id": record["nct_id"], "input": source, "output": out}


def main():
    with open(HERE / "clinical_trials_labeled_deepseek.jsonl") as f:
        records = [json.loads(line) for line in f]

    stats, audit = Counter(), []
    examples = [to_training_example(r, stats, audit) for r in records]

    # Split by NCT ID (each document appears in exactly one split -- no leakage).
    # IDENTICAL to v1: same seed, same order, nothing dropped.
    ids = [e["nct_id"] for e in examples]
    random.shuffle(ids)
    n_eval = int(len(ids) * EVAL_FRACTION)
    eval_ids = set(ids[:n_eval])

    train = [e for e in examples if e["nct_id"] not in eval_ids]
    eval_ = [e for e in examples if e["nct_id"] in eval_ids]

    for name, rows in (("train.jsonl", train), ("eval.jsonl", eval_)):
        with open(HERE / name, "w") as f:
            for e in rows:
                f.write(json.dumps(e) + "\n")

    print(f"{len(examples)} total examples -> {len(train)} train / {len(eval_)} eval\n")
    print("Cleaning report:")
    for k in sorted(stats):
        print(f"  {k}: {stats[k]}")
    if audit:
        print(f"\nAge values set to null because they were not a single number+unit ({len(audit)}):")
        for nct, field, val in audit:
            print(f"  {nct} {field}: {val!r}")
    print("\nSchema is now min_age, max_age, sex, inclusion_criteria_text, exclusion_criteria_text "
          "(healthy_volunteers_accepted removed).")


if __name__ == "__main__":
    main()
