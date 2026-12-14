"""Shared helpers for the eval harness: paths, test-set loading, and parsing /
validating model output against the extraction schema."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_PATH = ROOT / "training" / "mlx_data" / "test.jsonl"
TRAIN_PATH = ROOT / "training" / "mlx_data" / "train.jsonl"
QUANTIZED_MODEL_DIR = ROOT / "training" / "mlx_model_4bit"
ADAPTER_PATH = ROOT / "training" / "adapters" / "mistral-eligibility-v2"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

ARMS = ["base", "fewshot", "finetuned"]
SCALAR_FIELDS = ["min_age", "max_age", "sex"]
TEXT_FIELDS = ["inclusion_criteria_text", "exclusion_criteria_text"]
ALL_FIELDS = SCALAR_FIELDS + TEXT_FIELDS

_SOURCE_RE = re.compile(r'Eligibility text:\n"""\n(.*)\n"""\s*$', re.DOTALL)


def extract_source(user_content: str) -> str:
    """Pull the raw eligibility text back out of the prompt built by
    prompts.build_instruction_prompt."""
    m = _SOURCE_RE.search(user_content)
    return m.group(1) if m else user_content


def load_test() -> list:
    """Each item: {idx, user (full prompt), source, gold (dict)}."""
    items = []
    with open(TEST_PATH) as f:
        for idx, line in enumerate(f):
            msgs = json.loads(line)["messages"]
            assert msgs[-1]["role"] == "assistant" and msgs[0]["role"] == "user"
            items.append({
                "idx": idx,
                "user": msgs[0]["content"],
                "source": extract_source(msgs[0]["content"]),
                "gold": json.loads(msgs[-1]["content"]),
            })
    return items


def load_predictions(arm: str) -> dict:
    path = RESULTS_DIR / f"predictions_{arm}.jsonl"
    out = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out[r["idx"]] = r
    return out


def _find_json_object(text: str):
    """Return the first balanced {...} substring that parses as JSON, else None."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


# Matches a valid escape (kept, in group 1) or else a lone backslash. Consuming
# valid escapes whole stops the second half of "\\" being read as a new escape.
_ESCAPE_OR_BACKSLASH_RE = re.compile(r'(\\["\\/bfnrtu])|\\')


def parse_prediction(raw: str, repair: bool = False):
    """Returns (obj_or_None, status). status is 'strict' (the whole output is
    one JSON object, as instructed), 'lenient' (a JSON object was recoverable
    from surrounding prose / code fences -- a format violation), or 'invalid'.
    With repair=True, invalid backslash escapes (e.g. a copied '\\%' from the
    source text) are fixed before giving up; a repaired parse is 'lenient'."""
    text = (raw or "").strip()
    texts = [text]
    if repair:
        texts.append(_ESCAPE_OR_BACKSLASH_RE.sub(lambda m: m.group(1) or r"\\", text))
    for n, t in enumerate(texts):
        try:
            obj = json.loads(t)
            if isinstance(obj, dict):
                return obj, ("strict" if n == 0 else "lenient")
        except json.JSONDecodeError:
            pass
        obj = _find_json_object(t)
        if isinstance(obj, dict):
            return obj, "lenient"
    return None, "invalid"


def schema_ok(obj) -> bool:
    """Exactly the six schema fields with the right types/values."""
    if not isinstance(obj, dict) or set(obj) != set(ALL_FIELDS):
        return False
    return (
        (obj["min_age"] is None or isinstance(obj["min_age"], str))
        and (obj["max_age"] is None or isinstance(obj["max_age"], str))
        and obj["sex"] in ("ALL", "FEMALE", "MALE")
        and isinstance(obj["inclusion_criteria_text"], str)
        and isinstance(obj["exclusion_criteria_text"], str)
    )
