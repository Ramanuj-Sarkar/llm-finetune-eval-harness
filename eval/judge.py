"""LLM-as-judge (DeepSeek) for the free-text criteria fields.

Design choices, deliberately made to limit judge bias:
  * REFERENCE-FREE: the judge sees only the source eligibility text and the
    model's extraction -- NOT the gold label. The gold labels were also made
    by DeepSeek, so grading against them would let the judge reward agreement
    with its own labeling style. Judging against the source text measures
    what we actually care about: is the extraction faithful and complete?
  * BLIND: the judge is never told which arm (base / few-shot / fine-tuned)
    produced an output.
  * Only outputs that parse as a JSON object are judged; unparseable outputs
    are counted by the format metrics instead (report.py shows both).
  * temperature 0, JSON-mode output, cached by hash so re-runs are free and
    resumable (eval/results/judge_cache.jsonl).

Scores (1-5): faithfulness (nothing invented/altered), completeness (nothing
important dropped, clinical detail like lab values/time windows preserved).

Usage:
    export DEEPSEEK_API_KEY=...
    python eval/judge.py --limit 5     # try a handful first
    python eval/judge.py
"""

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import ARMS, RESULTS_DIR, load_predictions, load_test, parse_prediction

JUDGE_MODEL = "deepseek-chat"  # NOT the thinking model: JSON mode / low latency
CACHE_PATH = RESULTS_DIR / "judge_cache.jsonl"

RUBRIC = """You are a meticulous clinical-trial data QA reviewer. You are given the \
original eligibility text of a clinical trial and an automated extraction of it. \
Judge the extraction ONLY against the original text.

For each of the two sections ("inclusion" and "exclusion"), score 1-5:

faithfulness: does every extracted statement actually appear in the source section it \
is filed under, without being invented, altered, or moved to the wrong section?
  5 = fully faithful; 4 = trivial rewording only; 3 = one minor distortion; \
2 = several distortions or one invented criterion; 1 = largely invented or misfiled.

completeness: does the extraction keep the criteria in that section, including \
specific clinical detail (lab values, dosages, time windows)?
  5 = nothing meaningful missing; 4 = one minor omission; 3 = a few omissions or some \
detail lost; 2 = many criteria missing; 1 = most of the section missing.

If the source has no criteria for a section, an empty extraction for it is perfect (5/5). \
Splitting or merging criteria differently from how you would is NOT an error as long as \
the content is preserved.

Also list any scalar fields (min_age, max_age, sex, healthy_volunteers_accepted) that \
contradict the source text. A value of null is correct when the text does not state it.

Respond with ONLY this JSON object:
{
  "inclusion": {"faithfulness": int, "completeness": int, "note": "one short sentence"},
  "exclusion": {"faithfulness": int, "completeness": int, "note": "one short sentence"},
  "scalar_errors": [field names that are wrong]
}"""


def cache_key(source: str, obj: dict) -> str:
    blob = json.dumps({"s": source, "o": obj, "m": JUDGE_MODEL, "r": RUBRIC}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()


def load_cache() -> dict:
    cache = {}
    if CACHE_PATH.exists():
        with open(CACHE_PATH) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    cache[r["key"]] = r["judgment"]
    return cache


def valid_judgment(j) -> bool:
    try:
        for sec in ("inclusion", "exclusion"):
            for k in ("faithfulness", "completeness"):
                if not (isinstance(j[sec][k], int) and 1 <= j[sec][k] <= 5):
                    return False
        return isinstance(j.get("scalar_errors", []), list)
    except (KeyError, TypeError):
        return False


def call_judge(client, source: str, obj: dict, retries: int = 3):
    user = (
        "ORIGINAL ELIGIBILITY TEXT:\n\"\"\"\n" + source + "\n\"\"\"\n\n"
        "EXTRACTION:\n" + json.dumps(obj, indent=2)
    )
    last_err = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": RUBRIC},
                          {"role": "user", "content": user}],
            )
            j = json.loads(resp.choices[0].message.content)
            if valid_judgment(j):
                return j
            last_err = f"invalid judgment shape: {str(j)[:200]}"
        except Exception as e:  # network / rate limit / JSON errors
            last_err = repr(e)
        time.sleep(2 ** attempt)
    print(f"  judge failed after {retries} tries: {last_err}")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if "DEEPSEEK_API_KEY" not in os.environ:
        raise SystemExit("Set DEEPSEEK_API_KEY first.")
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

    items = {it["idx"]: it for it in load_test()}
    cache = load_cache()
    lock = threading.Lock()

    jobs = []  # (key, source, obj)
    seen = set()
    for arm in args.arms:
        preds = load_predictions(arm)
        for idx in sorted(preds)[: args.limit]:
            obj, _ = parse_prediction(preds[idx]["raw"])
            if obj is None:
                continue
            key = cache_key(items[idx]["source"], obj)
            if key not in cache and key not in seen:
                seen.add(key)
                jobs.append((key, items[idx]["source"], obj))
    print(f"{len(jobs)} judge calls needed ({len(cache)} cached)")
    if not jobs:
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    done = failed = 0
    with open(CACHE_PATH, "a") as out, ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(call_judge, client, s, o): k for k, s, o in jobs}
        for fut in as_completed(futs):
            j = fut.result()
            if j is None:
                failed += 1
                continue
            with lock:
                out.write(json.dumps({"key": futs[fut], "judgment": j}) + "\n")
                out.flush()
            done += 1
            if done % 25 == 0:
                print(f"  {done}/{len(jobs)} judged")
    print(f"Judged {done}, failed {failed} (re-run to retry failures).")
    print("Next: python eval/report.py")


if __name__ == "__main__":
    main()
