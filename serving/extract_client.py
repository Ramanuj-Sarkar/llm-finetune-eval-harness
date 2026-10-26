"""Client for the served model: extract structured eligibility fields from a
ClinicalTrials.gov trial or from your own text.

    python serving/extract_client.py NCT02055547          # fetches the trial from the registry
    python serving/extract_client.py path/to/criteria.txt  # your own eligibility text
    cat criteria.txt | python serving/extract_client.py -   # from stdin
    python serving/extract_client.py NCT02055547 --json-only   # machine-readable output

For registry trials it also prints the registry's own structured age/sex fields
next to the model's extraction. Those are NOT the training target (the model
reads only the free-text criteria, and many trials never state age or sex in
that text), so differences are expected -- it is context, not ground truth.

Uses only the standard library plus the repo's prompts.py / eval/common.py, so
the prompt, text cleaning and validation are identical to training and eval.
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "eval"))

from common import parse_prediction, schema_ok  # noqa: E402
from prompts import build_messages, unescape_markdown  # noqa: E402

NCT_RE = re.compile(r"^NCT\d{8}$", re.IGNORECASE)
# ~4096-token training window; the eligibility text itself must leave room for
# the instructions and the answer. Longer texts were truncated in training too.
WARN_CHARS = 11000


def fetch_trial(nct_id: str) -> dict:
    url = f"https://clinicaltrials.gov/api/v2/studies/{nct_id.upper()}"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            study = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"ClinicalTrials.gov returned HTTP {e.code} for {nct_id}.")
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach ClinicalTrials.gov: {e.reason}")
    proto = study.get("protocolSection", {})
    elig = proto.get("eligibilityModule", {})
    return {
        "title": proto.get("identificationModule", {}).get("briefTitle", ""),
        "text": elig.get("eligibilityCriteria", ""),
        "registry": {"min_age": elig.get("minimumAge"), "max_age": elig.get("maximumAge"),
                     "sex": elig.get("sex")},
    }


def call_model(messages: list, url: str, max_tokens: int) -> tuple:
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(f"{url.rstrip('/')}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.load(r)
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach the model server at {url} ({e.reason}).\n"
                 f"Start it first:  python serving/serve.py")
    choice = data["choices"][0]
    return choice["message"]["content"], choice.get("finish_reason"), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="NCT ID, a text file path, or - for stdin")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--max-tokens", type=int, default=2400)
    ap.add_argument("--json-only", action="store_true", help="print only the extracted JSON")
    args = ap.parse_args()

    registry, title = None, ""
    if NCT_RE.match(args.source):
        trial = fetch_trial(args.source)
        text, registry, title = trial["text"], trial["registry"], trial["title"]
        if not text.strip():
            sys.exit("That trial has no eligibility criteria text.")
    elif args.source == "-":
        text = sys.stdin.read()
    else:
        text = Path(args.source).read_text()

    text = unescape_markdown(text.strip())
    if len(text) > WARN_CHARS and not args.json_only:
        print(f"WARNING: {len(text):,} characters; texts this long were truncated in training "
              f"and may be cut off or extracted less reliably.", file=sys.stderr)

    raw, finish, secs = call_model(build_messages(text), args.url, args.max_tokens)
    obj, status = parse_prediction(raw)

    if args.json_only:
        if obj is None:
            sys.exit(f"Model output was not valid JSON:\n{raw}")
        print(json.dumps(obj, indent=2))
        return

    if title:
        print(f"{args.source.upper()}: {title}\n")
    if obj is None:
        print("MODEL OUTPUT WAS NOT VALID JSON:\n" + raw)
        sys.exit(1)
    print(json.dumps(obj, indent=2))
    print(f"\n[{secs:.1f}s | finish_reason={finish} | parse={status} | schema_ok={schema_ok(obj)}]")
    if finish == "length":
        print("WARNING: output hit the token limit and may be incomplete.", file=sys.stderr)
    if registry:
        print("\nRegistry structured fields (context only, not ground truth):")
        print(f"  min_age={registry['min_age']!r}  max_age={registry['max_age']!r}  sex={registry['sex']!r}")


if __name__ == "__main__":
    main()
