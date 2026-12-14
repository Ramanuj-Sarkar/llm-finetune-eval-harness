"""Automated, reference-based metrics (plus one reference-free grounding check).

Per example, per arm:
  json_strict / json_lenient / schema_ok   -- output-format reliability
  min_age, max_age, sex
                                           -- exact match after light normalization
  <field>_tok_f1                           -- bag-of-tokens F1 over the whole text field
  <field>_line_p / _line_r / _line_f1      -- criterion-level: predicted vs gold
                                              lines matched greedily at token-F1 >= 0.7
  <field>_ungrounded                       -- fraction of predicted lines NOT supported
                                              by the source text (token recall < 0.8):
                                              a cheap hallucination detector that doesn't
                                              depend on the gold labels at all
  composite                                -- mean of the 3 scalar exacts and the 2
                                              line-F1s (unparseable output scores 0)

Gold labels come from DeepSeek, so "line" metrics measure agreement with that
labeler's segmentation, which is itself noisy (see the earlier analysis of
criterion splitting). Token-F1 is robust to segmentation; line-F1 is stricter.
"""

import re
from collections import Counter

from common import SCALAR_FIELDS, TEXT_FIELDS, parse_prediction, schema_ok

LINE_MATCH_THRESHOLD = 0.7
GROUNDED_THRESHOLD = 0.8
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")
# (?!\d): the "2." in "2.5 times ULN" is part of a number, not list numbering.
_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)](?!\d))\s*")


def tokens(text: str) -> list:
    return _TOKEN_RE.findall((text or "").lower())


def norm_scalar(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    return re.sub(r"\s+", " ", str(v).strip().lower())


def split_lines(text) -> list:
    """Criteria text -> list of normalized criterion lines (bullets stripped)."""
    if not isinstance(text, str):
        return []
    lines = []
    for raw in text.split("\n"):
        line = _BULLET_RE.sub("", raw).strip()
        if line:
            lines.append(line)
    return lines


def f1_from_counts(overlap: int, n_pred: int, n_gold: int) -> float:
    if n_pred == 0 and n_gold == 0:
        return 1.0
    if n_pred == 0 or n_gold == 0 or overlap == 0:
        return 0.0
    p, r = overlap / n_pred, overlap / n_gold
    return 2 * p * r / (p + r)


def token_f1(pred: str, gold: str) -> float:
    tp, tg = tokens(pred), tokens(gold)
    overlap = sum((Counter(tp) & Counter(tg)).values())
    return f1_from_counts(overlap, len(tp), len(tg))


def line_prf(pred_text: str, gold_text: str):
    """Greedy one-to-one matching of predicted to gold lines by token-F1."""
    pl, gl = split_lines(pred_text), split_lines(gold_text)
    if not pl and not gl:
        return 1.0, 1.0, 1.0
    if not pl or not gl:
        return 0.0, 0.0, 0.0
    pairs = []
    for i, p in enumerate(pl):
        for j, g in enumerate(gl):
            s = token_f1(p, g)
            if s >= LINE_MATCH_THRESHOLD:
                pairs.append((s, i, j))
    pairs.sort(reverse=True)
    used_p, used_g, matched = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            matched += 1
    p, r = matched / len(pl), matched / len(gl)
    f = 0.0 if matched == 0 else 2 * p * r / (p + r)
    return p, r, f


def ungrounded_fraction(pred_text: str, source: str):
    """Fraction of predicted lines whose tokens are mostly absent from the
    source. None if there are no predicted lines."""
    lines = split_lines(pred_text)
    if not lines:
        return None
    src = Counter(tokens(source))
    bad = 0
    for line in lines:
        lt = tokens(line)
        if not lt:
            continue
        covered = sum(1 for t in lt if t in src)
        if covered / len(lt) < GROUNDED_THRESHOLD:
            bad += 1
    return bad / len(lines)


def score_example(raw: str, gold: dict, source: str) -> dict:
    obj, status = parse_prediction(raw)
    row = {
        "json_strict": float(status == "strict"),
        "json_lenient": float(status in ("strict", "lenient")),
        "schema_ok": float(obj is not None and status == "strict" and schema_ok(obj)),
    }
    parsed = obj if isinstance(obj, dict) else {}
    for f in SCALAR_FIELDS:
        row[f] = float(obj is not None and norm_scalar(parsed.get(f)) == norm_scalar(gold.get(f)))
    for f in TEXT_FIELDS:
        pred_text = parsed.get(f, "") if obj is not None else ""
        if not isinstance(pred_text, str):
            pred_text = ""
        short = f.replace("_criteria_text", "")
        if obj is None:
            row[f"{short}_tok_f1"] = 0.0
            row[f"{short}_line_p"] = row[f"{short}_line_r"] = row[f"{short}_line_f1"] = 0.0
            row[f"{short}_ungrounded"] = None
        else:
            row[f"{short}_tok_f1"] = token_f1(pred_text, gold[f])
            p, r, fl = line_prf(pred_text, gold[f])
            row[f"{short}_line_p"], row[f"{short}_line_r"], row[f"{short}_line_f1"] = p, r, fl
            row[f"{short}_ungrounded"] = ungrounded_fraction(pred_text, source)
    row["composite"] = (
        sum(row[f] for f in SCALAR_FIELDS)
        + row["inclusion_line_f1"] + row["exclusion_line_f1"]
    ) / (len(SCALAR_FIELDS) + 2)
    return row


# ---------------------------------------------------------------------------
# CONTENT-ONLY VIEW (added after inspecting the first results)
#
# The strict metrics above punish format deviations as if they were content
# errors (e.g. a model that returns criteria as a JSON list scores 0 F1 even
# if every criterion is right), and the gold labels contain artifacts: the
# literal STRING "null" in age fields, and ages written both as "18" and
# "18 years". This view scores *what was extracted* after forgiving those:
#   * JSON recovered from prose/fences and invalid backslash escapes repaired
#   * criteria given as a list are joined into "- " lines
#   * "null"/"none"/"" strings are treated as null (in gold and prediction)
#   * ages compare as number+unit ("18" == "18 years")
# The strict metrics remain the measure of format reliability.
# ---------------------------------------------------------------------------
_AGE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:years?|yrs?|y)?$")


def _null(v):
    if v is None:
        return None
    if isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a"):
        return None
    return v


def norm_age(v):
    v = _null(v)
    if v is None:
        return None
    s = re.sub(r"\s+", " ", str(v).strip().lower())
    m = _AGE_RE.match(s)
    return (m.group(1), "years") if m else s


def coerce_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, list):
        return "\n".join("- " + _BULLET_RE.sub("", str(x)).strip() for x in v if str(x).strip())
    return v if isinstance(v, str) else str(v)


def score_example_content(raw: str, gold: dict, source: str) -> dict:
    obj, _ = parse_prediction(raw, repair=True)
    p = obj if isinstance(obj, dict) else {}
    ok = obj is not None
    row = {"parsed": float(ok)}
    row["min_age"] = float(ok and norm_age(p.get("min_age")) == norm_age(gold.get("min_age")))
    row["max_age"] = float(ok and norm_age(p.get("max_age")) == norm_age(gold.get("max_age")))
    row["sex"] = float(ok and norm_scalar(p.get("sex")) == norm_scalar(gold.get("sex")))
    for f in TEXT_FIELDS:
        short = f.replace("_criteria_text", "")
        pred_text = coerce_text(p.get(f)) if ok else ""
        gold_text = coerce_text(gold.get(f))
        row[f"{short}_tok_f1"] = token_f1(pred_text, gold_text) if ok else 0.0
        pr, rc, fl = line_prf(pred_text, gold_text) if ok else (0.0, 0.0, 0.0)
        row[f"{short}_line_p"], row[f"{short}_line_r"], row[f"{short}_line_f1"] = pr, rc, fl
        row[f"{short}_ungrounded"] = ungrounded_fraction(pred_text, source) if ok else None
    row["composite_content"] = (
        row["min_age"] + row["max_age"] + row["sex"]
        + row["inclusion_line_f1"] + row["exclusion_line_f1"]) / 5
    return row
