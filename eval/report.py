"""Aggregate predictions + metrics + judge scores into eval/results/RESULTS.md,
per_example.csv and (if matplotlib is installed) comparison.png.

Only test examples that every selected arm has a prediction for are scored, so
arms are always compared on the same, paired set. Confidence intervals are
percentile bootstrap over test examples (2000 resamples, seed 0); differences
between arms are paired bootstrap on per-example composite scores.

Usage:  python eval/report.py [--arms base fewshot finetuned]
"""

import argparse
import csv
import json

import numpy as np

from common import (ARMS, RESULTS_DIR, load_predictions, load_test, parse_prediction)
from judge import cache_key, load_cache
from metrics import score_example, score_example_content

N_BOOT = 2000
rng = np.random.default_rng(0)

FORMAT_ROWS = [("json_strict", "Valid JSON, nothing else (strict)"),
               ("json_lenient", "JSON recoverable (lenient)"),
               ("schema_ok", "Strict + exact schema")]
FIELD_ROWS = [("min_age", "min_age exact"), ("max_age", "max_age exact"),
              ("sex", "sex exact")]
TEXT_ROWS = [("inclusion_tok_f1", "Inclusion token-F1"), ("exclusion_tok_f1", "Exclusion token-F1"),
             ("inclusion_line_f1", "Inclusion criterion-F1"), ("exclusion_line_f1", "Exclusion criterion-F1"),
             ("inclusion_ungrounded", "Inclusion ungrounded lines (lower=better)"),
             ("exclusion_ungrounded", "Exclusion ungrounded lines (lower=better)")]


def boot_ci(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    means = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def fmt(m, lo, hi, pct=False):
    if np.isnan(m):
        return "n/a"
    return f"{m*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]" if pct else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def paired_diff(a, b):
    d = np.array(a, dtype=float) - np.array(b, dtype=float)
    means = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return d.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def ranks(x):
    x = np.asarray(x, dtype=float)
    order = x.argsort()
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):  # average ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = ap.parse_args()

    items = {it["idx"]: it for it in load_test()}
    preds = {a: load_predictions(a) for a in args.arms}
    arms = [a for a in args.arms if preds[a]]
    if not arms:
        raise SystemExit("No predictions found. Run eval/infer.py first.")
    idxs = sorted(set.intersection(*[set(preds[a]) for a in arms]))
    print(f"Scoring {len(idxs)} paired test examples across arms: {arms}")

    rows = {a: [score_example(preds[a][i]["raw"], items[i]["gold"], items[i]["source"]) for i in idxs]
            for a in arms}
    rows_c = {a: [score_example_content(preds[a][i]["raw"], items[i]["gold"], items[i]["source"]) for i in idxs]
              for a in arms}
    cache = load_cache()

    # judge scores per arm (None where unparseable / not yet judged)
    judge = {}
    for a in arms:
        js = []
        for i in idxs:
            obj, _ = parse_prediction(preds[a][i]["raw"])
            js.append(cache.get(cache_key(items[i]["source"], obj)) if obj is not None else None)
        judge[a] = js

    md = [f"# Evaluation results\n",
          f"Test set: **{len(idxs)}** held-out trials (split by NCT ID from the training data), "
          f"scored identically for every arm. Brackets are 95% bootstrap CIs over trials. "
          f"All arms use the same 4-bit Mistral-7B-Instruct-v0.3 weights and greedy decoding; "
          f"`finetuned` differs only by the LoRA adapter, `fewshot` by 2 in-context examples.\n"]

    def metric_table(title, spec, pct=True):
        trs = []
        for key, label in spec:
            cells = [fmt(*boot_ci([r[key] for r in rows[a]]), pct=pct) for a in arms]
            trs.append([label] + cells)
        md.append(f"## {title}\n\n" + table(["Metric"] + arms, trs) + "\n")

    metric_table("Output format reliability", FORMAT_ROWS)
    metric_table("Scalar fields (exact match)", FIELD_ROWS)
    metric_table("Free-text criteria vs. gold labels", TEXT_ROWS)

    md.append("## Composite (mean of 3 scalar exacts + 2 criterion-F1s; unparseable output = 0)\n\n"
              + table(["Arm", "Composite"], [[a, fmt(*boot_ci([r["composite"] for r in rows[a]]))] for a in arms])
              + "\n")

    comps = {a: [r["composite"] for r in rows[a]] for a in arms}
    diffs = []
    for hi, lo in [("finetuned", "fewshot"), ("finetuned", "base"), ("fewshot", "base")]:
        if hi in arms and lo in arms:
            m, l, h = paired_diff(comps[hi], comps[lo])
            sig = "yes" if (l > 0 or h < 0) else "no"
            diffs.append([f"{hi} - {lo}", f"{m:+.3f} [{l:+.3f}, {h:+.3f}]", sig])
    if diffs:
        md.append("## Paired differences in composite\n\n"
                  + table(["Comparison", "Mean diff [95% CI]", "CI excludes 0"], diffs) + "\n")

    # content-only view
    md.append(
        "## Content-only view\n\n"
        "Scores *what was extracted* after forgiving format deviations: JSON is recovered from prose or "
        "invalid escapes, list-valued criteria are joined into lines, the string `\"null\"` counts as null "
        "and ages compare as number+unit (`18` == `18 years`). The strict tables above remain the measure of "
        "format reliability. (This view was added after inspecting the v1 results, where format failures "
        "and gold-label artifacts were hiding content quality; see the cleaning notes in the README.)\n")
    cspec = [("min_age", "min_age exact"), ("max_age", "max_age exact"), ("sex", "sex exact"),
             ("inclusion_tok_f1", "Inclusion token-F1"), ("exclusion_tok_f1", "Exclusion token-F1"),
             ("inclusion_line_f1", "Inclusion criterion-F1"), ("exclusion_line_f1", "Exclusion criterion-F1"),
             ("inclusion_ungrounded", "Inclusion ungrounded lines (lower=better)"),
             ("exclusion_ungrounded", "Exclusion ungrounded lines (lower=better)"),
             ("composite_content", "Composite (content view)")]
    ctr = []
    for key, label in cspec:
        ctr.append([label] + [fmt(*boot_ci([x[key] for x in rows_c[a]]), pct=(key != "composite_content"))
                              for a in arms])
    ctr.append(["Parseable output (after repair)"] + [fmt(*boot_ci([x["parsed"] for x in rows_c[a]]), pct=True)
                                                       for a in arms])
    md.append(table(["Metric"] + arms, ctr) + "\n")
    cc = {a: [x["composite_content"] for x in rows_c[a]] for a in arms}
    cd = []
    for hi, lo in [("finetuned", "fewshot"), ("finetuned", "base"), ("fewshot", "base")]:
        if hi in arms and lo in arms:
            mm, l, h = paired_diff(cc[hi], cc[lo])
            cd.append([f"{hi} - {lo}", f"{mm:+.3f} [{l:+.3f}, {h:+.3f}]", "yes" if (l > 0 or h < 0) else "no"])
    if cd:
        md.append("Paired differences, content-view composite:\n\n"
                  + table(["Comparison", "Mean diff [95% CI]", "CI excludes 0"], cd) + "\n")

    # judge
    jrows, pool_j, pool_m = [], [], []
    for a in arms:
        got = [j for j in judge[a] if j]
        if not got:
            continue
        def avg(sec, k):
            return np.mean([j[sec][k] for j in got])
        err = np.mean([len(j.get("scalar_errors", [])) > 0 for j in got])
        jrows.append([a, f"{len(got)}/{len(idxs)}", f"{avg('inclusion','faithfulness'):.2f}",
                      f"{avg('inclusion','completeness'):.2f}", f"{avg('exclusion','faithfulness'):.2f}",
                      f"{avg('exclusion','completeness'):.2f}", f"{err*100:.0f}%"])
        for j, r in zip(judge[a], rows[a]):
            if j:
                pool_j.append((j["inclusion"]["completeness"] + j["exclusion"]["completeness"]) / 2)
                pool_m.append((r["inclusion_line_f1"] + r["exclusion_line_f1"]) / 2)
    if jrows:
        md.append("## LLM judge (DeepSeek, reference-free, blind to arm; 1-5)\n\n"
                  "Judged only on outputs that parsed as JSON (see the format table for the rest).\n\n"
                  + table(["Arm", "Judged", "Incl. faithful", "Incl. complete", "Excl. faithful",
                           "Excl. complete", "Any scalar flagged"], jrows) + "\n")
        rho = spearman(pool_j, pool_m)
        md.append(f"Judge completeness vs. automated criterion-F1, Spearman rho = **{rho:.2f}** "
                  f"(n={len(pool_j)}, all arms pooled). Because the gold labels and the judge are both "
                  f"DeepSeek, the judge is run reference-free (source text only) so it does not simply "
                  f"reward agreement with its own labeling.\n")
    else:
        md.append("## LLM judge\n\nNo judge scores yet. Run `python eval/judge.py`.\n")

    # operational
    ops = []
    for a in arms:
        recs = [preds[a][i] for i in idxs]
        ops.append([a, f"{np.mean([r['gen_tokens'] for r in recs]):.0f}",
                    f"{np.mean([r['seconds'] for r in recs]):.1f}s",
                    str(sum(r["hit_max_tokens"] for r in recs))])
    md.append("## Generation stats\n\n"
              + table(["Arm", "Mean output tokens", "Mean latency", "Hit max-token cap"], ops) + "\n")

    # failure cases
    focus = "finetuned" if "finetuned" in arms else arms[-1]
    worst = sorted(range(len(idxs)), key=lambda k: rows[focus][k]["composite"])[:5]
    md.append(f"## Lowest-scoring `{focus}` examples\n")
    for k in worst:
        i = idxs[k]
        raw = preds[focus][i]["raw"]
        md.append(f"### test idx {i} (composite {rows[focus][k]['composite']:.2f})\n\n"
                  f"**Source (first 700 chars):**\n```\n{items[i]['source'][:700]}\n```\n"
                  f"**Gold:**\n```json\n{json.dumps(items[i]['gold'], indent=1)[:1200]}\n```\n"
                  f"**Prediction:**\n```\n{raw[:1200]}\n```\n")

    (RESULTS_DIR / "RESULTS.md").write_text("\n".join(md))

    keys = list(rows[arms[0]][0])
    ckeys = list(rows_c[arms[0]][0])
    with open(RESULTS_DIR / "per_example.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "arm"] + keys + ["content_" + k for k in ckeys])
        for a in arms:
            for i, r, rc in zip(idxs, rows[a], rows_c[a]):
                w.writerow([i, a] + [r[k] for k in keys] + [rc[k] for k in ckeys])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels = ["min_age", "max_age", "sex",
                  "inclusion_line_f1", "exclusion_line_f1", "composite"]
        x = np.arange(len(labels))
        wdt = 0.8 / len(arms)
        fig, ax = plt.subplots(figsize=(11, 4.5))
        for n, a in enumerate(arms):
            vals = [np.mean([r[k] for r in rows[a]]) for k in labels]
            ax.bar(x + n * wdt, vals, wdt, label=a)
        ax.set_xticks(x + wdt * (len(arms) - 1) / 2)
        ax.set_xticklabels([l.replace("_", "\n") for l in labels], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("score")
        ax.legend()
        ax.set_title("Base vs few-shot vs fine-tuned (held-out test set)")
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "comparison.png", dpi=150)
    except ImportError:
        print("matplotlib not installed; skipped comparison.png")

    print(f"Wrote {RESULTS_DIR / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
