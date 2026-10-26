"""Merge the LoRA adapter into the 4-bit base model (mlx_lm.fuse) and VERIFY the
fused model still behaves like the evaluated adapter model.

Why verify: the base weights are 4-bit. Fusing de-quantizes each adapted layer,
adds the LoRA update, and re-quantizes -- which rounds the weights again, so the
fused model is not bit-identical to "base + adapter". This script generates
greedily on the first N test examples with the fused model and compares to the
predictions eval/infer.py saved for the adapter model (eval/results/
predictions_finetuned.jsonl). Greedy decoding is deterministic, so any
difference is due to the fusing, not to sampling.

    python serving/fuse_and_verify.py              # fuse, then check 20 examples
    python serving/fuse_and_verify.py --n 60
    python serving/fuse_and_verify.py --dequantize # fp16 fused model (~14 GB): exact merge, no re-quantization
    python serving/fuse_and_verify.py --skip-fuse  # re-run only the check

If the agreement is lower than you like, serve in adapter mode (the default in
serve.py) -- it IS the evaluated model.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

from common import (ADAPTER_PATH, QUANTIZED_MODEL_DIR, load_predictions,  # noqa: E402
                    load_test, parse_prediction)

FUSED = ROOT / "serving" / "fused-v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--dequantize", action="store_true")
    ap.add_argument("--skip-fuse", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=2400)
    args = ap.parse_args()

    ref = load_predictions("finetuned")
    if not ref:
        sys.exit("No eval/results/predictions_finetuned.jsonl to compare against. Run eval/infer.py first.")

    if not args.skip_fuse:
        cmd = [sys.executable, "-m", "mlx_lm.fuse", "--model", str(QUANTIZED_MODEL_DIR),
               "--adapter-path", str(ADAPTER_PATH), "--save-path", str(FUSED)]
        if args.dequantize:
            cmd.append("--dequantize")
        print("$", " ".join(cmd))
        subprocess.run(cmd, check=True)

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    model, tok = load(str(FUSED))
    sampler = make_sampler(temp=0.0)

    items = [it for it in load_test() if it["idx"] in ref][: args.n]
    exact = same_json = 0
    diffs = []
    for k, it in enumerate(items, 1):
        prompt = tok.apply_chat_template([{"role": "user", "content": it["user"]}],
                                         add_generation_prompt=True, tokenize=False)
        out = generate(model, tok, prompt=prompt, max_tokens=args.max_tokens, sampler=sampler)
        ref_raw = ref[it["idx"]]["raw"]
        e = out.strip() == ref_raw.strip()
        a, b = parse_prediction(out)[0], parse_prediction(ref_raw)[0]
        j = a is not None and a == b
        exact += e
        same_json += j
        if not j:
            diffs.append(it["idx"])
        print(f"  {k}/{len(items)} idx={it['idx']} identical_text={e} identical_json={j}")

    n = len(items)
    summary = {"checked": n, "identical_text": exact, "identical_parsed_json": same_json,
               "differing_idx": diffs, "dequantized": args.dequantize}
    (ROOT / "serving" / "fuse_check.json").write_text(json.dumps(summary, indent=2))
    print(f"\nFused vs adapter model on {n} examples: identical text {exact}/{n}, "
          f"identical parsed JSON {same_json}/{n}")
    print("Wrote serving/fuse_check.json. Serve it with: python serving/serve.py --mode fused")


if __name__ == "__main__":
    main()
