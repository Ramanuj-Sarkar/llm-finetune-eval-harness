"""Serve the fine-tuned eligibility extractor behind an OpenAI-compatible HTTP API
using mlx-lm's built-in server (Apple Silicon; vLLM needs CUDA so it can't be used here).

Two modes:
  adapter (default)  4-bit base model + LoRA adapter loaded at startup. This is
                     EXACTLY the model that eval/ scored, so use it for the demo.
  fused              the merged model produced by serving/fuse_and_verify.py.
                     One self-contained directory (easier to ship/upload), but
                     fusing re-quantizes the 4-bit weights, so outputs can drift
                     slightly from the evaluated model -- fuse_and_verify.py
                     measures how much.

Usage (from the repo root):
    python serving/serve.py                  # http://127.0.0.1:8080
    python serving/serve.py --mode fused --port 8081
Then, in another terminal:
    python serving/extract_client.py NCT02055547

Notes: mlx_lm.server defaults to --max-tokens 512, which would cut off long
extractions (the longest gold output is ~1,800 tokens), so it is raised here.
Greedy decoding (--temp 0) matches the evaluation. mlx_lm.server is a
development server, not a production one.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "training" / "mlx_model_4bit"
ADAPTER = ROOT / "training" / "adapters" / "mistral-eligibility-v2"
FUSED = ROOT / "serving" / "fused-v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["adapter", "fused"], default="adapter")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-tokens", type=int, default=2400)
    args = ap.parse_args()

    cmd = [sys.executable, "-m", "mlx_lm.server", "--host", args.host, "--port", str(args.port),
           "--max-tokens", str(args.max_tokens), "--temp", "0.0"]
    if args.mode == "adapter":
        for p in (BASE, ADAPTER):
            if not p.exists():
                sys.exit(f"Missing {p}. Train first (python training/train_lora.py).")
        cmd += ["--model", str(BASE), "--adapter-path", str(ADAPTER)]
    else:
        if not FUSED.exists():
            sys.exit(f"Missing {FUSED}. Run: python serving/fuse_and_verify.py")
        cmd += ["--model", str(FUSED)]

    print("$", " ".join(cmd))
    print(f"\nServing on http://{args.host}:{args.port}  (Ctrl+C to stop)\n"
          f"Try: python serving/extract_client.py NCT02055547 --url http://{args.host}:{args.port}\n")
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
