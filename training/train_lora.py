"""
LoRA/QLoRA fine-tune of Mistral-7B-Instruct on the eligibility-extraction
task, via MLX -- the Apple Silicon-native path (see prepare_mlx_data.py for
why this replaced a transformers+peft+bitsandbytes approach: bitsandbytes
has no working Apple Silicon backend, so that CUDA-oriented stack cannot
run on this machine at all).

This script is a thin orchestrator around mlx-lm's CLI tools, which are the
documented, supported interface for this framework (unlike peft/trl, MLX
doesn't expose an equivalently stable importable low-level training API) --
so it shells out to `mlx_lm.convert` and `mlx_lm.lora` rather than
reimplementing what they already do well.

Note the explicit --max-seq-length passed to mlx_lm.lora below: it must
match prompts.MAX_SEQ_LENGTH, which is what prepare_mlx_data.py used to
decide how much of each document's eligibility text to keep. The first run
of this script did NOT pass --max-seq-length at all, silently falling back
to mlx_lm.lora's default of 2048 -- since our chat template puts the
assistant's JSON completion last, and mlx_lm.lora truncates from the
right, long documents caused the completion to be truncated away entirely,
producing NaN loss (division by zero over zero unmasked tokens). Keeping
this flag wired through, and in sync with prepare_mlx_data.py, is what
fixes that.

Also note the batch-size/grad-accumulation-steps defaults below: the first
run at the correct --max-seq-length 4096 crashed with a Metal
"Insufficient Memory" error at --batch-size 4 (peak activation memory for
4096-token sequences at batch size 4 exceeded what a 32GB M2 Max can give
the GPU in one step). --batch-size 1 with --grad-accumulation-steps 4
gives the same effective batch size at a fraction of the peak memory. If
you still hit an OOM at batch-size 1, the next lever is lowering
prompts.MAX_SEQ_LENGTH itself (re-run prepare_mlx_data.py after changing
it) -- the truncation logic there works at any budget, it'll just truncate
eligibility text on more documents.

SECOND ROOT CAUSE of the NaN (found after the truncation fix): Mistral's chat
template drops system messages unless the user turn is last, so mlx_lm's
--mask-prompt offset overshot the true assistant start. The instructions now
live in the user turn (see prompts.py), prepare_mlx_data.py verifies mask
integrity, and run_with_nan_guard below aborts the run the moment a loss
line reads nan/inf instead of letting it burn hours.

Usage:
    python training/train_lora.py

Requires: pip install "mlx-lm[train]" transformers
The Mistral repo is gated on Hugging Face -- accept the license at
huggingface.co/mistralai/Mistral-7B-Instruct-v0.3 and run
`huggingface-cli login` before your first run.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import prepare_mlx_data
from prompts import BASE_MODEL_ID, MAX_SEQ_LENGTH

HERE = Path(__file__).parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default=BASE_MODEL_ID)
    p.add_argument("--quantized-model-dir", default=str(HERE / "mlx_model_4bit"))
    p.add_argument("--adapter-path", default=str(HERE / "adapters" / "mistral-eligibility-v1"))
    p.add_argument("--fine-tune-type", default="lora", choices=["lora", "dora", "full"])
    p.add_argument("--num-layers", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=1,
                    help="Kept small deliberately: at --max-seq-length 4096, "
                         "--batch-size 4 caused a Metal out-of-memory crash on "
                         "a 32GB M2 Max. Use --grad-accumulation-steps to "
                         "recover a larger effective batch size instead of "
                         "raising this.")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--grad-accumulation-steps", type=int, default=4,
                    help="Effective batch size = --batch-size * this. Set to "
                         "4 with batch-size 1 to match the effective batch "
                         "size of the original (OOMing) batch-size-4 config, "
                         "at a fraction of the peak memory.")
    p.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH,
                    help="Must match prompts.MAX_SEQ_LENGTH -- that's what "
                         "prepare_mlx_data.py used to truncate eligibility "
                         "text, so the assistant completion is guaranteed "
                         "to fit within this many tokens.")
    p.add_argument(
        "--skip-data-prep", action="store_true",
        help="Skip regenerating training/mlx_data/ (use once you've already "
             "run it and haven't changed data/train.jsonl or data/eval.jsonl)",
    )
    return p.parse_args()


# Matches mlx_lm.lora log lines such as "Iter 10: Train loss nan, ..." or
# "Iter 1: Val loss nan, ...". Loss values that are NaN/inf never recover.
NAN_PATTERN = re.compile(rb"loss\s+(nan|inf|-inf)\b", re.IGNORECASE)


def run(cmd: list) -> None:
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def run_with_nan_guard(cmd: list) -> None:
    """Run cmd, echoing its output live, and abort immediately if the loss
    becomes NaN/inf. Without this, mlx_lm.lora happily keeps 'training' for
    hours on a poisoned run."""
    print(f"\n$ {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    buf = b""
    bad_line = None
    try:
        while True:
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                break
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            buf += chunk
            *lines, buf = re.split(rb"[\r\n]", buf)
            for line in lines:
                if NAN_PATTERN.search(line):
                    bad_line = line.decode(errors="replace").strip()
                    break
            if bad_line:
                break
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
        raise

    if bad_line:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise SystemExit(
            "\nABORTED: loss became NaN/inf, so this run is unrecoverable.\n"
            f"  Offending log line: {bad_line}\n"
            "  Likely causes: examples with zero trainable tokens (prompt mask "
            "covering the whole sequence -- re-run data prep; its mask-integrity "
            "check should catch this), a learning rate that is too high, or "
            "fp16 overflow. Fix the cause and restart; do not resume this run."
        )
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def main():
    args = parse_args()

    if args.max_seq_length != MAX_SEQ_LENGTH:
        print(f"WARNING: --max-seq-length ({args.max_seq_length}) does not match "
              f"prompts.MAX_SEQ_LENGTH ({MAX_SEQ_LENGTH}) used by prepare_mlx_data.py. "
              f"If you changed one, change the other, or you'll reintroduce the "
              f"truncated-completion / NaN-loss bug this was fixed for.")

    if not args.skip_data_prep:
        prepare_mlx_data.main()

    quantized_dir = Path(args.quantized_model_dir)
    if not quantized_dir.exists():
        # Quantize once and reuse -- this is the "QLoRA" half of the setup:
        # the frozen base weights are 4-bit, only the LoRA adapter trains in
        # full precision, which is what keeps this comfortably inside 32GB
        # of unified memory.
        run([
            sys.executable, "-m", "mlx_lm.convert",
            "--hf-path", args.base_model,
            "--mlx-path", str(quantized_dir),
            "-q",
        ])
    else:
        print(f"Using existing quantized model at {quantized_dir}")

    run_with_nan_guard([
        sys.executable, "-m", "mlx_lm.lora",
        "--model", str(quantized_dir),
        "--train",
        "--data", str(HERE / "mlx_data"),
        "--adapter-path", args.adapter_path,
        "--fine-tune-type", args.fine_tune_type,
        "--num-layers", str(args.num_layers),
        "--batch-size", str(args.batch_size),
        "--iters", str(args.iters),
        "--learning-rate", str(args.learning_rate),
        "--grad-accumulation-steps", str(args.grad_accumulation_steps),
        "--max-seq-length", str(args.max_seq_length),
        "--mask-prompt",
        "--grad-checkpoint",
    ])

    print(f"\nAdapter saved to {args.adapter_path}")
    print("Next: mlx_lm.fuse to merge the adapter into a standalone model, "
          "or load base model + adapter directly for the eval harness.")


if __name__ == "__main__":
    main()
