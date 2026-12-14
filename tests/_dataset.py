"""Rebuild the train/valid/test split from the committed labeled data, in a temp
folder, by running the repo's own data scripts.

A whitespace tokenizer stands in for Mistral's so no download or model licence is
needed. The tokenizer only matters for truncating long documents, and no test
example is long enough to be truncated, so the test set is the real one (the
report reproduction test would fail otherwise).
"""

import contextlib
import functools
import importlib.util
import io
import json
import random
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import _paths

if importlib.util.find_spec("transformers") is None:  # only imported at module top
    stub = types.ModuleType("transformers")
    stub.AutoTokenizer = None
    sys.modules["transformers"] = stub

import prepare_finetune_dataset  # noqa: E402
import prepare_mlx_data  # noqa: E402

LABELED = _paths.ROOT / "data" / "clinical_trials_labeled_deepseek.jsonl"


class WhitespaceTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = []
        for message in messages:
            ids += [message["role"], *message["content"].split()]
        return ids + (["assistant"] if add_generation_prompt else [])


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


@functools.lru_cache(maxsize=None)
def build():
    """Return (folder, splits); splits maps name -> list of cleaned records."""
    tmp = tempfile.TemporaryDirectory()
    folder = Path(tmp.name)
    (folder / LABELED.name).write_bytes(LABELED.read_bytes())

    with contextlib.redirect_stdout(io.StringIO()):
        with mock.patch.object(prepare_finetune_dataset, "HERE", folder):
            random.seed(0)  # the script seeds at import; reseed so test order cannot matter
            prepare_finetune_dataset.main()
        with mock.patch.object(prepare_mlx_data, "DATA_DIR", folder), \
                mock.patch.object(prepare_mlx_data, "OUT_DIR", folder / "mlx_data"), \
                mock.patch.object(prepare_mlx_data, "_tokenizer", WhitespaceTokenizer()):
            random.seed(0)
            prepare_mlx_data.main()

    train = read_jsonl(folder / "train.jsonl")
    evaluation = read_jsonl(folder / "eval.jsonl")
    # Same shuffle as prepare_mlx_data.main, kept here because its output drops the NCT IDs.
    shuffled = list(evaluation)
    random.Random(0).shuffle(shuffled)
    half = int(len(shuffled) * prepare_mlx_data.VALID_FRACTION_OF_EVAL)
    splits = {"train": train, "valid": shuffled[:half], "test": shuffled[half:]}

    build.tmp = tmp  # keep the folder alive until the test run ends
    return folder, splits
