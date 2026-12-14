"""eval/report.py must rebuild the committed v2 RESULTS.md from the committed
predictions and judge cache. A deliberate change to scoring will fail here: check
the diff, then regenerate the committed results."""

import contextlib
import importlib.util
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _paths

COMMITTED = _paths.ROOT / "eval" / "sample_results" / "results_v2"


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed")
class ReportReproductionTest(unittest.TestCase):
    def test_report_matches_committed_results(self):
        import numpy as np

        import _dataset
        import common
        import judge
        import report

        data_folder, _ = _dataset.build()
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            for path in COMMITTED.glob("*.jsonl"):
                shutil.copy(path, results)
            with mock.patch.object(common, "TEST_PATH", data_folder / "mlx_data" / "test.jsonl"), \
                    mock.patch.object(common, "RESULTS_DIR", results), \
                    mock.patch.object(report, "RESULTS_DIR", results), \
                    mock.patch.object(judge, "CACHE_PATH", results / "judge_cache.jsonl"), \
                    mock.patch.object(report, "rng", np.random.default_rng(0)), \
                    mock.patch.object(sys, "argv", ["report.py"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                report.main()
            self.maxDiff = None
            self.assertEqual((results / "RESULTS.md").read_text().splitlines(),
                             (COMMITTED / "RESULTS.md").read_text().splitlines())


if __name__ == "__main__":
    unittest.main()
