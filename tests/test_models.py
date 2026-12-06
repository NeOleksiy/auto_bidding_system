"""Check pre-impression features and a complete small training run."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from scripts.train_models import CATEGORIES, ROOT, transform


class ModelTest(unittest.TestCase):
    def test_unknown_categories_and_future_fields(self):
        frame = pd.DataFrame({c: [1, 2] for c in CATEGORIES})
        encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(frame)
        frame["timestamp"] = [0, 86400]
        expected = transform(frame, encoder).toarray()
        for c in ["conversion", "click", "cost", "uid", "conversion_timestamp"]:
            frame[c] = [999, 888]
        np.testing.assert_array_equal(expected, transform(frame, encoder).toarray())
        frame.loc[:, CATEGORIES] = 123456
        unknown = transform(frame, encoder).toarray()
        self.assertTrue(np.isfinite(unknown).all())
        self.assertTrue((unknown[:, :-2] == 0).all())
        np.testing.assert_allclose(unknown[0, -2:], unknown[1, -2:])

    def test_small_training_run(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            db = duckdb.connect(str(folder / "input.duckdb"))
            frame = pd.DataFrame({c: [i % 3 for i in range(120)] for c in CATEGORIES})
            frame["timestamp"] = [i * 20000 for i in range(120)]
            frame["uid"] = np.arange(120)
            frame["conversion"] = [int(i % 3 == 0) for i in range(120)]
            db.execute("CREATE TABLE d AS SELECT * FROM frame")
            db.close()
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/train_models.py"),
                    "--database",
                    str(folder / "input.duckdb"),
                    "--output",
                    str(folder / "report"),
                    "--model-dir",
                    str(folder / "models"),
                    "--epochs",
                    "1",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                env={**os.environ, "MPLCONFIGDIR": str(folder / "mpl")},
            )
            result = pd.read_csv(folder / "report/metrics.csv")
            self.assertEqual(len(result), 4)
            config = json.loads((folder / "report/run.json").read_text())
            self.assertEqual(sum(p["rows"] for p in config["counts"].values()), 120)
            constant = joblib.load(folder / "models/constant.joblib")
            expected = frame.loc[frame.timestamp < 1602720, "conversion"].mean()
            self.assertAlmostEqual(constant["probability"], expected)
            self.assertTrue(np.isfinite(result.log_loss).all())
            search = pd.read_csv(folder / "report/validation_search.csv")
            self.assertAlmostEqual(config["validation_log_loss"], search.log_loss.min())


if __name__ == "__main__":
    unittest.main()
