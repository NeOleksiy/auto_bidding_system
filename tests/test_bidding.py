"""Check delayed rewards, last-touch credit and budget constraints in replay."""

import unittest

import numpy as np
import pandas as pd

from scripts.evaluate_bidding import replay, update
from scripts.train_catboost import features
from scripts.train_models import CATEGORIES


class BiddingTest(unittest.TestCase):
    def run_policy(self, times, event, budget=100.0, kind=2):
        n = len(times)
        return replay(
            np.array(times, dtype=np.int64),
            np.zeros(n, dtype=np.int64),
            np.full(n, 0.1),
            np.array(event, dtype=np.int64),
            np.full(n, 0.5),
            np.ones(1),
            np.array([budget]),
            np.full(1, 5.0),
            kind,
            False,
            0.5,
            86400,
            max(times) + 1,
            0.1,
        )

    def test_delayed_last_touch(self):
        result = self.run_policy([0, 10, 20], [0, 0, -1])
        self.assertEqual(result[6], 0)
        self.assertEqual(result[7], 3)
        result = self.run_policy([0, 10, 20, 86401, 86411], [0, 0, -1, -1, -1])
        self.assertEqual(result[6], 2)
        self.assertEqual(result[3].sum(), 1)
        self.assertEqual(result[2].sum(), 2)
        changed = self.run_policy([0, 10, 20], [-1, -1, 7])
        np.testing.assert_array_equal(changed[1], self.run_policy([0, 10, 20], [0, 0, -1])[1])

    def test_daily_budget_and_both_bandits(self):
        for kind in [0, 1, 2]:
            result = self.run_policy([0, 1, 2, 86400, 86401], [-1] * 5, budget=0.15, kind=kind)
            self.assertEqual(result[0].sum(), 2)
            self.assertTrue(result[0][0])
            self.assertTrue(result[0][3])

    def test_linear_update(self):
        counts = np.zeros((1, 1), dtype=np.int64)
        totals = np.zeros((1, 1))
        inverse = np.eye(2).reshape(1, 1, 2, 2)
        vector = np.zeros((1, 1, 2))
        update(2, 0, 0, np.array([1.0, 0.0]), 1.0, counts, totals, inverse, vector)
        np.testing.assert_allclose(inverse[0, 0], np.diag([0.5, 1.0]))
        np.testing.assert_allclose(vector[0, 0], [1.0, 0.0])

    def test_catboost_features_exclude_outcomes(self):
        frame = pd.DataFrame({c: [1, 2] for c in CATEGORIES})
        frame["timestamp"] = [0, 86400]
        expected = features(frame)
        frame["conversion"] = [1, 0]
        frame["cost"] = [0.1, 0.3]
        frame["uid"] = [9, 8]
        pd.testing.assert_frame_equal(features(frame), expected)


if __name__ == "__main__":
    unittest.main()
