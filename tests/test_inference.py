"""Inference parity with sklearn and the HTTP contract, without private datasets."""

import json
import logging
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import OneHotEncoder

from autobidding.api import create_app
from autobidding.predictor import CATEGORIES, Predictor
from scripts.export_model import export
from scripts.train_models import transform


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        frame = pd.DataFrame({c: [1, 2, 1, 3] * 16 for c in CATEGORIES})
        frame["timestamp"] = np.arange(len(frame)) * 3000
        encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(
            frame[list(CATEGORIES)]
        )
        model = SGDClassifier(loss="log_loss", random_state=42).fit(
            transform(frame, encoder), np.array([0, 1, 0, 1] * 16)
        )
        cls.bundle = {"encoder": encoder, "model": model}
        cls.source = cls.root / "logistic.joblib"
        cls.destination = cls.root / "logistic.npz"
        joblib.dump(cls.bundle, cls.source)
        export(cls.source, cls.destination)
        cls.frame = frame

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_export_matches_sklearn(self):
        frame = self.frame.copy()
        frame.loc[0, "cat7"] = 9999
        expected = self.bundle["model"].predict_proba(transform(frame, self.bundle["encoder"]))[
            :, 1
        ]
        predictor = Predictor(self.destination)
        actual = [predictor.predict(row) for row in frame.to_dict("records")]
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)

    def test_predict_and_health(self):
        body = self.frame.iloc[0].to_dict()
        with TestClient(create_app(self.destination, self.root / "campaigns.sqlite3")) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/ready").status_code, 200)
            response = client.post("/v1/predict", json=body)
            self.assertEqual(response.status_code, 200)
            value = response.json()
            self.assertEqual(value["horizon_days"], 30)
            self.assertGreaterEqual(value["pconv"], 0)
            self.assertLessEqual(value["pconv"], 1)
            body["cat7"] = 999999
            self.assertEqual(client.post("/v1/predict", json=body).status_code, 200)
            metrics = client.get("/metrics").text
            self.assertIn("pconv_requests_total 2", metrics)

    def test_bad_requests(self):
        body = self.frame.iloc[0].to_dict()
        cases = [
            {},
            {**body, "cat1": "1"},
            {**body, "cat2": True},
            {**body, "timestamp": -1},
            {**body, "cost": 1},
            {**body, "cat9": 2**64},
            {**body, "timestamp": 1.5},
        ]
        with TestClient(create_app(self.destination, self.root / "campaigns.sqlite3")) as client:
            for invalid in cases:
                self.assertEqual(client.post("/v1/predict", json=invalid).status_code, 422)
            self.assertEqual(
                client.post(
                    "/v1/predict", content="bad json", headers={"Content-Type": "application/json"}
                ).status_code,
                422,
            )
            self.assertIn("pconv_errors_total 8", client.get("/metrics").text)

    def test_missing_and_corrupt_model_are_not_ready(self):
        corrupt = self.root / "corrupt.npz"
        corrupt.write_bytes(b"not a model")
        for path in [self.root / "missing.npz", corrupt]:
            with self.assertLogs("autobidding.api", level=logging.ERROR):
                with TestClient(create_app(path, self.root / "campaigns.sqlite3")) as client:
                    self.assertEqual(client.get("/health").status_code, 200)
                    self.assertEqual(client.get("/ready").status_code, 503)
                    self.assertEqual(
                        client.post("/v1/predict", json=self.frame.iloc[0].to_dict()).status_code,
                        503,
                    )

    def test_example_request_contract(self):
        from autobidding.api import PredictionRequest

        root = Path(__file__).resolve().parents[1]
        PredictionRequest.model_validate(json.loads((root / "examples/predict.json").read_text()))


if __name__ == "__main__":
    unittest.main()
