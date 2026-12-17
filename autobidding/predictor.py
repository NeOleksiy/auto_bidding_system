"""Small inference-only representation of the trained one-hot logistic model."""

import hashlib
from pathlib import Path

import numpy as np

CATEGORIES = ("campaign", *[f"cat{i}" for i in range(1, 10)])


class Predictor:
    def __init__(self, path: Path):
        self.version = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        with np.load(path, allow_pickle=False) as artifact:
            if int(artifact["format_version"].item()) != 1:
                raise ValueError("Unsupported artifact format")
            if tuple(artifact["features"].tolist()) != CATEGORIES:
                raise ValueError("Unexpected feature order")
            if int(artifact["horizon_days"].item()) != 30:
                raise ValueError("Expected the 30-day logistic model")
            self.intercept = float(artifact["intercept"].item())
            self.clock = artifact["clock"].copy()
            if self.clock.shape != (2,) or not np.isfinite(self.clock).all():
                raise ValueError("Invalid clock weights")
            self.weights = {}
            for i, name in enumerate(CATEGORIES):
                values, weights = artifact[f"category_{i}"], artifact[f"weight_{i}"]
                if values.ndim != 1 or values.shape != weights.shape:
                    raise ValueError("Invalid categorical weights")
                if not np.isfinite(weights).all() or len(np.unique(values)) != len(values):
                    raise ValueError("Invalid categories")
                self.weights[name] = dict(zip(values.tolist(), weights.tolist(), strict=True))
        if not np.isfinite(self.intercept):
            raise ValueError("Invalid intercept")

    def predict(self, context: dict) -> float:
        score = self.intercept
        for name in CATEGORIES:
            score += self.weights[name].get(context[name], 0.0)
        phase = (context["timestamp"] % 86400) * (2 * np.pi / 86400)
        # Training used float32 clock features in the sparse matrix.
        score += float(np.float32(np.sin(phase))) * self.clock[0]
        score += float(np.float32(np.cos(phase))) * self.clock[1]
        # Stable sigmoid, including very large positive/negative logits.
        if score >= 0:
            return float(1.0 / (1.0 + np.exp(-score)))
        exponential = np.exp(score)
        return float(exponential / (1.0 + exponential))
