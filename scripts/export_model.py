"""Export the trusted local sklearn artifact to an inference-only NumPy file."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from autobidding.predictor import CATEGORIES, Predictor

ROOT = Path(__file__).resolve().parents[1]


def export(source: Path, destination: Path):
    # joblib is only read here, offline, from our own training output.
    bundle = joblib.load(source)
    encoder, model = bundle["encoder"], bundle["model"]
    if tuple(encoder.feature_names_in_) != CATEGORIES or model.loss != "log_loss":
        raise ValueError("Expected our one-hot logistic model")
    expected_size = sum(len(c) for c in encoder.categories_) + 2
    if model.coef_.shape != (1, expected_size):
        raise ValueError("Unexpected coefficient shape")
    output = {
        "format_version": np.array(1),
        "features": np.array(CATEGORIES),
        "horizon_days": np.array(30),
        "intercept": model.intercept_[0],
        "clock": model.coef_[0, -2:],
    }
    offset = 0
    for i, values in enumerate(encoder.categories_):
        output[f"category_{i}"] = values
        output[f"weight_{i}"] = model.coef_[0, offset : offset + len(values)]
        offset += len(values)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **output)
    Predictor(temporary)  # Reject a malformed artifact before replacing the active file.
    temporary.replace(destination)
    return {
        "model_type": "logistic_regression",
        "horizon_days": 30,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "artifact_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "artifact_bytes": destination.stat().st_size,
    }


def check_parity(source: Path, artifact: Path, database: Path):
    import duckdb

    from scripts.train_models import CUTS, transform

    bundle = joblib.load(source)
    db = duckdb.connect(str(database), read_only=True)
    columns = ",".join(["timestamp", *CATEGORIES])
    frame = db.sql(
        f"SELECT * FROM (SELECT {columns} FROM d WHERE timestamp>={CUTS[1]}) "
        "USING SAMPLE reservoir(4096 ROWS) REPEATABLE(42)"
    ).df()
    db.close()
    expected = bundle["model"].predict_proba(transform(frame, bundle["encoder"]))[:, 1]
    predictor = Predictor(artifact)
    actual = np.array([predictor.predict(row) for row in frame.to_dict("records")])
    error = float(np.abs(expected - actual).max())
    if error > 2e-6:
        raise ValueError(f"Inference differs from sklearn: {error}")
    return {
        "rows": len(frame),
        "seed": 42,
        "max_absolute_error": error,
        "tolerance": 2e-6,
        "model_version": predictor.version,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "models/pconv/logistic.joblib")
    parser.add_argument("--output", type=Path, default=ROOT / "models/serving/logistic.npz")
    parser.add_argument("--check-database", type=Path)
    args = parser.parse_args()
    metadata = export(args.source, args.output)
    report = ROOT / "reports/serving"
    report.mkdir(parents=True, exist_ok=True)
    (report / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.check_database:
        parity = check_parity(args.source, args.output, args.check_database)
        (report / "parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
