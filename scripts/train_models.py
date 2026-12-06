"""Train a constant baseline and batched logistic regression on chronological Criteo splits."""

import argparse
import json
import time
import warnings
from pathlib import Path

import duckdb
import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.preprocessing import OneHotEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ["campaign", *[f"cat{i}" for i in range(1, 10)]]
CUTS = (1602720, 2136960)


def transform(frame, encoder):
    """Only pre-impression features; unknown categories have an all-zero encoding."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        categorical = encoder.transform(frame[CATEGORIES])
    phase = (frame["timestamp"].to_numpy() % 86400) * (2 * np.pi / 86400)
    clock = np.column_stack((np.sin(phase), np.cos(phase))).astype(np.float32)
    return sparse.hstack((categorical, sparse.csr_matrix(clock)), format="csr")


def metrics(y, prediction):
    return {
        "rows": len(y),
        "positive_rate": float(np.mean(y)),
        "log_loss": float(log_loss(y, prediction, labels=[0, 1])),
        "average_precision": float(average_precision_score(y, prediction)),
        "brier_score": float(brier_score_loss(y, prediction)),
        "mean_prediction": float(np.mean(prediction)),
    }


def batches(db, condition, batch_size):
    columns = ",".join(["timestamp", *CATEGORIES, "conversion"])
    cursor = db.execute(
        f"SELECT {columns} FROM d WHERE {condition} ORDER BY timestamp,uid,campaign"
    )
    while True:
        frame = cursor.fetch_df_chunk(max(1, batch_size // 2048))
        if frame.empty:
            break
        yield frame


def predict(db, condition, batch_size, encoder, model):
    targets, probabilities, campaigns = [], [], []
    for frame in batches(db, condition, batch_size):
        targets.append(frame.conversion.to_numpy(dtype=np.int8))
        campaigns.append(frame.campaign.to_numpy())
        probabilities.append(model.predict_proba(transform(frame, encoder))[:, 1])
    return np.concatenate(targets), np.concatenate(probabilities), np.concatenate(campaigns)


def calibration(y, prediction):
    frame = pd.DataFrame({"prediction": prediction, "target": y})
    frame["bin"] = pd.cut(frame.prediction, np.linspace(0, 1, 11), include_lowest=True)
    return (
        frame.groupby("bin", observed=True)
        .agg(rows=("target", "size"), predicted=("prediction", "mean"), observed=("target", "mean"))
        .reset_index()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=ROOT / "data/eda.duckdb")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/models")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/pconv")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=100352)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2048:
        parser.error("epochs must be positive and batch-size must be at least 2048")
    args.output.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    db = duckdb.connect(str(args.database), read_only=True)
    db.execute("SET memory_limit='1GB'")
    db.execute("SET threads=1")
    train, validation, test = (
        f"timestamp < {CUTS[0]}",
        f"timestamp >= {CUTS[0]} AND timestamp < {CUTS[1]}",
        f"timestamp >= {CUTS[1]}",
    )
    counts = {}
    for name, condition in [("train", train), ("validation", validation), ("test", test)]:
        n, positives = db.execute(
            f"SELECT count(*),sum(conversion) FROM d WHERE {condition}"
        ).fetchall()[0]
        counts[name] = {"rows": n, "positives": int(positives)}
    prevalence = counts["train"]["positives"] / counts["train"]["rows"]
    categories = [
        db.sql(f"SELECT DISTINCT {c} FROM d WHERE {train} ORDER BY {c}").df()[c].to_numpy()
        for c in CATEGORIES
    ]
    encoder = OneHotEncoder(categories=categories, handle_unknown="ignore", dtype=np.float32)
    encoder.fit(
        pd.DataFrame({c: [values[0]] for c, values in zip(CATEGORIES, categories, strict=True)})
    )
    history, candidates = [], []
    # Two regularization values; choose alpha and epoch using validation log loss only.
    for alpha in [1e-6, 1e-5]:
        model = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=alpha,
            learning_rate="constant",
            eta0=0.01,
            average=True,
            random_state=42,
            shuffle=True,
        )
        for epoch in range(1, args.epochs + 1):
            seen = 0
            for frame in batches(db, train, args.batch_size):
                model.partial_fit(
                    transform(frame, encoder), frame.conversion.to_numpy(), classes=[0, 1]
                )
                seen += len(frame)
            assert seen == counts["train"]["rows"]
            y, probability, _ = predict(db, validation, args.batch_size, encoder, model)
            row = {"alpha": alpha, "epoch": epoch, **metrics(y, probability)}
            history.append(row)
            print(json.dumps(row), flush=True)
            if not candidates or row["log_loss"] < min(x[0] for x in candidates):
                path = args.model_dir / "logistic.joblib"
                joblib.dump({"encoder": encoder, "model": model}, path)
                candidates.append((row["log_loss"], alpha, epoch))
    pd.DataFrame(history).to_csv(args.output / "validation_search.csv", index=False)
    best_loss, best_alpha, best_epoch = min(candidates)
    bundle = joblib.load(args.model_dir / "logistic.joblib")
    results = []
    for name, condition in [("validation", validation), ("test", test)]:
        y, probability, campaigns = predict(
            db, condition, args.batch_size, encoder, bundle["model"]
        )
        results.append(
            {"split": name, "model": "constant", **metrics(y, np.full(len(y), prevalence))}
        )
        results.append({"split": name, "model": "logistic", **metrics(y, probability)})
        if name == "test":
            curve = calibration(y, probability)
            curve.to_csv(args.output / "calibration.csv", index=False)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot([0, 1], [0, 1], "--", color="grey", label="Идеальная калибровка")
            ax.plot(curve.predicted, curve.observed, "o-", label="Логистическая регрессия")
            ax.set(xlabel="Средний прогноз", ylabel="Доля конверсий", title="Калибровка на test")
            ax.legend()
            fig.tight_layout()
            fig.savefig(args.output / "calibration.png", dpi=130)
            plt.close(fig)
            # Campaign identifiers are public anonymized groups; no user/event IDs are exported.
            slices = []
            for campaign in np.unique(campaigns):
                mask = campaigns == campaign
                slices.append(
                    {
                        "campaign": int(campaign),
                        "rows": int(mask.sum()),
                        "positive_rate": float(y[mask].mean()),
                        "log_loss": float(log_loss(y[mask], probability[mask], labels=[0, 1])),
                        "brier_score": float(brier_score_loss(y[mask], probability[mask])),
                    }
                )
            pd.DataFrame(slices).to_csv(args.output / "campaign_metrics.csv", index=False)
    pd.DataFrame(results).to_csv(args.output / "metrics.csv", index=False)
    config = {
        "split_boundaries": list(CUTS),
        "counts": counts,
        "features": CATEGORIES + ["sin_time", "cos_time"],
        "alpha_candidates": [1e-6, 1e-5],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "selected_alpha": best_alpha,
        "selected_epoch": best_epoch,
        "validation_log_loss": best_loss,
        "train_prevalence": prevalence,
        "seed": 42,
        "learning_rate": "constant",
        "eta0": 0.01,
        "average": True,
        "class_weight": None,
        "calibration": "none",
        "sklearn_version": sklearn.__version__,
        "seconds": round(time.perf_counter() - start, 1),
        "source": (
            json.loads((ROOT / "reports/eda/manifest.json").read_text())
            if args.database.resolve() == (ROOT / "data/eda.duckdb").resolve()
            else {"database": args.database.name, "custom_input": True}
        ),
    }
    (args.output / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    joblib.dump({"probability": prevalence}, args.model_dir / "constant.joblib")
    db.close()
    print(pd.DataFrame(results).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
