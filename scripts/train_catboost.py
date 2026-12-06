"""CatBoost pConv for the original 30-day target and a separate one-day experiment."""

import argparse
import json

import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from scripts.train_models import CATEGORIES, CUTS, ROOT, calibration, metrics


def features(frame):
    result = frame[CATEGORIES].copy()
    for name in CATEGORIES:
        result[name] = result[name].astype(str)
    phase = (frame.timestamp.to_numpy() % 86400) * (2 * np.pi / 86400)
    result["sin_time"], result["cos_time"] = np.sin(phase), np.cos(phase)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon-days", type=int, choices=[1, 30], default=30)
    parser.add_argument("--iterations", type=int, default=400)
    args = parser.parse_args()
    horizon = args.horizon_days * 86400
    out = ROOT / f"reports/catboost/{args.horizon_days}d"
    model_dir = ROOT / f"models/catboost/{args.horizon_days}d"
    out.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(str(ROOT / "data/eda.duckdb"), read_only=True)
    db.execute("SET threads=2")
    db.execute("SET memory_limit='1GB'")
    midpoint = (CUTS[0] + CUTS[1]) // 2
    end = int(db.sql("SELECT max(timestamp)+1 FROM d").fetchall()[0][0])
    # The 1d target has a different task and embargo: no outcome used before its window closes.
    if args.horizon_days == 1:
        ranges = {
            "train": (0, CUTS[0] - horizon),
            "validation": (CUTS[0], midpoint),
            "test": (CUTS[1], end - horizon),
        }
    else:
        ranges = {"train": (0, CUTS[0]), "validation": (CUTS[0], CUTS[1]), "test": (CUTS[1], end)}
    columns = ",".join(["timestamp", *CATEGORIES])
    condition = f"conversion=1 AND conversion_timestamp-timestamp <= {horizon}"

    def load(start, stop):
        return db.sql(
            f"SELECT {columns}, CAST({condition} AS INTEGER) target FROM d "
            f"WHERE timestamp>={start} AND timestamp<{stop} ORDER BY timestamp,uid,campaign"
        ).df()

    train = load(*ranges["train"])
    valid = load(*ranges["validation"])
    prevalence = float(train.target.mean())
    counts = {"train": len(train), "validation": len(valid)}
    model = CatBoostClassifier(
        iterations=args.iterations,
        depth=6,
        learning_rate=0.08,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=42,
        thread_count=4,
        l2_leaf_reg=5,
        one_hot_max_size=10,
        max_ctr_complexity=1,
        boosting_type="Plain",
        has_time=True,
        allow_writing_files=False,
    )
    print(f"Training {args.horizon_days}d: {counts}", flush=True)
    train_pool = Pool(features(train), train.target, cat_features=CATEGORIES)
    valid_pool = Pool(features(valid), valid.target, cat_features=CATEGORIES)
    model.fit(train_pool, eval_set=valid_pool, early_stopping_rounds=40, verbose=50)
    model.save_model(str(model_dir / "model.cbm"))
    pd.DataFrame(
        {"feature": model.feature_names_, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    history = model.get_evals_result()
    pd.DataFrame(
        {
            "train_log_loss": history["learn"]["Logloss"],
            "validation_log_loss": history["validation"]["Logloss"],
        }
    ).to_csv(out / "learning_curve.csv", index=False)
    del train_pool, train
    results = []
    for split in ["validation", "test"]:
        frame = valid if split == "validation" else load(*ranges[split])
        probability = model.predict_proba(Pool(features(frame), cat_features=CATEGORIES))[:, 1]
        results.append(
            {
                "split": split,
                "model": "constant",
                **metrics(frame.target, np.full(len(frame), prevalence)),
            }
        )
        results.append({"split": split, "model": "catboost", **metrics(frame.target, probability)})
        if split == "test":
            counts["test"] = len(frame)
            calibration(frame.target, probability).to_csv(out / "calibration.csv", index=False)
    pd.DataFrame(results).to_csv(out / "metrics.csv", index=False)
    config = {
        "horizon_days": args.horizon_days,
        "ranges": ranges,
        "counts": counts,
        "best_iteration": model.get_best_iteration(),
        "tree_count": model.tree_count_,
        "params": model.get_params(),
        "prevalence": prevalence,
        "evaluation": "retrospective_30d" if args.horizon_days == 30 else "one_day_target_embargo",
        "model_ready_at": midpoint + horizon if args.horizon_days == 1 else None,
        "source": json.loads((ROOT / "reports/eda/manifest.json").read_text()),
    }
    (out / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    print(pd.DataFrame(results).to_string(index=False), flush=True)
    db.close()


if __name__ == "__main__":
    main()
