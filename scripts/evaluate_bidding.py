"""Conditional historical replay: UCB1 / disjoint LinUCB, with and without pConv."""

import argparse
import json

import duckdb
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from numba import njit

from scripts.train_catboost import features
from scripts.train_models import CUTS, ROOT

ARMS = np.array([0.5, 0.75, 1.0, 1.25, 1.5])


@njit
def update(kind, campaign, arm, x, reward, counts, totals, inverse, vectors):
    counts[campaign, arm] += 1
    totals[campaign, arm] += reward
    if kind == 2:
        a = inverse[campaign, arm]
        v = a @ x
        inverse[campaign, arm] = a - np.outer(v, v) / (1.0 + x @ v)
        vectors[campaign, arm] += reward * x


@njit
def replay(
    timestamp,
    campaign,
    costs,
    event,
    probability,
    base,
    budget,
    bmax,
    kind,
    use_pconv,
    prevalence,
    horizon,
    stop,
    alpha,
):
    n, campaigns = len(timestamp), len(base)
    dim = 6 if use_pconv else 5
    counts = np.zeros((campaigns, 5), dtype=np.int64)
    attempts = np.zeros((campaigns, 5), dtype=np.int64)
    totals = np.zeros((campaigns, 5))
    inverse = np.zeros((campaigns, 5, dim, dim))
    for c in range(campaigns):
        for a in range(5):
            inverse[c, a] = np.eye(dim)
    vectors = np.zeros((campaigns, 5, dim))
    spent = np.zeros(campaigns)
    day = np.full(campaigns, -1, dtype=np.int64)
    bought = np.zeros(n, dtype=np.bool_)
    actions = np.full(n, -1, dtype=np.int8)
    contexts = np.zeros((n, dim))
    queue = np.empty(n, dtype=np.int64)
    head, tail, updates = 0, 0, 0
    maxevent = int(event.max()) + 1 if n else 0
    owner = np.full(maxevent, -1, dtype=np.int64)
    # Track all mature rewards and spend by test/warmup using exported row indices.
    for i in range(n):
        t, c = timestamp[i], campaign[i]
        if kind != 0:
            while head < tail and timestamp[queue[head]] + horizon <= t:
                j = queue[head]
                reward = 1.0 if event[j] >= 0 and owner[event[j]] == j else 0.0
                update(
                    kind,
                    campaign[j],
                    actions[j],
                    contexts[j],
                    reward,
                    counts,
                    totals,
                    inverse,
                    vectors,
                )
                updates += 1
                head += 1
        current_day = t // 86400
        if day[c] != current_day:
            spent[c] = 0.0
            day[c] = current_day
        remaining = budget[c] - spent[c]
        if remaining <= 1e-12 or base[c] <= 0:
            continue
        fraction = (t % 86400) / 86400.0
        balance = remaining / budget[c]
        pacing = min(2.0, max(0.25, balance / max(1.0 - fraction, 0.01)))
        phase = fraction * 2.0 * np.pi
        x = np.empty(dim)
        x[0], x[1], x[2], x[3], x[4] = 1.0, np.sin(phase), np.cos(phase), balance, fraction
        if use_pconv:
            x[5] = probability[i]
        arm = 2  # multiplier 1.0 for the two fixed policies
        if kind != 0:
            if counts[c].min() == 0:
                # Spread trials across arms even when feedback is still pending.
                arm = np.argmin(attempts[c])
            elif kind == 1:
                score = totals[c] / counts[c] + alpha * np.sqrt(
                    2.0 * np.log(1.0 + counts[c].sum()) / counts[c]
                )
                arm = np.argmax(score)
            else:
                scores = np.empty(5)
                for a in range(5):
                    ax = inverse[c, a] @ x
                    scores[a] = vectors[c, a] @ ax + alpha * np.sqrt(max(0.0, x @ ax))
                arm = np.argmax(scores)
        bid = base[c] * ARMS[arm] * pacing
        if use_pconv:
            bid *= probability[i] / max(prevalence, 1e-12)
        bid = min(bid, bmax[c], remaining)
        actions[i] = arm
        attempts[c, arm] += 1
        contexts[i] = x
        # Cost and outcomes are read by the environment only, after the action.
        if bid >= costs[i]:
            bought[i] = True
            spent[c] += costs[i]
            if event[i] >= 0:
                owner[event[i]] = i
            if kind != 0:
                queue[tail] = i
                tail += 1
        elif kind != 0:
            update(kind, c, arm, x, 0.0, counts, totals, inverse, vectors)
            updates += 1
    # Do NOT flush pending outcomes after stop: they cannot affect past decisions.
    assert np.all(spent <= budget + 1e-9)
    return bought, actions, counts, totals, inverse, vectors, updates, tail - head


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon-days", type=int, choices=[1, 30], default=1)
    args = parser.parse_args()
    h = args.horizon_days * 86400
    out = ROOT / f"reports/bidding/{args.horizon_days}d"
    state_dir = ROOT / f"models/bidding/{args.horizon_days}d"
    out.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / f"reports/catboost/{args.horizon_days}d/run.json").read_text())
    db = duckdb.connect(str(ROOT / "data/eda.duckdb"), read_only=True)
    db.execute("SET threads=1")
    db.execute("SET memory_limit='1GB'")
    midpoint = sum(CUTS) // 2
    calibration_stop = midpoint if args.horizon_days == 1 else CUTS[1]
    start = midpoint + h if args.horizon_days == 1 else CUTS[1]
    end = int(db.sql("SELECT max(timestamp)+1 FROM d").fetchall()[0][0])
    stop = end - h if args.horizon_days == 1 else end
    settings = db.sql(f"""SELECT campaign, median(cost) base,
        sum(cost)/({calibration_stop - CUTS[0]}/86400.)*.5 budget
        FROM d WHERE timestamp>={CUTS[0]} AND timestamp<{calibration_stop}
        GROUP BY campaign ORDER BY campaign""").df()
    frame = db.sql(
        f"SELECT * FROM d WHERE timestamp>={start} AND timestamp<{stop} ORDER BY timestamp,uid,campaign"
    ).df()
    known = frame.campaign.isin(settings.campaign)
    excluded = int((~known).sum())
    frame = frame.loc[known].reset_index(drop=True)
    cats = settings.campaign.to_numpy()
    campaigns = np.searchsorted(cats, frame.campaign.to_numpy())
    base, budget = settings.base.to_numpy(), settings.budget.to_numpy()
    model = CatBoostClassifier()
    model.load_model(str(ROOT / f"models/catboost/{args.horizon_days}d/model.cbm"))
    probabilities = model.predict_proba(
        Pool(features(frame), cat_features=model.get_cat_feature_indices())
    )[:, 1]
    is_positive = (frame.conversion == 1) & (frame.conversion_timestamp - frame.timestamp <= h)
    keys = pd.MultiIndex.from_frame(frame[["uid", "conversion_id", "conversion_timestamp"]])
    event = np.full(len(frame), -1, dtype=np.int64)
    event[is_positive] = pd.factorize(keys[is_positive], sort=False)[0]
    timestamp = frame.timestamp.to_numpy(dtype=np.int64)
    costs = frame.cost.to_numpy(dtype=np.float64)
    test = timestamp >= CUTS[1]
    daily, results, allocations = [], [], []
    for kind, name in [(0, "fixed"), (1, "ucb"), (2, "linucb")]:
        for use_pconv in [False, True]:
            label = name + ("+pconv" if use_pconv else "")
            print(f"Replay {args.horizon_days}d {label}: {len(frame)} rows", flush=True)
            bought, actions, counts, totals, inverse, vectors, updates, pending = replay(
                timestamp,
                campaigns,
                costs,
                event,
                probabilities,
                base,
                budget,
                5 * base,
                kind,
                use_pconv,
                cfg["prevalence"],
                h,
                stop,
                0.1,
            )
            chosen = bought & test
            unique = np.unique(event[chosen & (event >= 0)])
            spend = float(costs[chosen].sum())
            # Days are fixed 86400-second intervals; last day has fewer opportunities.
            distinct_days = np.unique(timestamp[test] // 86400)
            allocated = float(budget.sum() * len(distinct_days))
            per_day = pd.DataFrame(
                {"day": timestamp // 86400, "campaign": campaigns, "cost": costs * bought}
            )
            spend_groups = per_day.groupby(["day", "campaign"]).cost.sum()
            assert all(value <= budget[c] + 1e-8 for (_, c), value in spend_groups.items())
            results.append(
                {
                    "policy": label,
                    "test_rows": int(test.sum()),
                    "spend": spend,
                    "allocated_budget": allocated,
                    "budget_utilization": spend / allocated,
                    "purchased": int(chosen.sum()),
                    "conversions": len(unique),
                    "cpa": spend / len(unique) if len(unique) else None,
                    "updates_before_end": int(updates),
                    "positive_credits": float(totals.sum()),
                    "pending_at_end": int(pending),
                    "budget_violations": 0,
                }
            )
            for day in distinct_days:
                mask = chosen & (timestamp // 86400 == day)
                daily.append(
                    {
                        "policy": label,
                        "day": int(day),
                        "spend": float(costs[mask].sum()),
                        "conversions": len(np.unique(event[mask & (event >= 0)])),
                    }
                )
            for a, multiplier in enumerate(ARMS):
                allocations.append(
                    {
                        "policy": label,
                        "multiplier": multiplier,
                        "test_decisions": int(((actions == a) & test).sum()),
                        "observed_rewards": int(counts[:, a].sum()),
                        "positive_credits": float(totals[:, a].sum()),
                    }
                )
            joblib.dump(
                {
                    "counts": counts,
                    "totals": totals,
                    "inverse": inverse,
                    "vectors": vectors,
                    "horizon_days": args.horizon_days,
                    "campaign_ids": cats,
                    "arms": ARMS,
                    "note": "end-of-run learned parameters; not a resumable event checkpoint",
                },
                state_dir / f"{label}.joblib",
            )
    pd.DataFrame(results).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(daily).to_csv(out / "daily.csv", index=False)
    pd.DataFrame(allocations).to_csv(out / "arms.csv", index=False)
    (out / "run.json").write_text(
        json.dumps(
            {
                "horizon_days": args.horizon_days,
                "start": start,
                "stop": stop,
                "test_start": CUTS[1],
                "calibration_start": CUTS[0],
                "calibration_stop": calibration_stop,
                "excluded_unseen_campaign_rows": excluded,
                "warmup_rows": int((~test).sum()),
                "pconv": f"catboost/{args.horizon_days}d",
                "alpha": 0.1,
                "linucb_ridge": 1.0,
                "linucb_context": [
                    "intercept",
                    "sin_time",
                    "cos_time",
                    "budget_fraction",
                    "day_fraction",
                    "pconv_if_enabled",
                ],
                "arms": ARMS.tolist(),
                "budget_fraction": 0.5,
                "max_bid_multiplier": 5,
                "pacing_range": [0.25, 2.0],
                "feedback": "purchases mature after the full horizon; losses immediately return 0",
                "last_touch": "last selected positive impression per composite event",
                "interpretation": "conditional replay on logged purchases; cost is a hypothetical threshold",
                "observation_boundary": "assume labels complete for the declared horizon; source does not prove completeness",
            },
            indent=2,
        )
        + "\n"
    )
    print(pd.DataFrame(results).to_string(index=False), flush=True)
    db.close()


if __name__ == "__main__":
    main()
