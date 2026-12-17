"""HTTP load test of a full decision + auction outcome cycle."""

import argparse
import asyncio
import csv
import itertools
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

from autobidding.predictor import Predictor
from scripts.load_test import ROOT, payloads, run_stage


class RoundClient:
    def __init__(self, client, campaign):
        self.client, self.campaign = client, campaign
        self.ids = itertools.count()

    async def post(self, path, *, json):
        index = next(self.ids)
        rid = f"load-{index}"
        base = f"/v1/campaigns/{self.campaign}"
        decision = await self.client.post(base + "/round", json={"round_id": rid, "context": json})
        if decision.status_code != 200:
            return decision
        body = decision.json()
        if body["status"] != "bid":
            body["pconv"] = -1
            return httpx.Response(200, json=body)
        # Wins remain pending until labels mature; losses immediately provide reward zero.
        won = (index * 37) % 101 < 20
        outcome = await self.client.post(
            base + f"/rounds/{rid}/outcome",
            json={"won": won, "cost_micros": body["bid_micros"] // 2 if won else 0},
        )
        if outcome.status_code != 200:
            return outcome
        balance = outcome.json()["budget_after_outcome"]
        if balance["spent_micros"] + balance["reserved_micros"] > balance["budget_micros"]:
            body["pconv"] = -1
        return httpx.Response(200, json=body)


async def benchmark(args):
    predictor = Predictor(args.model)
    contexts = payloads(args.model)
    campaign = contexts[0]["campaign"]
    for context in contexts:
        context["campaign"] = campaign
    expected = [predictor.predict(c) for c in contexts]
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{args.port}",
        timeout=2.0,
        trust_env=False,
        limits=httpx.Limits(max_connections=50, max_keepalive_connections=50),
    ) as client:
        for _ in range(150):
            try:
                ready = await client.get("/ready")
                if ready.status_code == 200 and ready.json()["model_version"] == predictor.version:
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.1)
        else:
            raise RuntimeError("Server did not become ready")
        config = {
            "daily_budget_micros": 10**12,
            "base_bid_micros": 10**6,
            "max_bid_micros": 5 * 10**6,
        }
        response = await client.put(f"/v1/campaigns/{campaign}", json=config)
        response.raise_for_status()
        rounds = RoundClient(client, campaign)
        await run_stage(rounds, contexts, expected, predictor.version, 20, 2.0, 50)
        summaries, timeline = [], []
        for rate in args.rates:
            for repeat in range(1, args.repeats + 1):
                row, seconds = await run_stage(
                    rounds, contexts, expected, predictor.version, rate, args.duration, 50
                )
                row.update(repeat=repeat, workers=args.workers)
                summaries.append(row)
                timeline.extend({"rate": rate, "repeat": repeat, **r} for r in seconds)
                print(json.dumps(row), flush=True)
        state = (await client.get(f"/v1/campaigns/{campaign}")).json()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("summary.csv", summaries), ("timeline.csv", timeline)]:
        with (args.output / name).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "campaign.json").write_text(json.dumps(state, indent=2) + "\n")
    metadata = {
        "unit": "round = POST /round + POST /outcome; target_rps and actual_rps count rounds",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "workers": args.workers,
        "rates": args.rates,
        "duration_s": args.duration,
        "repeats": args.repeats,
        "timeout_s": 2.0,
        "max_inflight": 50,
        "warmup_rounds": 40,
        "contexts": 256,
        "unknown_category_every": 7,
        "model_version": predictor.version,
        "wins_rule": "(round_index * 37) % 101 < 20; approximately 20%",
        "latency": "scheduled arrival to completed decision and outcome, including dispatch lag",
        "state": "fresh persistent SQLite WAL file, shared by workers; removed after benchmark",
        "host_note": "client and server share the host; no resource limits",
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    plot_results(summaries, args.output)


def plot_results(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for repeat in sorted({r["repeat"] for r in rows}):
        selected = [r for r in rows if r["repeat"] == repeat]
        axes[0].plot(
            [r["target_rps"] for r in selected],
            [r["p95_ms"] for r in selected],
            "o-",
            label=f"Прогон {repeat}",
        )
        axes[1].plot([r["target_rps"] for r in selected], [r["actual_rps"] for r in selected], "o-")
    axes[0].axhline(50, color="grey", linestyle="--", label="Цель: 50 мс")
    axes[0].set(xlabel="Задано, раундов/с", ylabel="p95 полного цикла, мс")
    axes[0].legend()
    axes[1].set(xlabel="Задано, раундов/с", ylabel="Успешных раундов/с")
    fig.suptitle(f"Решение + результат аукциона, workers={rows[0]['workers']}")
    fig.tight_layout()
    fig.savefig(output / "load.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--model", type=Path, default=ROOT / "models/serving/logistic.npz")
    parser.add_argument("--rates", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/serving/round_load/1w")
    args = parser.parse_args()
    if min(args.rates) < 1 or args.duration < 1 or args.repeats < 1:
        parser.error("rates, duration and repeats must be positive")
    (ROOT / "data").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "data", prefix="round-load-") as temporary:
        with (Path(temporary) / "server.log").open("w") as log:
            env = {
                **os.environ,
                "PCONV_MODEL_PATH": str(args.model.resolve()),
                "BIDDING_DB_PATH": str(Path(temporary) / "state.sqlite3"),
                "OPENBLAS_NUM_THREADS": "1",
            }
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "autobidding.api:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(args.port),
                    "--workers",
                    str(args.workers),
                    "--no-access-log",
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                asyncio.run(benchmark(args))
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


if __name__ == "__main__":
    main()
