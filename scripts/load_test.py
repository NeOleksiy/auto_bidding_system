"""Open-loop HTTP load test, including dispatch lag and failed/dropped requests."""

import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np

from autobidding.predictor import CATEGORIES, Predictor

ROOT = Path(__file__).resolve().parents[1]


def payloads(path):
    with np.load(path, allow_pickle=False) as artifact:
        requests = []
        for i in range(256):
            context = {"timestamp": 2136960 + i * 613}
            for k, name in enumerate(CATEGORIES):
                values = artifact[f"category_{k}"]
                context[name] = int(values[(i * (k + 1)) % len(values)])
            if i % 7 == 0:
                context["cat7"] = 2**31 - 1
            requests.append(context)
    return requests


async def run_stage(client, contexts, expected, version, rate, duration, max_inflight):
    records, pending = [], set()
    start = time.perf_counter()

    async def send(index, due):
        sent = time.perf_counter()
        status, correct = 0, False
        try:
            response = await client.post("/v1/predict", json=contexts[index % len(contexts)])
            status = response.status_code
            if status == 200:
                body = response.json()
                correct = (
                    body.get("model_version") == version
                    and body.get("horizon_days") == 30
                    and abs(body.get("pconv", -1) - expected[index % len(contexts)]) < 1e-8
                )
        except (httpx.HTTPError, ValueError, TypeError):
            pass
        finished = time.perf_counter()
        records.append(
            (
                due - start,
                (finished - due) * 1000,
                (finished - sent) * 1000,
                (sent - due) * 1000,
                status,
                correct,
            )
        )

    dropped = 0
    count = int(rate * duration)
    for i in range(count):
        due = start + i / rate
        delay = due - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        if len(pending) >= max_inflight:
            dropped += 1
            continue
        task = asyncio.create_task(send(i, due))
        pending.add(task)
        task.add_done_callback(pending.discard)
    if pending:
        await asyncio.gather(*pending)
    elapsed = time.perf_counter() - start
    latencies = np.array([row[1] for row in records])
    rtt = np.array([row[2] for row in records])
    lag = np.array([row[3] for row in records])
    errors = dropped + sum(not row[5] for row in records)
    statuses = Counter(str(row[4]) for row in records)
    summary = {
        "target_rps": rate,
        "duration_s": duration,
        "scheduled": count,
        "completed": len(records),
        "dropped": dropped,
        "errors": errors,
        "error_rate": errors / count,
        "elapsed_s": elapsed,
        "actual_rps": sum(row[5] for row in records) / elapsed,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "rtt_p95_ms": float(np.percentile(rtt, 95)),
        "dispatch_lag_p95_ms": float(np.percentile(lag, 95)),
        "statuses": dict(statuses),
    }
    seconds = []
    for second in range(int(duration)):
        group = [r for r in records if int(r[0]) == second]
        seconds.append(
            {
                "second": second,
                "completed": len(group),
                "p95_ms": float(np.percentile([r[1] for r in group], 95)) if group else None,
                "errors": sum(not r[5] for r in group),
            }
        )
    return summary, seconds


async def benchmark(args):
    predictor = Predictor(args.model)
    contexts = payloads(args.model)
    expected = [predictor.predict(c) for c in contexts]
    limits = httpx.Limits(
        max_connections=args.max_inflight, max_keepalive_connections=args.max_inflight
    )
    async with httpx.AsyncClient(
        base_url=args.url, timeout=1.0, limits=limits, trust_env=False
    ) as client:
        for _ in range(100):
            try:
                ready = await client.get("/ready")
                if ready.status_code == 200 and ready.json()["model_version"] == predictor.version:
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.1)
        else:
            raise RuntimeError("Matching logistic model did not become ready")
        # Unrecorded warmup uses the same endpoint and payload mix.
        await run_stage(client, contexts, expected, predictor.version, 100, 2.0, args.max_inflight)
        summaries, timeline = [], []
        for rate in args.rates:
            for repeat in range(1, args.repeats + 1):
                summary, seconds = await run_stage(
                    client,
                    contexts,
                    expected,
                    predictor.version,
                    rate,
                    args.duration,
                    args.max_inflight,
                )
                summary["repeat"] = repeat
                summaries.append(summary)
                timeline.extend({"rate": rate, "repeat": repeat, **row} for row in seconds)
                print(json.dumps(summary), flush=True)
                await asyncio.sleep(0.5)
        server_metrics = (await client.get("/metrics")).text
    args.output.mkdir(parents=True, exist_ok=True)
    import csv

    for name, rows in [("summary.csv", summaries), ("timeline.csv", timeline)]:
        with (args.output / name).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "server_metrics.txt").write_text(server_metrics)
    metadata = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "httpx": httpx.__version__,
        "server_workers": 1 if args.start_server else "external",
        "rates": args.rates,
        "duration_s": args.duration,
        "repeats": args.repeats,
        "max_inflight": args.max_inflight,
        "timeout_s": 1.0,
        "warmup_s": 2.0,
        "model_version": predictor.version,
        "artifact_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "contexts": 256,
        "unknown_category_every": 7,
        "latency": "from scheduled arrival to complete response, including client dispatch lag",
        "rtt": "from actual dispatch to complete response",
        "host_note": "client and server share this host; no CPU/memory container limits",
        "uvicorn_command": [
            "python",
            "-m",
            "uvicorn",
            "autobidding.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--workers",
            "1",
            "--no-access-log",
        ],
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Plot each repetition rather than hiding unstable runs behind a mean.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for repeat in range(1, args.repeats + 1):
        rows = [r for r in summaries if r["repeat"] == repeat]
        axes[0].plot(
            [r["target_rps"] for r in rows],
            [r["p95_ms"] for r in rows],
            "o-",
            label=f"Прогон {repeat}",
        )
        axes[1].plot([r["target_rps"] for r in rows], [r["actual_rps"] for r in rows], "o-")
    axes[0].set_yscale("log")
    axes[0].axhline(50, color="grey", linestyle="--", label="Цель: 50 мс")
    axes[0].set(xlabel="Задано, запросов/с", ylabel="p95, мс", title="Полная задержка")
    axes[0].legend()
    axes[1].set(
        xlabel="Задано, запросов/с", ylabel="Успешных ответов/с", title="Пропускная способность"
    )
    fig.tight_layout()
    fig.savefig(args.output / "load.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-server", action="store_true")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--model", type=Path, default=ROOT / "models/serving/logistic.npz")
    parser.add_argument("--rates", type=int, nargs="+", default=[100, 500, 1000, 2000])
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-inflight", type=int, default=200)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/serving/load")
    args = parser.parse_args()
    if min(args.rates) < 1 or args.duration < 1 or args.repeats < 1 or args.max_inflight < 1:
        parser.error("rates, duration, repeats and concurrency must be positive")
    process = None
    logfile = None
    try:
        if args.start_server:
            args.url = f"http://127.0.0.1:{args.port}"
            logpath = ROOT / "data/load_service.log"
            logpath.parent.mkdir(exist_ok=True)
            logfile = logpath.open("w")
            env = {**os.environ, "PCONV_MODEL_PATH": str(args.model.resolve())}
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
                    "1",
                    "--no-access-log",
                ],
                cwd=ROOT,
                env=env,
                stdout=logfile,
                stderr=subprocess.STDOUT,
            )
            time.sleep(0.8)
            if process.poll() is not None:
                raise RuntimeError(f"Server failed to start, see {logpath}")
        asyncio.run(benchmark(args))
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if logfile:
            logfile.close()


if __name__ == "__main__":
    main()
