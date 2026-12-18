"""Concurrent stress test of the API (Part D) with asyncio + httpx.

N concurrent clients each send R requests (POST /predict with real test images). Every request is logged
(client, start time, latency, status) to a CSV file and a summary JSON is written.

Usage:  python service/stress_test.py --url http://127.0.0.1:8000 --images <folder> --clients 20 --requests 10
"""
import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd


async def health_probe(url, log, t_start, stop, every=0.1):
    """Pings /health every 0.1 s while the load test runs: shows whether the event loop stays responsive."""
    async with httpx.AsyncClient(timeout=120) as http:
        while not stop.is_set():
            t0 = time.perf_counter()
            try:
                status = (await http.get(f"{url}/health")).status_code
            except Exception:
                status = 0
            log.append({"start_s": round(t0 - t_start, 4), "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "status": status})
            await asyncio.sleep(every)


async def client(cid, url, files, n, log, t_start, endpoint="/predict"):
    async with httpx.AsyncClient(timeout=120) as http:
        for r in range(n):
            path = files[(cid * n + r) % len(files)]
            t0 = time.perf_counter()
            try:
                resp = await http.post(f"{url}{endpoint}", files={"file": (path.name, path.read_bytes(), "image/jpeg")})
                status = resp.status_code
                pred = resp.json().get("predicted_class") if status == 200 else None
            except Exception as e:                                   # network error / timeout
                status, pred = 0, type(e).__name__
            t1 = time.perf_counter()
            log.append({"client": cid, "request": r, "image": path.name, "start_s": round(t0 - t_start, 4),
                        "latency_ms": round((t1 - t0) * 1000, 2), "status": status, "predicted_class": pred})


async def run(url, files, clients, requests, endpoint="/predict"):
    log, probe, stop = [], [], asyncio.Event()
    t_start = time.perf_counter()
    prober = asyncio.create_task(health_probe(url, probe, t_start, stop))
    await asyncio.gather(*[client(c, url, files, requests, log, t_start, endpoint) for c in range(clients)])
    wall = time.perf_counter() - t_start
    stop.set(); await prober
    hp = pd.DataFrame(probe)
    df = pd.DataFrame(log).sort_values("start_s")
    ok = df[df.status == 200]
    summary = {"Concurrent Clients Tested": clients, "Total Requests": len(df),
               "Successful Requests": int(len(ok)), "Error Rate (%)": round(100 * (1 - len(ok) / len(df)), 2),
               "Mean End-to-End API Response Time (ms)": round(float(ok.latency_ms.mean()), 1),
               "P50 API Response Time (ms)": round(float(np.percentile(ok.latency_ms, 50)), 1),
               "P95 API Response Time (ms)": round(float(np.percentile(ok.latency_ms, 95)), 1),
               "P99 API Response Time (ms)": round(float(np.percentile(ok.latency_ms, 99)), 1),
               "Requests Per Second (RPS)": round(len(ok) / wall, 2), "Wall time (s)": round(wall, 2),
               "Endpoint": endpoint,
               "/health latency during load: mean (ms)": round(float(hp.latency_ms.mean()), 1) if len(hp) else None,
               "/health latency during load: max (ms)": round(float(hp.latency_ms.max()), 1) if len(hp) else None}
    return df, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--images", required=True)
    ap.add_argument("--clients", type=int, default=20)
    ap.add_argument("--requests", type=int, default=10)
    ap.add_argument("--out", default="logs")
    ap.add_argument("--endpoint", default="/predict")
    a = ap.parse_args()
    files = sorted(p for p in Path(a.images).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.Random(0).shuffle(files)
    df, summary = asyncio.run(run(a.url, files, a.clients, a.requests, a.endpoint))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.clients}clients" + ("" if a.endpoint == "/predict" else "_" + a.endpoint.strip("/"))
    df.to_csv(out / f"stress_test_log_{tag}.csv", index=False)
    (out / f"stress_test_summary_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
