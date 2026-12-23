"""Latency p50/p95 and throughput of /predict under light load, with CVs of the test split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import requests


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--output", default="reports/task6/load_test.json")
    args = parser.parse_args(argv)
    frame = pd.read_csv(ROOT / "data/processed/splits/test.csv", encoding="utf-8-sig")
    shuffled = frame["Resume_str"].fillna("").sample(frac=1, random_state=0)  # the file is grouped by class
    texts = [t for t in shuffled if t.strip()]

    def one(index: int) -> tuple[float, int]:
        start = time.perf_counter()
        response = requests.post(f"{args.url}/predict", json={"resume_text": texts[index % len(texts)]},
                                 timeout=300)
        return 1000 * (time.perf_counter() - start), response.status_code

    results = []
    for workers in args.concurrency:
        start = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            answers = list(pool.map(one, range(args.requests)))
        elapsed = time.perf_counter() - start
        latencies = [ms for ms, _ in answers]
        results.append({"concurrency": workers, "requests": args.requests,
                        "errors": sum(code != 200 for _, code in answers),
                        "p50_ms": round(float(np.percentile(latencies, 50)), 1),
                        "p95_ms": round(float(np.percentile(latencies, 95)), 1),
                        "throughput_rps": round(args.requests / elapsed, 2)})
        print(results[-1], flush=True)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"url": args.url, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
