"""Time Spark ALS runs and record one row per run in benchmarks/results.csv.

Nothing in this file invents a number. Every row comes from a run of
src/distributed/train_spark.py on the machine that produced it, and the CSV ships
with a header and no rows until someone runs it.

    # three repetitions of the 100K run in local mode
    python3 benchmarks/run_benchmarks.py --dataset 100k --ratings data/raw/100k/u.data \
        --mode local --workers 1 --repeats 3

    # three repetitions against the two-worker cluster
    docker compose exec -T node0 python3 benchmarks/run_benchmarks.py --dataset 100k \
        --ratings data/raw/100k/u.data --mode cluster --workers 2 --repeats 3

    # medians and speedup from whatever rows exist
    python3 benchmarks/run_benchmarks.py --summarize

`--workers` is a label for the cluster that was up when the run happened. It is
not enforced by this script: bring up the matching cluster first, and note how in
`--note` so the row can be audited later.

CSV schema, one row per run:

  timestamp_utc      when the run started
  dataset            sample, 100k, 1m, 10m, 25m
  mode               local or cluster
  workers            registered Spark workers for this run
  repeat             1-based repetition number inside the batch
  fit_seconds        als.fit only, from the training program
  prepare_seconds    read, parse and materialize of the training rows
  evaluate_seconds   prediction and RMSE
  test_rmse          held-out RMSE
  test_scored        held-out rows the model could score
  train_ratings      training rows
  rank, iterations, reg, seed, user_blocks, item_blocks   model settings
  master             Spark master URL the run used
  executors          executor addresses the run used, joined by spaces
  cores              logical cores on the machine that ran it
  ram_gb             total RAM on that machine, rounded
  host               hostname
  note               free text from --note
"""

import argparse
import csv
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPARK = ROOT / "src" / "distributed" / "train_spark.py"
RESULTS = ROOT / "benchmarks" / "results.csv"

FIELDS = [
    "timestamp_utc", "dataset", "mode", "workers", "repeat",
    "fit_seconds", "prepare_seconds", "evaluate_seconds",
    "test_rmse", "test_scored", "train_ratings",
    "rank", "iterations", "reg", "seed", "user_blocks", "item_blocks",
    "master", "executors", "cores", "ram_gb", "host", "note",
]


def ram_gb():
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    return ""


def one_run(args, repeat):
    """Run the training program once and return the row to record."""
    command = [
        sys.executable, str(SPARK),
        "--mode", args.mode,
        "--dataset", args.dataset,
        "--seed", str(args.seed),
        "--rank", str(args.rank),
        "--iterations", str(args.iterations),
        "--reg", str(args.reg),
        "--user-blocks", str(args.user_blocks),
        "--item-blocks", str(args.item_blocks),
    ]
    if args.ratings:
        command += ["--ratings", str(args.ratings)]
    if args.mode == "local":
        command += ["--local-cores", str(args.local_cores)]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        print(f"run {repeat} failed with {completed.returncode}")
        print(completed.stderr.strip()[-2000:])
        raise SystemExit(1)
    start = completed.stdout.find("{")
    result = json.loads(completed.stdout[start:])
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": result["dataset"],
        "mode": result["mode"],
        "workers": args.workers,
        "repeat": repeat,
        "fit_seconds": round(result["fit_seconds"], 4),
        "prepare_seconds": round(result["prepare_seconds"], 4),
        "evaluate_seconds": round(result["evaluate_seconds"], 4),
        "test_rmse": round(result["test_rmse"], 6),
        "test_scored": result["test_scored"],
        "train_ratings": result["train_ratings"],
        "rank": result["rank"],
        "iterations": result["iterations"],
        "reg": result["reg"],
        "seed": result["seed"],
        "user_blocks": result["user_blocks"],
        "item_blocks": result["item_blocks"],
        "master": result["master"],
        "executors": " ".join(result.get("executors") or []),
        "cores": os.cpu_count(),
        "ram_gb": ram_gb(),
        "host": socket.gethostname(),
        "note": args.note or "",
    }


def append(path, rows):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def summarize(path):
    if not path.exists():
        print(f"{path} does not exist yet. Run a batch first.")
        return 1
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print(f"{path} has no rows yet. Run a batch first.")
        return 1
    groups = {}
    for row in rows:
        key = (row["dataset"], row["mode"], int(row["workers"]))
        groups.setdefault(key, []).append(float(row["fit_seconds"]))

    print(f"{'dataset':8} {'mode':8} {'workers':>7} {'runs':>5} {'median fit s':>13} {'min':>9} {'max':>9}")
    for key in sorted(groups):
        times = groups[key]
        print(f"{key[0]:8} {key[1]:8} {key[2]:>7} {len(times):>5} {median(times):>13.4f} {min(times):>9.4f} {max(times):>9.4f}")

    print()
    print("Worker scaling against the one-worker Spark median, per dataset:")
    for dataset in sorted({key[0] for key in groups}):
        base = groups.get((dataset, "cluster", 1))
        if not base:
            print(f"  {dataset}: no one-worker cluster row yet")
            continue
        denominator = median(base)
        for key in sorted(k for k in groups if k[0] == dataset and k[1] == "cluster"):
            print(f"  {dataset} workers={key[2]}: {denominator / median(groups[key]):.2f}x")

    def local_times(dataset):
        return [value for key, values in groups.items() if key[0] == dataset and key[1] == "local" for value in values]

    print()
    print("Local against cluster, per dataset:")
    for dataset in sorted({key[0] for key in groups}):
        local = local_times(dataset)
        cluster_keys = [k for k in groups if k[0] == dataset and k[1] == "cluster"]
        if not local or not cluster_keys:
            print(f"  {dataset}: needs both a local row and a cluster row")
            continue
        best = min(cluster_keys, key=lambda k: median(groups[k]))
        local_median = median(local)
        cluster_median = median(groups[best])
        verdict = "cluster faster" if cluster_median < local_median else "local faster"
        print(f"  {dataset}: local {local_median:.4f} s, cluster({best[2]}) {cluster_median:.4f} s, {verdict}")

    print()
    winning = []
    for dataset in sorted({key[0] for key in groups}):
        local = local_times(dataset)
        cluster_keys = [k for k in groups if k[0] == dataset and k[1] == "cluster"]
        if local and cluster_keys:
            if median(groups[min(cluster_keys, key=lambda k: median(groups[k]))]) < median(local):
                winning.append(dataset)
    if winning:
        print(f"Smallest tested dataset where the cluster median beats the local median: {winning[0]}")
    else:
        print("No tested dataset has a cluster median below the local median, or the rows are not complete yet.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summarize", action="store_true", help="Print medians and speedups from the CSV")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--dataset", default="100k", choices=("sample", "100k", "1m", "10m", "25m"))
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--mode", choices=("local", "cluster"), default="local")
    parser.add_argument("--workers", type=int, default=1, help="Registered workers for this run, as a label")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--local-cores", type=int, default=1)
    parser.add_argument("--rank", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--reg", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--user-blocks", type=int, default=10)
    parser.add_argument("--item-blocks", type=int, default=10)
    parser.add_argument("--note", help="How the cluster was brought up, machine name, anything that explains the row")
    args = parser.parse_args()

    if args.summarize:
        return summarize(args.results)
    if args.dataset != "sample" and args.ratings is None:
        parser.error("--ratings is required for a MovieLens dataset")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    rows = []
    for repeat in range(1, args.repeats + 1):
        row = one_run(args, repeat)
        print(f"run {repeat}/{args.repeats}: fit {row['fit_seconds']} s, rmse {row['test_rmse']}, scored {row['test_scored']}")
        rows.append(row)
    append(args.results, rows)
    print(f"appended {len(rows)} rows to {args.results}")
    print(f"median fit for this batch: {median([r['fit_seconds'] for r in rows]):.4f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
