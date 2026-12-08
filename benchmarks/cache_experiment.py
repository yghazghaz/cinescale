"""Cached versus uncached training input for repeated ALS fits.

The question: on one fixed Spark cluster, does persisting the prepared training
DataFrame repay its setup cost when ALS is fitted three times on the same input?

Both modes fit the same prepared DataFrame, with the same partitions and the same
ALS settings; the only difference is whether that DataFrame is persisted before
the fits. The cached mode pays a setup cost (persist plus materialize) that the
uncached mode does not, and every fit is timed on its own.

    # local mode, three fits per mode
    python3 benchmarks/cache_experiment.py --dataset 100k --ratings data/raw/100k/u.data --fits 3

    # on the cluster
    docker compose exec -T node0 python3 benchmarks/cache_experiment.py --dataset 1m \
        --ratings data/raw/1m/ratings.dat --mode cluster --fits 3

CSV schema, one row per phase (setup or fit):

  timestamp_utc, dataset, mode, cache_mode, phase, fit_index, seconds,
  partitions, rank, iterations, reg, seed, user_blocks, item_blocks,
  master, cores, ram_gb, host

`phase` is `setup` for the one-time cache materialization and `fit` for each ALS
fit. `fit_index` is empty on the setup row. Nothing here is pre-filled: the CSV
appears when someone runs it.
"""

import argparse
import csv
import json
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from pyspark import StorageLevel
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "distributed"))
import train_spark as spark_train  # noqa: E402  (path set above)

FIELDS = [
    "timestamp_utc", "dataset", "mode", "cache_mode", "phase", "fit_index", "seconds",
    "partitions", "rank", "iterations", "reg", "seed", "user_blocks", "item_blocks",
    "master", "cores", "ram_gb", "host",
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


def build_session(args):
    builder = SparkSession.builder.appName(f"CineScale cache {args.dataset} {args.mode}")
    if args.mode == "local":
        builder = builder.master(args.master or f"local[{args.local_cores}]")
    else:
        builder = builder.master(args.master or args.cluster_master)
        builder = builder.config("spark.executor.cores", str(args.executor_cores))
        builder = builder.config("spark.executor.memory", args.executor_memory)
    return builder.getOrCreate()


def make_als(args):
    """A fresh ALS with identical settings for every fit."""
    return ALS(
        rank=args.rank,
        maxIter=args.iterations,
        regParam=args.reg,
        seed=args.seed,
        userCol="user",
        itemCol="movie",
        ratingCol="rating",
        implicitPrefs=False,
        nonnegative=False,
        coldStartStrategy="drop",
        numUserBlocks=args.user_blocks,
        numItemBlocks=args.item_blocks,
    )


def fits(frame, args, cache_mode, rows):
    """Fit ALS `args.fits` times on `frame`, timing each fit."""
    times = []
    for index in range(1, args.fits + 1):
        started = perf_counter()
        make_als(args).fit(frame)
        seconds = perf_counter() - started
        times.append(seconds)
        print(f"{cache_mode} fit {index}: {seconds:.3f} s")
        rows.append(row(args, cache_mode, "fit", index, seconds, frame.rdd.getNumPartitions()))
    return times


def row(args, cache_mode, phase, index, seconds, partitions):
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": args.dataset,
        "mode": args.mode,
        "cache_mode": cache_mode,
        "phase": phase,
        "fit_index": "" if index is None else index,
        "seconds": round(seconds, 4),
        "partitions": partitions,
        "rank": args.rank,
        "iterations": args.iterations,
        "reg": args.reg,
        "seed": args.seed,
        "user_blocks": args.user_blocks,
        "item_blocks": args.item_blocks,
        "master": "",
        "cores": os.cpu_count(),
        "ram_gb": ram_gb(),
        "host": socket.gethostname(),
    }


def append(path, rows):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="1m", choices=("sample", "100k", "1m", "10m", "25m"))
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--mode", choices=("local", "cluster"), default="local")
    parser.add_argument("--master")
    parser.add_argument("--cluster-master", default="spark://node0:7077")
    parser.add_argument("--local-cores", type=int, default=1)
    parser.add_argument("--executor-cores", type=int, default=1)
    parser.add_argument("--executor-memory", default="1g")
    parser.add_argument("--fits", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1, help="Untimed fits before timing, so JIT warm-up is not credited to whichever mode runs first")
    parser.add_argument("--rank", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--reg", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--user-blocks", type=int, default=10)
    parser.add_argument("--item-blocks", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "cache_results.csv")
    args = parser.parse_args()

    if args.dataset != "sample" and args.ratings is None:
        parser.error("--ratings is required for a MovieLens dataset")
    if args.fits < 1:
        parser.error("--fits must be at least 1")

    path = args.ratings or spark_train.SAMPLE
    spark = build_session(args)
    spark.sparkContext.setLogLevel("WARN")
    master = spark.sparkContext.master

    ratings = spark_train.load_ratings(spark, path, args.dataset)
    bucket = (
        F.col("user") * spark_train.USER_MULTIPLIER
        + F.col("movie") * spark_train.MOVIE_MULTIPLIER
        + (args.seed % spark_train.SPLIT_MODULUS) * spark_train.SEED_MULTIPLIER
    ) % spark_train.SPLIT_MODULUS
    train = (
        ratings.withColumn("is_test", bucket < spark_train.SPLIT_CUTOFF)
        .filter(~F.col("is_test"))
        .select("user", "movie", "rating")
    )
    train_rows = train.count()
    partitions = train.rdd.getNumPartitions()
    print(f"{args.dataset}: {train_rows} training rows in {partitions} partitions on {master}")

    rows = []

    # The first fit in a JVM is slow because of class loading and JIT. Run it
    # before any timing, or the mode that happens to run second looks faster.
    warmup_seconds = []
    for _ in range(args.warmup):
        started = perf_counter()
        make_als(args).fit(train)
        warmup_seconds.append(perf_counter() - started)
    if warmup_seconds:
        print(f"warm-up fits (not timed): {', '.join(f'{value:.3f}' for value in warmup_seconds)} s")

    print("uncached")
    uncached_times = fits(train, args, "uncached", rows)

    print("cached")
    started = perf_counter()
    cached = train.persist(StorageLevel.MEMORY_AND_DISK)
    cached.count()
    setup_seconds = perf_counter() - started
    print(f"cache setup: {setup_seconds:.3f} s")
    rows.append(row(args, "cached", "setup", None, setup_seconds, cached.rdd.getNumPartitions()))
    cached_times = fits(cached, args, "cached", rows)

    for entry in rows:
        entry["master"] = master
    append(args.output, rows)

    uncached_total = sum(uncached_times)
    cached_total = setup_seconds + sum(cached_times)
    # Setup is repaid when the fit-time saving, not the net difference, covers it.
    fit_saving = uncached_total - sum(cached_times)
    cumulative = 0.0
    fits_to_recover = None
    for index, (before, after) in enumerate(zip(uncached_times, cached_times), start=1):
        cumulative += before - after
        if fits_to_recover is None and cumulative >= setup_seconds:
            fits_to_recover = index
    result = {
        "dataset": args.dataset,
        "mode": args.mode,
        "master": master,
        "fits": args.fits,
        "warmup_seconds": warmup_seconds,
        "train_ratings": train_rows,
        "partitions": {"uncached": partitions, "cached": cached.rdd.getNumPartitions()},
        "settings": {
            "rank": args.rank, "iterations": args.iterations, "reg": args.reg, "seed": args.seed,
            "user_blocks": args.user_blocks, "item_blocks": args.item_blocks,
        },
        "uncached": {"setup_seconds": 0.0, "per_fit_seconds": uncached_times, "total_seconds": uncached_total},
        "cached": {"setup_seconds": setup_seconds, "per_fit_seconds": cached_times, "total_seconds": cached_total},
        "comparison": {
            "faster": "cached" if cached_total < uncached_total else "uncached",
            "net_saving_seconds": round(uncached_total - cached_total, 4),
            "fit_saving_seconds": round(fit_saving, 4),
            "setup_recovered": bool(fit_saving >= setup_seconds),
            "fits_to_recover_setup": fits_to_recover,
        },
        "csv": str(args.output),
    }
    print(json.dumps(result, indent=2))
    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
