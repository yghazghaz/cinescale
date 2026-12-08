"""Train Spark MLlib ALS on CineScale ratings in local or standalone cluster mode.

One entry point for both modes:

    # Spark on one machine (host or container), one core like the serial baseline
    python3 src/distributed/train_spark.py --mode local --local-cores 1

    # Standalone cluster, run from inside node0 where the driver can reach node0:7077
    docker compose exec -T node0 python3 src/distributed/train_spark.py --mode cluster

The held-out split, the model settings and the recommendation rule match
src/serial/train.py, so the two runs can be compared on the same held-out pairs.
The output is JSON with the same field names as the serial program, plus the
mode, the Spark master and the executors that did the work.

Host-only runs need PySpark 3.5.6 and a JVM (`python3 -m pip install pyspark==3.5.6`).
Inside the Compose cluster the image already provides both.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from pyspark import StorageLevel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


RATINGS_PATTERNS = {"sample": ",", "100k": "\\t", "1m": "::", "10m": "::", "25m": ","}
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample" / "ratings.csv"

# Same split as src/serial/train.py test_mask. Change both or neither.
SPLIT_MODULUS = 1_000_003
SPLIT_CUTOFF = 200_000
USER_MULTIPLIER = 73_856_093
MOVIE_MULTIPLIER = 19_349_663
SEED_MULTIPLIER = 83_492_791


def load_ratings(spark, path, dataset):
    """Read ratings with the same column order and delimiters as the serial loader."""
    parts = F.split(F.col("value"), RATINGS_PATTERNS[dataset])
    rows = spark.read.text(str(path)).select(
        parts.getItem(0).cast("long").alias("user"),
        parts.getItem(1).cast("long").alias("movie"),
        parts.getItem(2).cast("double").alias("rating"),
    )
    # A header row casts to null and is dropped here, the way the serial loader skips it.
    ratings = rows.filter(
        F.col("user").isNotNull() & F.col("movie").isNotNull() & F.col("rating").isNotNull()
    )
    if ratings.filter(F.isnan("rating")).limit(1).count():
        raise SystemExit("Found a non-finite rating")
    return ratings


def build_session(args):
    builder = SparkSession.builder.appName(f"CineScale ALS {args.dataset} {args.mode}")
    if args.mode == "local":
        builder = builder.master(args.master or f"local[{args.local_cores}]")
    else:
        builder = builder.master(args.master or args.cluster_master)
        builder = builder.config("spark.executor.cores", str(args.executor_cores))
        builder = builder.config("spark.executor.memory", args.executor_memory)
        if args.total_executor_cores:
            builder = builder.config("spark.cores.max", str(args.total_executor_cores))
    if args.driver_host:
        builder = builder.config("spark.driver.host", args.driver_host)
    return builder.getOrCreate()


def executors_seen(spark):
    """Report which executors the application actually used."""
    seen = []
    try:
        memory_status = spark.sparkContext._jsc.sc().getExecutorMemoryStatus()
        keys = memory_status.keySet().iterator()
        while keys.hasNext():
            seen.append(str(keys.next()))
    except Exception:
        return []
    return sorted(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("local", "cluster"), default="local")
    parser.add_argument("--master", help="Explicit Spark master URL; overrides --mode defaults")
    parser.add_argument("--cluster-master", default="spark://node0:7077")
    parser.add_argument("--local-cores", type=int, default=1, help="Cores for local mode (default 1, like the serial baseline)")
    parser.add_argument("--executor-cores", type=int, default=1, help="Cores per executor in cluster mode")
    parser.add_argument("--executor-memory", default="1g", help="Executor memory in cluster mode")
    parser.add_argument("--total-executor-cores", type=int, help="spark.cores.max in cluster mode")
    parser.add_argument("--driver-host", help="spark.driver.host, needed when the driver runs outside the cluster network")
    parser.add_argument("--dataset", choices=RATINGS_PATTERNS, default="sample")
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--rank", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--reg", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--user", type=int, help="User ID to recommend for (default: first training user)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--user-blocks", type=int, default=10, help="ALS numUserBlocks")
    parser.add_argument("--item-blocks", type=int, default=10, help="ALS numItemBlocks")
    parser.add_argument("--no-persist-input", dest="persist_input", action="store_false", help="Time als.fit including the read and parse of the training rows")
    parser.add_argument("--output", type=Path, help="Also write the JSON result to this path")
    args = parser.parse_args()

    if args.dataset != "sample" and args.ratings is None:
        parser.error("--ratings is required for a MovieLens dataset")
    if min(args.rank, args.iterations, args.top_k) < 1 or args.seed < 0 or args.reg <= 0:
        parser.error("rank, iterations, top-k and reg must be positive and seed must be nonnegative")

    path = args.ratings or SAMPLE
    spark = build_session(args)
    spark.sparkContext.setLogLevel("WARN")

    total_started = perf_counter()
    ratings = load_ratings(spark, path, args.dataset)
    bucket = (
        F.col("user") * USER_MULTIPLIER
        + F.col("movie") * MOVIE_MULTIPLIER
        + (args.seed % SPLIT_MODULUS) * SEED_MULTIPLIER
    ) % SPLIT_MODULUS
    ratings = ratings.withColumn("is_test", bucket < SPLIT_CUTOFF).persist(StorageLevel.MEMORY_AND_DISK)
    train = ratings.filter(~F.col("is_test")).drop("is_test")
    test = ratings.filter(F.col("is_test")).drop("is_test")

    prepare_started = perf_counter()
    total_ratings = ratings.count()
    train_frame = train.persist(StorageLevel.MEMORY_AND_DISK) if args.persist_input else train
    train_ratings = train_frame.count()
    test_ratings = test.count()
    prepare_seconds = perf_counter() - prepare_started
    if not train_ratings or not test_ratings:
        raise SystemExit("The split needs both training and test ratings")

    user = args.user
    if user is None:
        user = train_frame.agg(F.min("user")).first()[0]
    if not train_frame.filter(F.col("user") == user).limit(1).count():
        raise SystemExit(f"user {user} has no training ratings")

    als = ALS(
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

    fit_started = perf_counter()
    model = als.fit(train_frame)
    fit_seconds = perf_counter() - fit_started

    evaluate_started = perf_counter()
    predictions = model.transform(test)
    rmse = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction").evaluate(predictions)
    scored = predictions.count()
    seen = ratings.filter(F.col("user") == user).select("movie")
    candidates = (
        train_frame.select("movie").distinct().join(seen, "movie", "left_anti").withColumn("user", F.lit(user))
    )
    top = (
        model.transform(candidates)
        .orderBy(F.desc("prediction"), F.asc("movie"))
        .limit(args.top_k)
        .collect()
    )
    recommendations = [
        {"movie_id": int(row["movie"]), "predicted_rating": round(float(row["prediction"]), 4)} for row in top
    ]
    evaluate_seconds = perf_counter() - evaluate_started

    result = {
        "implementation": "spark_ml_als",
        "mode": args.mode,
        "master": spark.sparkContext.master,
        "executors": executors_seen(spark),
        "dataset": args.dataset,
        "ratings": total_ratings,
        "train_ratings": train_ratings,
        "test_ratings": test_ratings,
        "test_scored": scored,
        "test_rmse": rmse,
        "rank": args.rank,
        "iterations": args.iterations,
        "reg": args.reg,
        "seed": args.seed,
        "user_blocks": args.user_blocks,
        "item_blocks": args.item_blocks,
        "persist_input": args.persist_input,
        "fit_seconds": fit_seconds,
        "prepare_seconds": prepare_seconds,
        "evaluate_seconds": evaluate_seconds,
        "recommendations_for_user": user,
        "recommendations": recommendations,
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    spark.stop()


if __name__ == "__main__":
    main()
