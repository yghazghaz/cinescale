# CineScale: Spark ALS entry point

`src/distributed/train_spark.py` is one program for both Spark modes. It uses the
same held-out split, the same model settings and the same recommendation rule as
`src/serial/train.py`, and prints JSON with the same field names, so the two runs
can be compared line by line.

## What the numbers in the output mean

- `fit_seconds` times `als.fit(...)` only. Reading, parsing and materializing the
  training rows are reported separately in `prepare_seconds`, the way the serial
  timer excludes loading and the split.
- `test_scored` is the number of held-out pairs the model could score. It must
  equal the serial program's `test_scored` for the same seed, because both drop
  pairs whose user or movie never appears in training.
- `executors` lists the executor addresses Spark actually used. In cluster mode
  this is the evidence that work reached both workers.

## Commands

Spark on one machine, from the repository root (needs PySpark 3.5.6 and a JVM):

```text
python3 -m pip install pyspark==3.5.6
python3 src/distributed/train_spark.py --mode local
python3 src/distributed/train_spark.py --mode local --dataset 100k --ratings data/raw/100k/u.data
```

Standalone cluster, from the repository root with the Compose cluster already up:

```text
docker compose up -d --build --wait --wait-timeout 120
docker compose exec -T node0 python3 src/distributed/train_spark.py --mode cluster
docker compose exec -T node0 python3 src/distributed/train_spark.py --mode cluster --dataset 100k --ratings data/raw/100k/u.data
docker compose exec -T node0 python3 src/distributed/train_spark.py --mode cluster --dataset 1m --ratings data/raw/1m/ratings.dat
```

Keep every run in a file so the benchmark can read it later:

```text
docker compose exec -T node0 python3 src/distributed/train_spark.py --mode cluster --dataset 100k --ratings data/raw/100k/u.data --output benchmarks/raw/spark_cluster_100k_s42.json
```

The output directory is created when missing. `--output` writes the same JSON that
the program prints.

## Settings that must stay fixed between modes

`--rank 10 --iterations 10 --reg 0.1 --seed 42 --user-blocks 10 --item-blocks 10`
are the defaults and match `src/serial/train.py`. Local mode defaults to
`--local-cores 1`, one core, like the serial baseline's single BLAS thread; raise
it only if the comparison is recorded with the core count.

`--mode cluster` submits to `spark://node0:7077` with `--executor-cores 1` and
`--executor-memory 1g`, matching the two workers defined in `docker-compose.yml`.
Override with `--master`, `--executor-cores`, `--executor-memory`,
`--total-executor-cores`, or `--driver-host` when the driver runs outside the
cluster network.
