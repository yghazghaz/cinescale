# Benchmarks

Two result files, both written by scripts here, both empty until someone runs
them on a real machine. No row in either file is a placeholder or an estimate.

## results.csv, from run_benchmarks.py

One row per timed run.

| column | meaning |
| --- | --- |
| timestamp_utc | when the run started |
| dataset | sample, 100k, 1m, 10m, 25m |
| mode | local or cluster |
| workers | registered Spark workers when the run happened, a label you must make true |
| repeat | 1-based repetition inside the batch |
| fit_seconds | als.fit only |
| prepare_seconds | read, parse and materialize of the training rows |
| evaluate_seconds | prediction and RMSE |
| test_rmse, test_scored, train_ratings | quality and split facts |
| rank, iterations, reg, seed, user_blocks, item_blocks | model settings, identical across modes |
| master, executors | which cluster and which executors did the work |
| cores, ram_gb, host | the machine that produced the row |
| note | how the cluster was brought up, anything that explains the row |

Commands:

```text
python3 benchmarks/run_benchmarks.py --dataset 100k --ratings data/raw/100k/u.data --mode local --workers 1 --repeats 3
docker compose exec -T node0 python3 benchmarks/run_benchmarks.py --dataset 100k --ratings data/raw/100k/u.data --mode cluster --workers 2 --repeats 3 --note "node0 master, node1+node2 workers"
python3 benchmarks/run_benchmarks.py --summarize
python3 benchmarks/plot_results.py
```

`--summarize` prints the median per dataset, mode and worker count, the worker
speedup against the one-worker median for the same dataset, the local against
cluster comparison, and the smallest tested dataset where the cluster wins.

`--workers` is not enforced by the script. Bring up the matching cluster first and
say in `--note` how, so the row can be audited later.

## cache_results.csv, from cache_experiment.py

One row per phase, so the setup cost stays separate from the fits.

| column | meaning |
| --- | --- |
| cache_mode | cached or uncached |
| phase | setup (the persist and materialize) or fit |
| fit_index | 1..n on fit rows, empty on the setup row |
| seconds | wall time of that phase |
| partitions | partitions in the training DataFrame, must match between modes |
| the rest | dataset, mode, settings, master, machine |

```text
python3 benchmarks/cache_experiment.py --dataset 1m --ratings data/raw/1m/ratings.dat --fits 3
docker compose exec -T node0 python3 benchmarks/cache_experiment.py --dataset 1m --ratings data/raw/1m/ratings.dat --mode cluster --fits 3
```

The script runs one untimed warm-up fit first. Without it the first timed fit
carries class loading and JIT and the mode that runs second looks faster than it
is. `warmup_seconds` in the JSON shows what the warm-up cost.
