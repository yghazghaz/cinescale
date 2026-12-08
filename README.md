# CineScale

CineScale measures how MovieLens ALS training time changes with data size and asks when a Spark cluster first beats Spark on one machine.

## Team

SCx61 Distributed Computing, BFCAI Benha University, Fall 2026. [Team and contributions](CONTRIBUTIONS.md)

## The problem

A recommendation service learns user preferences from sparse ratings and uses them to rank unseen movies. As ratings grow, a training job may take too long for a single machine. We will time the same Spark MLlib ALS workload on MovieLens 100K, 1M, and 10M in local and cluster modes. MovieLens 25M is a stretch run if resources allow.

## Architecture

The [Week 1 network layout](docs/checkpoint.md) uses one Docker bridge and three nodes. `node0` hosts the Spark standalone master. `node1` and `node2` each register one worker. The checkpoint also includes a separate one-process NumPy baseline that runs on `node0` or directly on the host.

ALS holds the movie factors fixed while updating the user factors, then holds the user factors fixed while updating the movie factors. All user solves within the first half-step are independent. The same is true of the movie solves within the second half-step. Spark distributes these solves in blocks. The serial program performs the solves sequentially. [Spark MLlib ALS guide](https://spark.apache.org/docs/3.5.6/ml-collaborative-filtering.html)

## Quick start

Start Docker Desktop or Docker Engine, then run these commands from the repo root. The first build downloads the pinned Spark image and Python dependencies. Subsequent runs can use the bundled sample offline.

On Bash, `bash run.sh checkpoint` starts the cluster, confirms both worker registrations, and runs the serial baseline on the bundled sample.

```text
docker compose up -d --build --wait --wait-timeout 120
docker compose ps
docker compose exec -T node0 python3 src/distributed/cluster_status.py
docker compose exec -T node0 python3 src/serial/train.py
```

Open the [Spark master UI](http://localhost:18080) to see both workers. The serial command prints fit time, held-out RMSE, scored test count, and five recommended movie IDs. Bash users can run the same steps with `bash run.sh up`, `bash run.sh status`, and `bash run.sh`. To run on MovieLens 100K, use the commands below. On Bash, `bash data/download.sh 100k` also downloads the data.

```text
python data/download.py 100k
docker compose exec -T node0 python3 src/serial/train.py --dataset 100k --ratings data/raw/100k/u.data
docker compose down
```

To run only the serial demo on the host, use Python 3.10–3.13 with `python -m pip install -r requirements.txt` and `python src/serial/train.py`.

## Checkpoint results

The baseline scored 107 held-out synthetic ratings at **1.2169 RMSE** and 19,964 held-out MovieLens 100K ratings at **0.9202 RMSE**. Both runs returned five recommendations for user 1. See [checkpoint evidence](docs/checkpoint.md) for the timings and measurement scope.

## What broke and how we fixed it

The first Compose setup sent three builds to the same image tag at once. We moved the build to `node0` and reused its image for both workers. [Failure log](docs/FAILURE_LOG.md)

## Our extension

**Cached versus uncached training input for repeated fits.** On one fixed Spark cluster, run three ALS fits on the same prepared ratings DataFrame with identical partitions, seed, and model settings. Compare `MEMORY_AND_DISK` persistence of that input against an uncached input. Record cache materialization, per-fit time, and total batch time, including the cache setup cost. Keep MLlib's internal ALS storage settings fixed in both runs. Run this experiment first at 1M, then at 10M if resources allow.

## Spark ALS, correctness and benchmarks

`src/distributed/train_spark.py` is the Spark version of the same workload. One command runs it on one machine or on the Compose cluster, and it prints JSON with the same field names as the serial baseline, so the two can be compared directly.

```text
python3 src/distributed/train_spark.py --mode local --dataset 100k --ratings data/raw/100k/u.data
docker compose exec -T node0 python3 src/distributed/train_spark.py --mode cluster --dataset 100k --ratings data/raw/100k/u.data
```

Correctness runs both programs on the same held-out pairs and prints PASS when the scored-row counts are equal and the two RMSEs are within 0.02 absolute at the same seed:

```text
python3 tests/test_correctness.py --dataset 100k --ratings data/raw/100k/u.data
```

Equal scored counts is the real split check, because both programs drop the pairs whose user or movie never appears in training. The RMSE tolerance is set from measured behaviour: at a fixed seed the two implementations differ by at most 0.0064 on 100K and 0.0013 on 1M, while Spark's own RMSE moves by 0.0119 across seeds alone. Recommendation lists are not compared: the two implementations share the same error but not the same factor coordinates.

Benchmarks record one CSV row per timed run, then summarise medians and the speedup against the one-worker median:

```text
python3 benchmarks/run_benchmarks.py --dataset 100k --ratings data/raw/100k/u.data --mode local --workers 1 --repeats 3
python3 benchmarks/run_benchmarks.py --summarize
python3 benchmarks/plot_results.py
```

The cache experiment keeps the setup cost separate from each fit and runs one untimed warm-up first:

```text
python3 benchmarks/cache_experiment.py --dataset 1m --ratings data/raw/1m/ratings.dat --fits 3
```

`benchmarks/README.md` has both CSV schemas. `python3 docs/make_architecture.py` redraws `docs/architecture.png`.

Both programs hold out the same pairs, using the same formula, `(user * 73856093 + movie * 19349663 + seed * 83492791) % 1000003 < 200000`. Pairs whose user or movie never appears in training cannot be scored, which is why the scored count (19,964 of 19,994 on MovieLens 100K) is reported next to RMSE.

## Limitations and next steps

This Compose cluster runs on one physical host and shares its CPU, RAM, and storage. The final crossover applies to the tested setup. For the main comparison, use the same Spark MLlib ALS job in local and cluster modes. Use the NumPy run as the course baseline and correctness reference. The distributed ALS job, correctness check, and scaling benchmarks belong to the next milestones.

## Tech stack

Apache Spark and PySpark 3.5.6, Java 17, Docker Compose v2, NumPy 2.2.6, and threadpoolctl 3.6.0. See [dataset details](data/README.md) for formats and licenses.

## Acknowledgements

SCx61 course staff and the Week 1 cluster lab, BFCAI Benha University. MovieLens ratings are provided by [GroupLens Research](https://grouplens.org/datasets/movielens/).

- Zhou et al. (2008), [Large-Scale Parallel Collaborative Filtering for the Netflix Prize](https://doi.org/10.1007/978-3-540-68880-8_32).
- Harper and Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).
## Results

Every timing below was produced on the team's machine, inside the Compose cluster
from this repository, with rank 10, 10 iterations, regularization 0.1, seed 42,
10 user blocks and 10 item blocks held fixed. Each figure is the median of three
runs. The raw rows are in `benchmarks/results.csv` and `benchmarks/cache_results.csv`.

### MovieLens 100K in three modes

| Mode | Registered workers | Median fit (s) | Min (s) | Max (s) | Test RMSE | Scored rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Spark local mode, one core | none | 11.4640 | 10.7383 | 12.1326 | 0.9138 | 19,964 |
| Cluster | 1 (node1) | 14.6504 | 14.0688 | 18.5340 | 0.9138 | 19,964 |
| Cluster | 2 (node1 and node2) | 9.3586 | 9.3326 | 9.4868 | 0.9138 | 19,964 |

Worker scaling against the one-worker Spark median is 1.00x at one worker and
1.57x at two, against an ideal 2.00x, so the second worker delivers 78% of the
speedup it could. Local against cluster: one worker is 1.28x slower than local
mode, and two workers are 1.22x faster, 18% less wall time. See
[docs/speedup.png](speedup.png) for the worker scaling against the ideal line and
[docs/scaling.png](scaling.png) for median fit time by dataset size, where only
100K has cluster rows so far.

The three modes return identical quality, as they must: the same split, the same
settings, and RMSE 0.9138 with 19,964 scored rows in every case.

### Correctness

`tests/test_correctness.py` on 100K prints PASS on all eight checks. Spark and the
NumPy baseline hold out the same 19,994 pairs from the same 80,006 training rows,
score the same 19,964 of them, and land at RMSE 0.913757 against 0.920158, a
difference of 0.0064 inside the 0.02 tolerance.

### Cached against uncached input at 1M

Cluster, two workers, 800,505 training rows in 2 partitions, three fits per mode,
one untimed warm-up fit before each batch so that class loading and JIT are not
credited to whichever mode happens to run second. The same command ran twice in a
row. Both batches are in `benchmarks/cache_results.csv`, and they are reported
separately rather than averaged, because two consecutive batches on one machine
cannot be separated from the machine's own drift.

**Batch 1, immediately after an image rebuild, cold page cache.** Untimed warm-up
21.113 s.

| Phase | Uncached (s) | Cached (s) |
| --- | ---: | ---: |
| Cache setup | 0 | 4.9738 |
| Fit 1 | 14.1628 | 8.6645 |
| Fit 2 | 12.1364 | 9.6537 |
| Fit 3 | 11.7712 | 10.2441 |
| Batch total | 38.0704 | 33.5361 |

**Batch 2, same command, warm machine.** Untimed warm-up 16.774 s.

| Phase | Uncached (s) | Cached (s) |
| --- | ---: | ---: |
| Cache setup | 0 | 3.8124 |
| Fit 1 | 11.2766 | 5.8167 |
| Fit 2 | 9.1705 | 5.5729 |
| Fit 3 | 8.2816 | 5.3918 |
| Batch total | 28.7288 | 20.5938 |

Both batches repay the setup cost inside the first fit. In batch 1 the fits save
9.5081 s between them against a 4.9738 s setup, and the cached batch finishes
4.5343 s ahead, 11.9% of the uncached batch. In batch 2 the fits save 11.9474 s
against a 3.8124 s setup, and the cached batch finishes 8.1349 s ahead, 28.3% of
the uncached batch.

The per-fit saving decays in both batches. Batch 1: 5.4983 s, 2.4827 s, 1.5271 s.
Batch 2: 5.4599 s, 3.5976 s, 2.8898 s. Whatever caching buys, it buys most of it on
the first fit.

Batch 2 is the cleaner measurement. The machine had already run the whole batch
once, so both modes met the same warm I/O conditions instead of the cold page cache
that batch 1 hit right after a rebuild, and batch 1's first uncached fit of 14.1628 s
carries first-touch reads that its own later fits do not. A warm page cache helps the
uncached mode most, because it re-reads the ratings on every fit, so batch 2 is the
harder test for caching, and caching still won by the larger margin.

### What the numbers say

A single remote worker is slower than local mode, 14.6504 s against 11.4640 s. In
local mode the driver and the only executor share one JVM and one filesystem, so
factor blocks never leave memory. On the cluster the driver in node0 ships tasks
to node1 and exchanges factor blocks with it over the Docker bridge, so every
iteration pays serialization and network on top of the solve. At 100K the work per
iteration is small enough that this overhead outweighs the parallelism it buys.

Two workers only just win, 9.3586 s against 11.4640 s. The 1.57x against an ideal
2.00x is what a shared host predicts: both workers, the master and the driver run
on the same physical machine and compete for the same cores. Local mode also ran
on one core while the two-worker cluster has two cores on that same host, so part
of the 1.22x is core count rather than distribution.

Caching is a clear win at 1M on this cluster, and a front-loaded one. It repays its
setup inside the first fit in both batches, and the warm batch, which is the more
conservative test, shows the larger net saving of 8.1349 s. What limits it is the
decay: the first fit gains about 5.5 s in both batches, the third only 1.53 s and
2.89 s. That pattern fits the cached table competing for executor memory at 1g per
worker while the uncached runs increasingly read from the operating system's page
cache, but three fits do not prove it, and the two batches differ in absolute times
because the machine itself was in a different state.

### Limits of these results

- Everything ran on one physical host in Docker, so the cluster shares CPU, RAM
  and disk with the local run it is compared against. The comparison holds for this
  setup only.
- Only 100K has local and cluster rows. The smallest tested dataset where the
  cluster wins is therefore 100K on this machine, and nothing is claimed for 1M or
  10M until those rows exist.
- The one-worker cluster run has the widest spread of the three, 14.0688 to
  18.5340 s, so its median is the least stable number in the first table.
- The cache experiment covers 1M with three fits, run twice. It does not show what
  happens over ten fits, at 10M, or with more executor memory, and the two batches
  are not averaged because they cannot be separated from machine drift.
- A faster cluster run is a timing crossover. No capacity limit or hardware claim
  follows from it.
