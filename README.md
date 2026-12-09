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

This Compose cluster runs on one physical host and shares its CPU, RAM, and storage. The final crossover applies to the tested setup. For the main comparison, use the same Spark MLlib ALS job in local and cluster modes. Use the NumPy run as the course baseline and correctness reference. The distributed ALS job, the correctness check and the scaling benchmarks are complete and reported under Results.

## Tech stack

Apache Spark and PySpark 3.5.6, Java 17, Docker Compose v2, NumPy 2.2.6, and threadpoolctl 3.6.0. See [dataset details](data/README.md) for formats and licenses.

## Acknowledgements

SCx61 course staff and the Week 1 cluster lab, BFCAI Benha University. MovieLens ratings are provided by [GroupLens Research](https://grouplens.org/datasets/movielens/).

- Zhou et al. (2008), [Large-Scale Parallel Collaborative Filtering for the Netflix Prize](https://doi.org/10.1007/978-3-540-68880-8_32).
- Harper and Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).
## Results

Every timing below was produced on the team's machine, inside the Compose cluster
from this repository, with rank 10, 10 iterations, regularization 0.1, seed 42,
10 user blocks and 10 item blocks held fixed for every run. Local mode runs one
core. Cluster mode runs against `spark://node0:7077` with one core and 1g of
memory per executor, and all containers run on one physical host.

Each median is pooled over every row in `benchmarks/results.csv` for that
dataset, mode and worker count, not taken from a single session, and the Runs
column says how many runs it rests on. The cache timings come from
`benchmarks/cache_results.csv`.

### MovieLens 100K and 1M in three modes

| Dataset | Mode | Registered workers | Runs | Median fit (s) | Min (s) | Max (s) | Test RMSE | Scored rows |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100K | Spark local mode, one core | none | 6 | 11.1012 | 9.5972 | 13.9483 | 0.9138 | 19,964 |
| 100K | Cluster | 1 (node1) | 6 | 14.0111 | 11.4481 | 18.5340 | 0.9138 | 19,964 |
| 100K | Cluster | 2 (node1 and node2) | 9 | 12.1159 | 9.3326 | 13.8084 | 0.9138 | 19,964 |
| 1M | Spark local mode, one core | none | 3 | 19.7914 | 15.0300 | 21.9645 | 0.8703 | 199,663 |
| 1M | Cluster | 1 (node1) | 3 | 16.8889 | 16.8462 | 19.7280 | 0.8703 | 199,663 |
| 1M | Cluster | 2 (node1 and node2) | 3 | 15.0550 | 14.9552 | 20.2018 | 0.8703 | 199,663 |

The answer these rows give is a crossover: at 100K local mode is the faster way
to run, and at 1M the cluster wins by 1.31x wall time, 15.0550 s against
19.7914 s.

Worker scaling against the one-worker median is 1.16x at two workers on 100K,
14.0111 s down to 12.1159 s, and 1.12x on 1M, 16.8889 s down to 15.0550 s,
against an ideal 2.00x.

Local against cluster, 100K: local 11.1012 s, one cluster worker 14.0111 s, two
cluster workers 12.1159 s, so local is ahead of both cluster configurations and
one remote worker is 1.26x slower than local. Local against cluster, 1M: local
19.7914 s, one cluster worker 16.8889 s, two cluster workers 15.0550 s, so even
one remote worker is 1.17x faster than local, and the smallest tested dataset
where the cluster median beats the local median is 1M.

See [docs/speedup.png](speedup.png) for worker scaling against the ideal line,
now with a series for 100K and a series for 1M, and
[docs/scaling.png](scaling.png) for median fit time by dataset size, now with
local, one-worker and two-worker cluster points at both 100K and 1M, so the
crossover between the two datasets is visible on the chart.

Quality is identical across modes within each dataset, as it must be, because
every mode runs the same split with the same settings: test RMSE 0.913757 on
100K with 19,964 scored rows and 0.87034 on 1M with 199,663 scored rows.

### Why the cluster wins at 1M and not at 100K

At one worker the cluster has no extra parallelism to offer, so the only things
that change are where the work happens and what crosses the network. In local
mode the driver and the only executor share one JVM and one filesystem, so
factor blocks never leave memory. On the cluster the driver in node0 ships tasks
to node1 and exchanges factor blocks with it over the Docker bridge, so every
iteration pays serialization and network on top of the solve.

At 100K the iteration is small, so there is not enough work in an iteration to
absorb the cost of shipping tasks and factor blocks, and the overhead outweighs
whatever the remote executor gives back. At 1M the same fit carries ten times
the ratings, 800,505 training rows against 80,006, while the number of factor
blocks exchanged per iteration is set by the rank and the block counts rather
than by dataset size, so the per-iteration overhead stays roughly the same size
while the per-iteration work grows. The overhead's share of each iteration
falls, and one remote worker ends up 1.17x faster than local and two 1.31x
faster. These rows cannot separate serialization from network from the separate
JVM's own garbage collection and JIT behaviour, so that is the shape of the
effect, not a measured split of it.

The 100K ordering is not stable, though. The two-worker cluster group spans
9.3326 s to 13.8084 s across nine runs and the local group spans 9.5972 s to
13.9483 s across six, so the two ranges almost entirely overlap. A faster
cluster session at 100K is inside that noise: the 100K cluster advantage is not
reproducible run to run, and the earlier 1.57x worker-scaling figure came from
three runs in one session and does not survive pooling. The 1M conclusion is the
one that survives, and it is still thin: three runs per group, and the local
group's fastest run of 15.0300 s sits inside the two-worker group's range up to
20.2018 s. Treat 1.31x as the direction to trust rather than a precise figure.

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

### Limits of these results

- Everything ran on one physical host in Docker, so the cluster shares CPU, RAM
  and disk with the local run it is compared against. The comparison holds for this
  setup only.
- The pooled groups are uneven and wide. The 100K two-worker group spans 9.3326 s
  to 13.8084 s over nine runs and the 100K local group spans 9.5972 s to 13.9483 s
  over six, so the 100K ordering sits inside the noise and nothing is claimed from
  it. The 100K one-worker group is the widest of the three, 11.4481 s to
  18.5340 s, so its median is the least stable number in the table. Each 1M group
  rests on three runs. Only the 1M comparison is claimed, and only as a direction.
- The cache experiment covers 1M with three fits, run twice. It does not show what
  happens over ten fits, at 10M, or with more executor memory, and the two batches
  are not averaged because they cannot be separated from machine drift.
- A faster cluster run is a timing crossover. No capacity limit or hardware claim
  follows from it.
