"""Draw docs/speedup.png and docs/scaling.png from benchmarks/results.csv.

    python3 benchmarks/plot_results.py

Speedup uses the one-worker Spark median for the same dataset as the denominator,
which is what the checkpoint plan asks for. Nothing is drawn from invented data:
if the CSV has no cluster rows, the script says what is missing and writes nothing.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["sample", "100k", "1m", "10m", "25m"]
RATINGS = {"sample": 528, "100k": 100_000, "1m": 1_000_209, "10m": 10_000_054, "25m": 25_000_095}
INK = "#1f2933"
MUTED = "#52606d"
BLUE = "#1f4e79"
AMBER = "#b26a00"


def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def load(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups = {}
    for row in rows:
        key = (row["dataset"], row["mode"], int(row["workers"]))
        groups.setdefault(key, []).append(float(row["fit_seconds"]))
    return {key: median(values) for key, values in groups.items()}


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=12, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=10, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=10, color=MUTED)
    ax.grid(True, alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def speedup_chart(medians, out):
    datasets = [d for d in ORDER if any(k[0] == d and k[1] == "cluster" and k[2] > 1 for k in medians)]
    if not datasets:
        print("speedup chart skipped: no cluster rows with more than one worker yet")
        return False
    dataset = datasets[0]
    workers = sorted(k[2] for k in medians if k[0] == dataset and k[1] == "cluster")
    if 1 not in workers:
        print(f"speedup chart skipped: no one-worker cluster row for {dataset} to divide by")
        return False
    base = medians[(dataset, "cluster", 1)]
    measured = [base / medians[(dataset, "cluster", w)] for w in workers]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    ax.plot(workers, workers, "--", color=MUTED, linewidth=1.2, label="ideal")
    ax.plot(workers, measured, "-o", color=BLUE, linewidth=2, label=f"measured, {dataset}")
    for w, value in zip(workers, measured):
        ax.annotate(f"{value:.2f}x", (w, value), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=9, color=BLUE)
    ax.set_xticks(workers)
    style(ax, "Worker scaling against the one-worker median", "Spark workers", "speedup")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")
    return True


def scaling_chart(medians, out):
    datasets = [d for d in ORDER if any(k[0] == d for k in medians)]
    if not datasets:
        print("scaling chart skipped: no rows yet")
        return False
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    for mode, color in (("local", AMBER), ("cluster", BLUE)):
        xs, ys = [], []
        for index, dataset in enumerate(datasets):
            keys = [k for k in medians if k[0] == dataset and k[1] == mode]
            if not keys:
                continue
            best = min(keys, key=lambda k: medians[k])
            xs.append(index)
            ys.append(medians[best])
        if xs:
            ax.plot(xs, ys, "-o", color=color, linewidth=2, label=f"{mode} (best worker count)")
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([f"{d}\n{RATINGS[d]:,} ratings" for d in datasets], fontsize=9)
    ax.set_yscale("log")
    style(ax, "ALS fit time by dataset size", "dataset", "median fit seconds, log scale")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "benchmarks" / "results.csv")
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    if not args.results.exists():
        print(f"{args.results} does not exist yet. Run benchmarks/run_benchmarks.py first.")
        return 1
    medians = load(args.results)
    if not medians:
        print(f"{args.results} has no rows yet. Run benchmarks/run_benchmarks.py first.")
        return 1
    args.docs.mkdir(parents=True, exist_ok=True)
    speedup_chart(medians, args.docs / "speedup.png")
    scaling_chart(medians, args.docs / "scaling.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
