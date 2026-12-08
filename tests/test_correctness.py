"""Compare the Spark ALS run against the NumPy baseline on the same held-out pairs.

Prints one line per check and a final PASS or FAIL. Exit code 0 on PASS, 1 on FAIL.

    # run both programs on the shared input, then compare (the checkpoint command)
    docker compose exec -T node0 python3 tests/test_correctness.py --dataset 100k --ratings data/raw/100k/u.data

    # compare two runs that were already saved with --output
    python3 tests/test_correctness.py --serial-json benchmarks/raw/serial_100k_s42.json \
        --spark-json benchmarks/raw/spark_cluster_100k_s42.json

The tolerance is on the RMSE only. The scored-row count is checked exactly,
because equal counts mean the two programs held out the same pairs, and a
difference there is a split bug rather than a modelling difference.

Why 0.02 absolute RMSE at the same seed: measured on 100K, the largest gap
between the two implementations at a fixed seed was 0.0064, and Spark's own RMSE
moves by 0.0119 across seeds 42, 43 and 44 with everything else fixed. A bound
tighter than about 0.012 would fail for reasons unrelated to the implementation.
0.02 sits above that noise and about three times above the measured gap. On 1M the
measured gap is 0.0013. The bundled sample is a smoke test only: it scores 107
rows and the gap there is 0.060, which is noise.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERIAL = ROOT / "src" / "serial" / "train.py"
SPARK = ROOT / "src" / "distributed" / "train_spark.py"

# Total ratings in each official release, used to validate the input.
EXPECTED_RATINGS = {"100k": 100_000, "1m": 1_000_209, "10m": 10_000_054, "25m": 25_000_095}
DEFAULT_TOLERANCE = 0.02


def run(program, extra):
    """Run one training program and return the JSON it printed."""
    command = [sys.executable, str(program)] + extra
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        print(f"FAIL  {program.name} exited with {completed.returncode}")
        print(completed.stderr.strip()[-2000:])
        raise SystemExit(1)
    start = completed.stdout.find("{")
    if start < 0:
        print(f"FAIL  {program.name} printed no JSON")
        raise SystemExit(1)
    return json.loads(completed.stdout[start:])


def check(results, tolerance):
    """Run every check and return True when all of them pass."""
    failures = 0

    def report(name, ok, detail):
        nonlocal failures
        if not ok:
            failures += 1
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    report(
        "same dataset",
        results["serial"]["dataset"] == results["spark"]["dataset"],
        f"{results['serial']['dataset']} and {results['spark']['dataset']}",
    )
    report(
        "same seed",
        results["serial"]["seed"] == results["spark"]["seed"],
        f"{results['serial']['seed']} and {results['spark']['seed']}",
    )
    for field in ("ratings", "train_ratings", "test_ratings"):
        report(
            f"same {field}",
            results["serial"][field] == results["spark"][field],
            f"{results['serial'][field]} and {results['spark'][field]}",
        )
    report(
        "same held-out pairs (scored rows)",
        results["serial"]["test_scored"] == results["spark"]["test_scored"],
        f"{results['serial']['test_scored']} and {results['spark']['test_scored']}",
    )
    serial_rmse = results["serial"]["test_rmse"]
    spark_rmse = results["spark"]["test_rmse"]
    difference = abs(serial_rmse - spark_rmse)
    report(
        f"RMSE within {tolerance}",
        difference <= tolerance,
        f"serial {serial_rmse:.6f}, spark {spark_rmse:.6f}, difference {difference:.6f}",
    )
    return failures == 0


def validate(results):
    """Check the input counts and the split, independent of the comparison."""
    serial = results["serial"]
    problems = []
    expected = EXPECTED_RATINGS.get(serial["dataset"])
    if expected is not None and serial["ratings"] != expected:
        problems.append(f"expected {expected} ratings for {serial['dataset']}, read {serial['ratings']}")
    if serial["train_ratings"] + serial["test_ratings"] != serial["ratings"]:
        problems.append("train_ratings + test_ratings does not equal ratings")
    if serial["test_scored"] > serial["test_ratings"]:
        problems.append("scored more held-out rows than the split contains")
    for problem in problems:
        print(f"FAIL  input validation: {problem}")
    if not problems:
        print(f"PASS  input validation: {serial['ratings']} ratings, split {serial['train_ratings']}/{serial['test_ratings']}")
    return not problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=EXPECTED_RATINGS.keys() | {"sample"}, default="100k")
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("local", "cluster"), default="local", help="Spark mode for the comparison run")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--serial-json", type=Path, help="Compare this saved serial result instead of running it")
    parser.add_argument("--spark-json", type=Path, help="Compare this saved Spark result instead of running it")
    args = parser.parse_args()

    if args.serial_json and args.spark_json:
        results = {
            "serial": json.loads(args.serial_json.read_text()),
            "spark": json.loads(args.spark_json.read_text()),
        }
    else:
        if args.dataset != "sample" and args.ratings is None:
            parser.error("--ratings is required for a MovieLens dataset")
        common = ["--dataset", args.dataset, "--seed", str(args.seed)]
        if args.ratings:
            common += ["--ratings", str(args.ratings)]
        print(f"Running the NumPy baseline on {args.dataset}")
        results = {"serial": run(SERIAL, common)}
        print(f"Running Spark ALS in {args.mode} mode on {args.dataset}")
        results["spark"] = run(SPARK, common + ["--mode", args.mode])

    valid = validate(results)
    passed = check(results, args.tolerance)
    print()
    if valid and passed:
        print(f"PASS  {args.dataset}: Spark ALS matches the NumPy baseline on the same held-out pairs")
        return 0
    print(f"FAIL  {args.dataset}: the two runs do not match, see the lines above")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
