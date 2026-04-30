"""
Run compute_rgsm.py for every (model_type, dataset_type) combination.

Each combination is executed as a separate subprocess, and results are
saved to rgsm_{model_type}_{dataset_type}.csv. Failures in one combination
do not stop the others.
"""

import argparse
import subprocess
import sys
import time
from itertools import product


MODEL_TYPES = ["ULTRA", "MOTIF", "TRIX"]
DATASET_TYPES = ["inductive_e_r", "inductive_e", "transductive"]



def run_one(model_type: str, dataset_type: str, root: str,
            script: str = "compute_rgsm.py", max_iter: int = 50, output: str = None) -> tuple[bool, float]:
    """Run a single (model_type, dataset_type) combination. Returns (ok, seconds)."""
    if output is None:
        output = f"rgsm_{model_type}_{dataset_type}.csv"
    cmd = [
        sys.executable, script,
        "--root", root,
        "--model_type", model_type,
        "--dataset_type", dataset_type,
        "--output", output,
        "--max_iter", str(max_iter)
    ]

    print(f"\n{'=' * 70}")
    print(f"  MODEL={model_type}   DATASET_TYPE={dataset_type}")
    print(f"  -> {output}")
    print(f"  cmd: {' '.join(cmd)}")
    print('=' * 70, flush=True)

    start = time.time()
    result = subprocess.run(cmd)
    elapsed = time.time() - start

    ok = result.returncode == 0
    status = "OK" if ok else f"FAILED (exit {result.returncode})"
    print(f"[{status}] {model_type} x {dataset_type} in {elapsed:.1f}s",
          flush=True)
    return ok, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="kg-datasets/",
                        help="ULTRA datasets root directory")
    parser.add_argument("--script", default="compute_rgsm.py",
                        help="Path to compute_rgsm.py")
    parser.add_argument("--models", nargs="+", default=MODEL_TYPES,
                        choices=MODEL_TYPES,
                        help="Subset of models to run")
    parser.add_argument("--datasets", nargs="+", default=DATASET_TYPES,
                        choices=DATASET_TYPES,
                        help="Subset of dataset types to run")
    parser.add_argument("--max_iter", type=int, default=50,
                    help="Max iterations for WL to run before convergence")
    parser.add_argument("--output", default="rgsm_results.csv")

    args = parser.parse_args()

    combinations = list(product(args.models, args.datasets))
    print(f"Running {len(combinations)} combinations:")
    for m, d in combinations:
        print(f"  - {m} x {d}")

    results = []
    total_start = time.time()
    for model_type, dataset_type in combinations:
        output = f"rgsm_{model_type}_{dataset_type}_{args.max_iter}.csv"
        ok, elapsed = run_one(model_type, dataset_type, args.root, args.script, args.max_iter, output)
        results.append((model_type, dataset_type, ok, elapsed))
    total_elapsed = time.time() - total_start

    # Summary
    print(f"\n{'=' * 70}")
    print("  SUMMARY")
    print('=' * 70)
    n_ok = sum(1 for _, _, ok, _ in results if ok)
    for model_type, dataset_type, ok, elapsed in results:
        tag = "OK  " if ok else "FAIL"
        print(f"  [{tag}] {model_type:6s} x {dataset_type:16s} {elapsed:7.1f}s")
    print(f"\n  {n_ok}/{len(results)} succeeded  |  total {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()