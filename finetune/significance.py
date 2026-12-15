"""Is the difference between two models bigger than chance? Compare them query by query.

    python significance.py results/baseline-test-per-query.json results/final-test-run2.json

Both files must come from evaluate.py and contain per-query scores for the same split.
"""

import json
import sys
from pathlib import Path

import numpy as np

SAMPLES = 10_000
SEED = 42


def per_query(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["results"]
    return next(r for r in rows if r["split"] == "test" and r["query_prefix"])["per_query"]


def compare(differences, rng):
    """differences: (second model - first model), one value per query."""
    n = len(differences)
    observed = differences.mean()

    # Bootstrap: resample the queries to see how much the mean difference varies.
    resampled = differences[rng.integers(0, n, size=(SAMPLES, n))].mean(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])

    # Randomisation test: if the models were equivalent, each query's difference
    # could just as easily have had the opposite sign.
    signs = rng.choice([-1.0, 1.0], size=(SAMPLES, n))
    as_extreme = np.abs((signs * differences).mean(axis=1)) >= abs(observed)
    p_value = (as_extreme.sum() + 1) / (SAMPLES + 1)
    return observed, low, high, p_value


def main():
    first, second = per_query(sys.argv[1]), per_query(sys.argv[2])
    if first.keys() != second.keys():
        raise SystemExit("the two files do not cover the same queries")

    rng = np.random.default_rng(SEED)
    print(f"{len(first)} test queries; difference = second minus first")
    for metric in ("ndcg@10", "mrr@10", "recall@10"):
        differences = np.array([second[q][metric] - first[q][metric] for q in first])
        observed, low, high, p_value = compare(differences, rng)
        better = int((differences > 0).sum())
        worse = int((differences < 0).sum())
        print(
            f"{metric:<10} {observed:+.4f}   95% interval [{low:+.4f}, {high:+.4f}]   "
            f"p = {p_value:.3f}   better on {better}, worse on {worse} queries"
        )


if __name__ == "__main__":
    main()
