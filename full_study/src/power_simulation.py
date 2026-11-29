"""Sample-size justification by simulation from the pilot's paired differences.

Method
  For each candidate n, draw n questions WITH replacement from the 20 pilot
  questions (keeping each question's paired difference intact), run the same
  Wilcoxon signed-rank test the analysis uses, and count how often p falls
  below the strictest Holm threshold in the confirmatory family
  (alpha / family size). That threshold is what the smallest p-value must beat,
  so the power estimate is conservative.

  Pilot effects are noisy and probably inflated (n = 20), so we also simulate
  a "half effect" scenario: each sampled question's difference has its sign
  flipped at random for a random half of the questions: with probability 0.5 the
  question is treated as "no true effect" and its difference gets a random
  sign. The expected mean difference is then half the pilot's, and the
  zero-inflated shape of rate metrics (many exact zeros) is preserved.
  (Shifting every difference by a constant would turn the zeros into small
  negatives and distort the rank test, so we do not do that.)

Usage: python full_study/src/power_simulation.py --pilot results_scored.csv
Output: full_study/outputs/power_simulation.csv and a printed table.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import OUT, load_config

ALPHA = 0.05
FAMILY_SIZE = 9          # primary metric: 4 contrasts x 2 models + the RQ3 model-difference test
N_GRID = [100, 150, 200, 240, 300, 400]
N_SIM = 4000


def paired_diffs(res, metric, a, b):
    piv = res.pivot(index="qid", columns="condition", values=metric)[[a, b]].dropna()
    return (piv[b] - piv[a]).to_numpy()


def power(diffs, n, alpha, rng, dilute=0.0, n_sim=N_SIM):
    hits = 0
    for _ in range(n_sim):
        d = rng.choice(diffs, size=n, replace=True)
        if dilute:
            null = rng.random(n) < dilute
            d = np.where(null, d * rng.choice([-1, 1], size=n), d)
        if np.all(d == 0):
            continue
        if wilcoxon(d).pvalue < alpha:
            hits += 1
    return hits / n_sim


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default="results_scored.csv")
    args = ap.parse_args()
    res = pd.read_csv(args.pilot)
    rng = np.random.default_rng(cfg["SEED"])
    alpha_strict = ALPHA / FAMILY_SIZE

    rows = []
    contrasts = [("closed_book", "rag"), ("closed_book", "rag_hard"), ("rag_hard", "rag")]
    for metric in ["support_rate", "semantic_sim", "rougeL"]:
        for a, b in contrasts:
            d = paired_diffs(res, metric, a, b)
            for scen, dil in [("pilot effect", 0.0), ("half effect", 0.5)]:
                for n in N_GRID:
                    rows.append({"metric": metric, "comparison": f"{b} vs {a}",
                                 "scenario": scen, "pilot_mean_diff": d.mean(),
                                 "expected_sim_diff": d.mean() * (1 - dil), "n": n,
                                 "power": power(d, n, alpha_strict, rng, dilute=dil)})
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "power_simulation.csv", index=False)
    tab = out.pivot_table(index=["metric", "comparison", "scenario"], columns="n", values="power")
    print(f"Power at alpha = {ALPHA}/{FAMILY_SIZE} = {alpha_strict:.4f} (Wilcoxon, {N_SIM} sims)\n")
    print(tab.round(2).to_string())


if __name__ == "__main__":
    main()
