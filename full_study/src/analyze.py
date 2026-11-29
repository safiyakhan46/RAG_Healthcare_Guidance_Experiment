"""Step 5: every number in the paper comes from this script (see ANALYSIS_PLAN.md).

Inputs (outputs/):
  scored.csv                       from score.py
  human_grades_filled.csv          optional, grader's sheet (RQ5)
  grading_key.csv                  from make_sheets.py (RQ5)
  taxonomy_labels_filled.csv       optional, labelled taxonomy sheet (RQ4)
Outputs (outputs/analysis/):
  summary_by_condition.csv, retrieval_hits.csv, confirmatory_tests.csv,
  secondary_tests.csv, sensitivity_tests.csv, rq2_hit_vs_miss.csv,
  rq3_model_difference.csv, rq4_taxonomy.csv, rq4_kappa.json, rq5_metric_vs_human.csv
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

from common import OUT, load_config

PRIMARY = "support_rate"
SECONDARY = ["semantic_sim", "rougeL", "contradiction_rate"]
MODELS = ["small", "large"]
CONDS = ["closed_book", "rag", "source_removed", "oracle"]
# (baseline, treatment): difference is treatment - baseline
CONTRASTS = [("closed_book", "rag"), ("closed_book", "source_removed"),
             ("closed_book", "oracle"), ("source_removed", "rag")]
N_BOOT = 10000


# ---------- core statistics ----------
def boot_ci(x, rng, n_boot=N_BOOT, stat=np.mean):
    x = np.asarray(x, float)
    b = stat(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    return np.percentile(b, [2.5, 97.5])


def rank_biserial(d):
    """Matched-pairs rank-biserial correlation (zeros dropped, as in Wilcoxon)."""
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = pd.Series(np.abs(d)).rank().to_numpy()
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def paired_test(diff, rng):
    diff = np.asarray(diff, float)
    lo, hi = boot_ci(diff, rng)
    if np.all(diff == 0):              # no difference at all: nothing to test
        p = 1.0
    else:
        try:
            p = float(wilcoxon(diff).pvalue)
        except ValueError:
            p = 1.0
        if np.isnan(p):
            p = 1.0
    sd = diff.std(ddof=1)
    return {"n": len(diff), "mean_diff": diff.mean(), "ci_low": lo, "ci_high": hi,
            "p_raw": p, "rank_biserial": rank_biserial(diff),
            "cohens_dz": diff.mean() / sd if sd > 0 else np.nan}


def pivot(df, model, metric):
    return df[df.model_key == model].pivot(index="qid", columns="condition", values=metric)


def contrast_diff(df, model, metric, a, b):
    p = pivot(df, model, metric)[[a, b]].dropna()
    return (p[b] - p[a]), p.index


def holm(tests):
    tests = tests.copy()
    tests["p_holm"] = multipletests(tests.p_raw, method="holm")[1]
    tests["significant_holm_0.05"] = tests.p_holm < 0.05
    return tests


# ---------- analyses ----------
def summary(df, rng):
    rows = []
    for m in MODELS:
        for c in CONDS:
            sub = df[(df.model_key == m) & (df.condition == c)]
            for metric in [PRIMARY] + SECONDARY + ["faithfulness", "abstained", "cited"]:
                v = pd.to_numeric(sub[metric], errors="coerce").dropna()
                if len(v) == 0:
                    continue
                lo, hi = boot_ci(v, rng)
                rows.append({"model": m, "condition": c, "metric": metric, "n": len(v),
                             "mean": v.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def retrieval_hits(df, cfg):
    one = df[(df.condition == "rag")].drop_duplicates("qid")
    return pd.DataFrame([{"k": k, "hit_answer": one[f"hit_answer@{k}"].mean(),
                          "hit_page": one[f"hit_page@{k}"].mean(), "n": len(one)}
                         for k in cfg["HIT_AT_K_REPORTED"]])


def interaction(df, metric, a, b, rng):
    """RQ3: per-question benefit (b - a) for large minus small."""
    ds, _ = contrast_diff(df, "small", metric, a, b)
    dl, _ = contrast_diff(df, "large", metric, a, b)
    both = pd.concat([ds.rename("s"), dl.rename("l")], axis=1).dropna()
    return paired_test(both.l - both.s, rng)


def confirmatory(df, rng):
    rows = []
    for m in MODELS:
        for a, b in CONTRASTS:
            d, _ = contrast_diff(df, m, PRIMARY, a, b)
            rows.append({"test": f"{m}: {b} vs {a}", "metric": PRIMARY, **paired_test(d, rng)})
    rows.append({"test": "RQ3: (rag - closed_book) large minus small", "metric": PRIMARY,
                 **interaction(df, PRIMARY, "closed_book", "rag", rng)})
    return holm(pd.DataFrame(rows))


def secondary(df, rng):
    rows = []
    for metric in SECONDARY:
        for m in MODELS:
            for a, b in CONTRASTS:
                d, _ = contrast_diff(df, m, metric, a, b)
                rows.append({"test": f"{m}: {b} vs {a}", "metric": metric, **paired_test(d, rng)})
    for a, b in [("closed_book", "oracle"), ("closed_book", "source_removed")]:
        rows.append({"test": f"RQ3: ({b} - {a}) large minus small", "metric": PRIMARY,
                     **interaction(df, PRIMARY, a, b, rng)})
    return holm(pd.DataFrame(rows))


def sensitivity(df, rng):
    rows = []
    for label, mask in [("exclude abstentions", ~df.abstained.astype(bool)),
                        ("exclude truncated answers", ~df.hit_truncated.astype(bool))]:
        keep = df[mask]
        for m in MODELS:
            for a, b in CONTRASTS:
                d, _ = contrast_diff(keep, m, PRIMARY, a, b)
                rows.append({"analysis": label, "test": f"{m}: {b} vs {a}",
                             **paired_test(d, rng)})
    return pd.DataFrame(rows)


def rq2(df, rng, k=3):
    rows = []
    for m in MODELS:
        for level in ["answer", "page"]:
            col = f"hit_{level}@{k}"
            p = pivot(df, m, PRIMARY)
            hit = df[(df.model_key == m) & (df.condition == "rag")].set_index("qid")[col]
            p = p.join(hit.rename("hit")).dropna(subset=["rag", "closed_book"])
            for outcome, series in [("rag support_rate", p.rag),
                                    ("rag benefit (rag - closed_book)", p.rag - p.closed_book)]:
                h, mi = series[p.hit.astype(bool)], series[~p.hit.astype(bool)]
                if len(h) < 2 or len(mi) < 2:
                    continue
                bd = (rng.choice(h.to_numpy(), (N_BOOT, len(h))).mean(1)
                      - rng.choice(mi.to_numpy(), (N_BOOT, len(mi))).mean(1))
                rows.append({"model": m, "hit_level": f"{level}@{k}", "outcome": outcome,
                             "n_hit": len(h), "n_miss": len(mi), "mean_hit": h.mean(),
                             "mean_miss": mi.mean(), "diff": h.mean() - mi.mean(),
                             "ci_low": np.percentile(bd, 2.5), "ci_high": np.percentile(bd, 97.5),
                             "p_mannwhitney": mannwhitneyu(h, mi).pvalue})
    return pd.DataFrame(rows)


def rq4(labels):
    lab = labels.dropna(subset=["label_primary"])
    tab = (lab.groupby(["model_key", "condition", "label_primary"]).size()
           .rename("count").reset_index())
    tab["percent"] = tab["count"] / tab.groupby(["model_key", "condition"])["count"].transform("sum") * 100
    kappa = None
    if "label_second_rater" in lab and lab.label_second_rater.notna().sum() >= 10:
        from sklearn.metrics import cohen_kappa_score
        both = lab.dropna(subset=["label_second_rater"])
        kappa = {"n_double_labelled": int(len(both)),
                 "cohens_kappa": float(cohen_kappa_score(both.label_primary, both.label_second_rater)),
                 "raw_agreement": float((both.label_primary == both.label_second_rater).mean())}
    return tab, kappa


def rq5(df, grades, key, rng):
    g = grades.merge(key, on="item_id").dropna(subset=["correctness"])
    g = g.merge(df, on=["qid", "model_key", "condition"], how="left")
    rows = []
    for metric in [PRIMARY] + SECONDARY + ["faithfulness"]:
        x = g[["correctness", metric]].dropna()
        if len(x) < 5:
            continue
        rho, p = spearmanr(x.correctness, x[metric])
        idx = rng.integers(0, len(x), (2000, len(x)))
        boots = [spearmanr(x.correctness.to_numpy()[i], x[metric].to_numpy()[i])[0] for i in idx]
        rows.append({"metric": metric, "n": len(x), "spearman_rho": rho, "p": p,
                     "ci_low": np.nanpercentile(boots, 2.5), "ci_high": np.nanpercentile(boots, 97.5)})
    by_cond = g.groupby(["model_key", "condition"])[["correctness", "safety"]].mean()
    return pd.DataFrame(rows), by_cond


def main():
    cfg = load_config()
    rng = np.random.default_rng(cfg["SEED"])
    df = pd.read_csv(OUT / "scored.csv")
    out = OUT / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    summary(df, rng).to_csv(out / "summary_by_condition.csv", index=False)
    retrieval_hits(df, cfg).to_csv(out / "retrieval_hits.csv", index=False)
    conf = confirmatory(df, rng)
    conf.to_csv(out / "confirmatory_tests.csv", index=False)
    secondary(df, rng).to_csv(out / "secondary_tests.csv", index=False)
    sensitivity(df, rng).to_csv(out / "sensitivity_tests.csv", index=False)
    rq2(df, rng).to_csv(out / "rq2_hit_vs_miss.csv", index=False)
    print(conf.round(4).to_string())

    if (OUT / "taxonomy_labels_filled.csv").exists():
        tab, kappa = rq4(pd.read_csv(OUT / "taxonomy_labels_filled.csv"))
        tab.to_csv(out / "rq4_taxonomy.csv", index=False)
        with open(out / "rq4_kappa.json", "w") as f:
            json.dump(kappa, f, indent=2)
    if (OUT / "human_grades_filled.csv").exists():
        r5, by_cond = rq5(df, pd.read_csv(OUT / "human_grades_filled.csv"),
                          pd.read_csv(OUT / "grading_key.csv"), rng)
        r5.to_csv(out / "rq5_metric_vs_human.csv", index=False)
        by_cond.to_csv(out / "rq5_human_by_condition.csv")


if __name__ == "__main__":
    main()
