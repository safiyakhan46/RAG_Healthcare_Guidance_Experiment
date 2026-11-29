"""Draw and freeze the full-study question set (run ONCE, before any model).

Eligibility (same spirit as the pilot):
  * reference answer 40-300 words
  * question text appears only once in the corpus (no ambiguous duplicates)
  * the answer is the indexed copy of its text (so the gold passage is unique)

Stratification:
  Cells are (source website x question type). Each cell's allocation is
  proportional to the SQUARE ROOT of its size (largest-remainder rounding,
  capped at what the cell holds). Square-root allocation sits between
  proportional sampling (GARD/GHR and "information" would dominate) and equal
  allocation (tiny cells would be over-represented).

Leakage audit for the source-removed condition:
  For every frozen question we list the pages that must leave the index:
  the gold page, every page carrying the identical answer text, and every
  page with an answer whose 5-word-shingle Jaccard similarity to the gold
  answer is >= LEAKAGE_JACCARD (near-copies across NIH sites).

Outputs (full_study/data/):
  questions_frozen_<date>.csv   the frozen set (commit this before any run)
  questions_frozen_<date>.json  date, seed, counts, SHA-256 of the CSV
"""
import argparse
import datetime as dt
import json
import math

import numpy as np
import pandas as pd

from common import DATA, corpus_content_sha256, questions_content_sha256, jaccard, load_config, sha256_file, shingles


def sqrt_allocation(sizes: pd.Series, n: int) -> pd.Series:
    w = np.sqrt(sizes.astype(float))
    alloc = pd.Series(0, index=sizes.index)
    remaining = n
    active = sizes.copy()
    # iterate so capped cells hand their surplus to the others
    while remaining > 0 and len(active):
        w = np.sqrt(active.astype(float))
        raw = w / w.sum() * remaining
        base = np.floor(raw).astype(int)
        rem = (raw - base).sort_values(ascending=False)
        extra = remaining - base.sum()
        base.loc[rem.index[:extra]] += 1
        take = np.minimum(base, active - alloc.loc[active.index])
        alloc.loc[active.index] += take
        remaining = n - alloc.sum()
        active = sizes[alloc < sizes]
        if take.sum() == 0:
            break
    return alloc


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.date.today().isoformat())
    args = ap.parse_args()

    c = pd.read_csv(DATA / "corpus.csv")
    dup_question = c.question.str.lower().duplicated(keep=False)   # over the WHOLE corpus
    elig = c[c.n_words.between(cfg["REF_MIN_WORDS"], cfg["REF_MAX_WORDS"])
             & c.in_index & ~dup_question]

    sizes = elig.groupby(["source", "qtype"]).size()
    alloc = sqrt_allocation(sizes, cfg["N_QUESTIONS"])
    rng = np.random.default_rng(cfg["SEED"])
    parts = []
    for (src, qt), k in alloc.items():
        if k == 0:
            continue
        cell = elig[(elig.source == src) & (elig.qtype == qt)]
        idx = rng.choice(cell.index.to_numpy(), size=int(k), replace=False)
        parts.append(c.loc[idx])
    fq = pd.concat(parts).sort_values("answer_id").reset_index(drop=True)
    assert len(fq) == cfg["N_QUESTIONS"], len(fq)

    # Leakage audit: pages to remove in the source-removed condition
    idx_answers = c[c.in_index]
    sh_all = [shingles(t, cfg["LEAKAGE_SHINGLE"]) for t in idx_answers.answer]
    excl, near_counts = [], []
    for r in fq.itertuples():
        g = shingles(r.answer, cfg["LEAKAGE_SHINGLE"])
        pages = {r.page_id} | set(json.loads(r.pages_with_same_text))
        near = {p for p, s, aid in zip(idx_answers.page_id, sh_all, idx_answers.answer_id)
                if aid != r.answer_id and jaccard(g, s) >= cfg["LEAKAGE_JACCARD"]}
        near_counts.append(len(near - pages))
        excl.append(json.dumps(sorted(pages | near)))
    fq["exclude_pages_source_removed"] = excl
    fq["n_near_duplicate_pages"] = near_counts
    fq.insert(0, "qid", [f"Q{i:03d}" for i in range(len(fq))])

    keep = ["qid", "answer_id", "page_id", "source", "subset", "qtype", "focus", "url",
            "question", "answer", "n_words", "exclude_pages_source_removed", "n_near_duplicate_pages"]
    fq = fq[keep].rename(columns={"answer_id": "gold_answer_id", "page_id": "gold_page_id",
                                  "answer": "reference"})
    out = DATA / f"questions_frozen_{args.date}.csv"
    fq.to_csv(out, index=False)

    meta = {
        "frozen_on": args.date,
        "seed": cfg["SEED"],
        "n": len(fq),
        "eligible_pool": int(len(elig)),
        "allocation": "sqrt-proportional over source x qtype cells",
        "by_source": fq.source.value_counts().to_dict(),
        "by_qtype": fq.qtype.value_counts().to_dict(),
        "max_share_source": round(fq.source.value_counts(normalize=True).max(), 3),
        "max_share_qtype": round(fq.qtype.value_counts(normalize=True).max(), 3),
        "questions_with_near_duplicates_removed": int((fq.n_near_duplicate_pages > 0).sum()),
        "corpus_content_sha256": corpus_content_sha256(c),
        "questions_sha256": sha256_file(out),
        "questions_content_sha256": questions_content_sha256(fq),
    }
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
