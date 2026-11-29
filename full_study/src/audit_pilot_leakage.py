"""Audit of the PILOT's condition C ("rag_hard"): did the gold page still leak in?

The pilot removed only the exact gold answer from the index. Other answers from
the same NIH page (e.g. "What causes X?" when the question was "What are the
symptoms of X?") stayed in. This script maps every passage the pilot showed in
condition C back to its MedQuAD page and counts same-page passages.

Usage: python full_study/src/audit_pilot_leakage.py --pilot results_scored.csv
Output: full_study/outputs/pilot_leakage_audit.csv
"""
import argparse
import json

import pandas as pd

from common import DATA, OUT, normalise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default="results_scored.csv")
    args = ap.parse_args()
    c = pd.read_csv(DATA / "corpus.csv")
    c["norm"] = c.answer.map(normalise)

    def pages_of(text):
        key = normalise(text)[:200]
        return set(c.loc[c.norm.str.contains(key, regex=False), "page_id"])

    r = pd.read_csv(args.pilot)
    rows = []
    for q in r[r.condition == "rag_hard"].itertuples():
        gold = pages_of(q.reference)
        ps = json.loads(q.passages)
        same = sum(bool(pages_of(p["text"]) & gold) for p in ps)
        rows.append({"qid": q.qid, "question": q.question, "gold_pages": ";".join(sorted(gold)),
                     "passages": len(ps), "same_page_passages": same})
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "pilot_leakage_audit.csv", index=False)
    print(f"{(d.same_page_passages > 0).sum()} of {len(d)} pilot questions had >= 1 passage from the "
          f"gold page in condition C; {d.same_page_passages.sum()} of {d.passages.sum()} passages overall")


if __name__ == "__main__":
    main()
