"""Rebuild the frozen question file from the committed IDs and verify it.

The repo commits only the frozen IDs (data/frozen_ids_2026-11-28.csv: qid and
gold answer ID). The full file (about 890 KB) repeats question and reference
text that is already in MedQuAD, and its source-removed exclusion lists are a
deterministic function of the corpus, so both are rebuilt here (the leakage
audit takes a few minutes) and the result is checked
against the SHA-256 recorded when the set was frozen on 2026-11-28
(data/questions_frozen_2026-11-28.json). If the hash does not match, the run
stops: the question set is not the frozen one.

Usage (after build_corpus.py):
  python full_study/src/restore_frozen_questions.py
"""
import json

import pandas as pd

from common import DATA, jaccard, load_config, questions_content_sha256, sha256_file, shingles

DATE = "2026-11-28"
COLS = ["qid", "gold_answer_id", "page_id", "source", "subset", "qtype", "focus", "url",
        "question", "answer", "n_words", "exclude_pages_source_removed", "n_near_duplicate_pages"]


def main():
    cfg = load_config()
    ids = pd.read_csv(DATA / f"frozen_ids_{DATE}.csv")
    raw = pd.read_csv(DATA / "corpus.csv")
    corpus = raw.set_index("answer_id")
    missing = set(ids.gold_answer_id) - set(corpus.index)
    assert not missing, f"answer IDs not in corpus: {sorted(missing)[:5]}"

    c = corpus.loc[ids.gold_answer_id].reset_index()

    # Same leakage audit as freeze_questions.py
    idx = raw[raw.in_index]
    sh_all = [shingles(t, cfg["LEAKAGE_SHINGLE"]) for t in idx.answer]
    excl, near_n = [], []
    for r in c.itertuples():
        g = shingles(r.answer, cfg["LEAKAGE_SHINGLE"])
        pages = {r.page_id} | set(json.loads(r.pages_with_same_text))
        near = {p for p, s, aid in zip(idx.page_id, sh_all, idx.answer_id)
                if aid != r.answer_id and jaccard(g, s) >= cfg["LEAKAGE_JACCARD"]}
        near_n.append(len(near - pages))
        excl.append(json.dumps(sorted(pages | near)))
    full = pd.DataFrame({
        "qid": ids.qid, "gold_answer_id": ids.gold_answer_id, "page_id": c.page_id,
        "source": c.source, "subset": c.subset, "qtype": c.qtype, "focus": c.focus,
        "url": c.url, "question": c.question, "answer": c.answer, "n_words": c.n_words,
        "exclude_pages_source_removed": excl,
        "n_near_duplicate_pages": near_n})[COLS]
    full = full.rename(columns={"page_id": "gold_page_id", "answer": "reference"})
    out = DATA / f"questions_frozen_{DATE}.csv"
    full.to_csv(out, index=False)

    with open(DATA / f"questions_frozen_{DATE}.json") as f:
        meta = json.load(f)
    if sha256_file(out) == meta["questions_sha256"]:
        print(f"Restored {len(full)} frozen questions; file SHA-256 matches the {DATE} freeze.")
    elif questions_content_sha256(pd.read_csv(out)) == meta["questions_content_sha256"]:
        print(f"Restored {len(full)} frozen questions; content hash matches the {DATE} freeze "
              "(file bytes differ only in CSV formatting).")
    else:
        raise SystemExit("STOP: the rebuilt question set does not match the frozen one.")


if __name__ == "__main__":
    main()
