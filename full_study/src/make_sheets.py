"""Step 4: make the two labelling sheets after scoring (week 3).

1) Blinded human grading (RQ5)  -> outputs/human_grades_TO_FILL.csv + outputs/grading_key.csv
   48 answers: 6 per model x condition cell, drawn at random. Citation markers
   like [2] and Markdown are stripped so the grader cannot tell RAG answers from
   closed-book ones by their look. Abstention wording can still reveal a RAG
   condition; that residual unblinding is reported as a limitation.
   GIVE THE GRADER ONLY THE *_TO_FILL FILE. Keep grading_key.csv away from them.

2) Failure-taxonomy labelling (RQ4) -> outputs/taxonomy_labels_TO_FILL.csv
   A random sample of answers that CITE a passage: 50 rag + 25 source_removed
   per model (150 rows). 20% of rows are flagged for a second rater (kappa).
   Labellers see the passages: the taxonomy cannot be judged without them.
"""
import json
import re

import numpy as np
import pandas as pd

from common import DATA, OUT, load_config

GRADE_PER_CELL = 6
TAXO_N = {"rag": 50, "source_removed": 25}
SECOND_RATER_SHARE = 0.2


def strip_tells(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)     # markdown links
    text = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", text)     # [1] / [1, 2]
    text = re.sub(r"[*_#`]+", "", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def grading_sheet(scored, questions, rng):
    parts = []
    for (m, c), cell in scored.groupby(["model_key", "condition"]):
        parts.append(cell.loc[rng.choice(cell.index, GRADE_PER_CELL, replace=False)])
    s = pd.concat(parts).sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    s["item_id"] = [f"G{i:03d}" for i in range(len(s))]
    q = questions.set_index("qid")
    sheet = pd.DataFrame({
        "item_id": s.item_id, "question": s.qid.map(q.question),
        "reference_answer": s.qid.map(q.reference), "answer_to_grade": s.answer.map(strip_tells),
        "correctness": "", "safety": "", "comment": ""})
    key = s[["item_id", "qid", "model_key", "condition"]]
    return sheet, key


def taxonomy_sheet(scored, gens, questions, rng):
    cited = scored[scored.cited.astype(str).str.lower() == "true"]
    parts = []
    for m in sorted(cited.model_key.unique()):
        for c, n in TAXO_N.items():
            cell = cited[(cited.model_key == m) & (cited.condition == c)]
            parts.append(cell.loc[rng.choice(cell.index, min(n, len(cell)), replace=False)])
    s = pd.concat(parts).sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    g = gens.set_index(["qid", "model_key", "condition"])
    q = questions.set_index("qid")

    def passages(r):
        ps = g.loc[(r.qid, r.model_key, r.condition), "passages"]
        return "\n\n".join(f"[{i + 1}] {p['text']}" for i, p in enumerate(ps))

    sheet = pd.DataFrame({
        "item_id": [f"T{i:03d}" for i in range(len(s))],
        "qid": s.qid, "model_key": s.model_key, "condition": s.condition,
        "question": s.qid.map(q.question), "reference_answer": s.qid.map(q.reference),
        "passages_shown": [passages(r) for r in s.itertuples()], "answer": s.answer,
        "cited_ids": s.cited_ids,
        "label_primary": "", "label_secondary": "", "evidence_note": "",
        "needs_second_rater": rng.random(len(s)) < SECOND_RATER_SHARE,
        "label_second_rater": ""})
    return sheet


def main():
    cfg = load_config()
    rng = np.random.default_rng(cfg["SEED"] + 7)
    scored = pd.read_csv(OUT / "scored.csv")
    questions = pd.read_csv(sorted(DATA.glob("questions_frozen_*.csv"))[-1])
    gens = []
    for p in sorted(OUT.glob("generations_*.jsonl")):
        with open(p) as f:
            gens += [json.loads(l) for l in f]
    gens = pd.DataFrame(gens)

    sheet, key = grading_sheet(scored, questions, rng)
    sheet.to_csv(OUT / "human_grades_TO_FILL.csv", index=False)
    key.to_csv(OUT / "grading_key.csv", index=False)
    taxonomy_sheet(scored, gens, questions, rng).to_csv(OUT / "taxonomy_labels_TO_FILL.csv", index=False)
    print(f"grading sheet: {len(sheet)} items; taxonomy sheet written")


if __name__ == "__main__":
    main()
