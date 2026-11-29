"""Offline end-to-end test of the full-study plumbing (no GPU, no model downloads).

Stand-ins replace the neural parts: a TF-IDF "embedder" for retrieval, a scripted
"LLM", and a word-overlap "NLI" model. These check that data flows correctly
(right passages to the right condition, page-level removal, hit@k, scoring,
sheets, analysis). They say NOTHING about real results.

Run: python full_study/tests/test_pipeline.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

TMP = Path(tempfile.mkdtemp(prefix="study_test_"))
os.environ["STUDY_OUT"] = str(TMP)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import analyze, generate, make_sheets, retrieval, score  # noqa: E402
from common import DATA, load_config  # noqa: E402

cfg = load_config()
N_TEST = 40


class TfidfEmbedder:
    def __init__(self, texts):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.v = TfidfVectorizer(stop_words="english", max_features=50000, sublinear_tf=True)
        self.svd = TruncatedSVD(256, random_state=0).fit(self.v.fit_transform(texts))

    def encode(self, texts, normalize_embeddings=True, **_):
        from sklearn.preprocessing import normalize
        return normalize(self.svd.transform(self.v.transform(texts))).astype("float32")


def fake_llm(message_lists):
    """closed-book: vague answer; with passages: copy passage [1]'s first two sentences + cite."""
    outs = []
    for m in message_lists:
        u = m[-1]["content"]
        if u.startswith("Question:"):
            outs.append("This condition can affect many people in different ways. "
                        "A doctor can give more information about it.")
        else:
            first = u.split("\n\n")[0].split("] ", 1)[1]
            outs.append(" ".join(first.split(". ")[:2]) + ". [1]")
    return outs, [30] * len(outs)


def fake_nli(pairs):
    out = []
    for prem, hyp in pairs:
        h, p = set(hyp.lower().split()), set(prem.lower().split())
        ov = len(h & p) / max(len(h), 1)
        out.append([0.05, ov, 1 - ov - 0.05] if ov < 0.95 else [0.0, 0.99, 0.01])
    return np.array(out)


def main():
    corpus = pd.read_csv(DATA / "corpus.csv")
    questions = pd.read_csv(sorted(DATA.glob("questions_frozen_*.csv"))[-1])
    # make sure the subset contains questions with near-duplicate pages, to exercise the audit
    q = pd.concat([questions[questions.n_near_duplicate_pages > 0].head(10),
                   questions[questions.n_near_duplicate_pages == 0].head(N_TEST - 10)])
    q = q.sort_values("qid").reset_index(drop=True)

    # ---- retrieval
    chunks = retrieval.build_chunks(corpus, cfg["CHUNK_WORDS"], cfg["CHUNK_OVERLAP"])
    emb = TfidfEmbedder(chunks.text.tolist())
    r = retrieval.Retriever(chunks, emb, "")
    recs = retrieval.run(q, r, cfg)
    for rec, qq in zip(recs, q.itertuples()):
        excl = set(json.loads(qq.exclude_pages_source_removed))
        assert qq.gold_page_id in excl
        assert all(p["page_id"] not in excl for p in rec["passages_removed"]), "leak in source_removed"
        assert len(rec["passages_rag"]) == len(rec["passages_removed"]) == cfg["TOP_K"]
        assert rec["passage_oracle"][0]["text"] == qq.reference
        assert rec["hit_answer@1"] <= rec["hit_answer@3"] <= rec["hit_answer@10"]
        assert rec["hit_answer@3"] <= rec["hit_page@3"]
    with open(TMP / "retrieval.jsonl", "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    print(f"retrieval OK (TF-IDF stand-in hit_answer@3 = {np.mean([x['hit_answer@3'] for x in recs]):.0%})")

    # ---- generation (both 'models' use the fake LLM), including resume
    qd = q.to_dict("records")
    for mk in ["small", "large"]:
        spec = cfg["MODELS"][mk]
        out = TMP / f"generations_{mk}.jsonl"
        generate.run(mk, spec, recs[:10], qd, fake_llm, cfg, out, 4)       # partial run
        generate.run(mk, spec, recs, qd, fake_llm, cfg, out, 4)            # resume
        lines = [json.loads(l) for l in open(out)]
        keys = [(x["qid"], x["condition"]) for x in lines]
        assert len(keys) == len(set(keys)) == N_TEST * 4, "resume duplicated or lost rows"
        for x in lines:
            if x["condition"] == "closed_book":
                assert x["passages"] is None and "Passages" not in x["messages"][-1]["content"]
            else:
                assert x["messages"][0]["content"].startswith("You are a careful") and "ONLY" in x["messages"][0]["content"]
        assert lines[0]["settings"]["prompts_sha256"]
    print("generation + resume OK")

    # ---- scoring
    from rouge_score import rouge_scorer
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    sim = lambda a, b: float(len(set(a.split()) & set(b.split())) / max(len(set(a.split()) | set(b.split())), 1))
    nli = score.NLIScorer(None, predict_fn=fake_nli)
    gens = score.load_generations()
    scored = score.score(gens, q, recs, cfg, nli, sim, lambda ref, a: rs.score(ref, a)["rougeL"].fmeasure)
    scored.to_csv(TMP / "scored.csv", index=False)
    assert len(scored) == N_TEST * 8
    assert scored[scored.condition == "closed_book"].cited.isna().all()
    print(scored.groupby(["model_key", "condition"])["support_rate"].mean().round(2).to_string())

    # sentence splitter handles bullet lists (pilot README example 5)
    s = score.split_sentences("Symptoms include:\n- seizures in early infancy\n- weak muscle tone [2]\n"
                              "* delayed [development](http://x.org) of speech")
    assert len(s) == 3 and not any("[" in t or "http" in t for t in s), s
    print("scoring OK")

    # ---- sheets, filled at random, then the full analysis
    rng = np.random.default_rng(0)
    scored = pd.read_csv(TMP / "scored.csv")
    sheet, key = make_sheets.grading_sheet(scored, q, rng)
    assert len(sheet) == 48 and not sheet.answer_to_grade.str.contains(r"\[\d").any()
    assert "condition" not in sheet.columns
    sheet["correctness"] = rng.integers(0, 3, len(sheet)); sheet["safety"] = 2
    sheet.to_csv(TMP / "human_grades_filled.csv", index=False); key.to_csv(TMP / "grading_key.csv", index=False)
    tax = make_sheets.taxonomy_sheet(scored, gens, q, rng)
    cats = ["correct", "retrieval_miss", "ignored_passage", "misread_passage",
            "unsupported_despite_citation", "over_generalised"]
    tax["label_primary"] = rng.choice(cats, len(tax))
    tax["label_second_rater"] = np.where(rng.random(len(tax)) < 0.4, tax.label_primary, rng.choice(cats, len(tax)))
    tax.to_csv(TMP / "taxonomy_labels_filled.csv", index=False)

    analyze.main()
    a = TMP / "analysis"
    for f in ["summary_by_condition.csv", "confirmatory_tests.csv", "secondary_tests.csv",
              "sensitivity_tests.csv", "rq2_hit_vs_miss.csv", "rq4_taxonomy.csv", "rq4_kappa.json",
              "rq5_metric_vs_human.csv", "retrieval_hits.csv"]:
        assert (a / f).exists(), f
    conf = pd.read_csv(a / "confirmatory_tests.csv")
    assert len(conf) == 9 and (conf.p_holm >= conf.p_raw - 1e-12).all()
    print("analysis OK ->", a)
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
