"""Step 3: score every saved answer (no LLM needed, so this can be re-run freely).

Metrics are the pilot's, with two pre-registered fixes (ANALYSIS_PLAN.md s.4):
  * sentence splitting also breaks on new lines and bullet markers and drops
    Markdown links/formatting, so list-style answers are no longer scored as
    one giant "sentence" (pilot README, example 5)
  * abstentions are flagged and, for the PRIMARY analysis, keep their computed
    support rate (normally 0), i.e. abstaining earns no evidence credit;
    a sensitivity analysis drops them

  support_rate        PRIMARY. share of answer sentences entailed (p > 0.5) by at
                      least one chunk of the gold reference answer
  contradiction_rate  share contradicted (p > 0.5) and not entailed
  faithfulness        share entailed by the passages the model was shown
  semantic_sim        cosine similarity to the reference (all-MiniLM-L6-v2)
  rougeL              ROUGE-L F1 vs the reference
  cited / abstained   behaviour flags

Usage: python full_study/src/score.py   (reads outputs/generations_*.jsonl)
Output: outputs/scored.csv
"""
import json
import re

import numpy as np
import pandas as pd

from common import DATA, OUT, ROOT, chunk_text, load_config

ABSTAIN_PAT = re.compile(r"do(es)? not contain|not (provided|mentioned|available) in the passages"
                         r"|cannot answer", re.I)
CITE_PAT = re.compile(r"\[(\d+)\]")
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.M)


def split_sentences(text):
    text = MD_LINK.sub(r"\1", text)
    text = CITE_PAT.sub("", text)
    text = re.sub(r"[*_#`]+", "", text)
    out = []
    for line in text.split("\n"):
        is_bullet = bool(BULLET.match(line))
        line = BULLET.sub("", line).strip()
        for s in re.split(r"(?<=[.!?])\s+", line):
            s = s.strip()
            # prose: >= 4 words (pilot rule); list items are short claims: >= 2 words
            if len(s.split()) >= (2 if is_bullet else 4):
                out.append(s)
    return out


def cited_ids(text):
    return sorted({int(m) for m in CITE_PAT.findall(MD_LINK.sub("", text))})


class NLIScorer:
    CON, ENT = 0, 1          # label order of cross-encoder/nli-deberta-v3-base

    def __init__(self, model_name, device=None, thr=0.5, predict_fn=None):
        if predict_fn is None:
            from sentence_transformers import CrossEncoder
            ce = CrossEncoder(model_name, device=device)
            predict_fn = lambda pairs: np.array(ce.predict(
                pairs, apply_softmax=True, batch_size=32, show_progress_bar=False))
        self.predict = predict_fn
        self.thr = thr

    def scores(self, answer, premises):
        sents = split_sentences(answer)
        if not sents or not premises:
            return np.nan, np.nan, len(sents)
        pairs = [(p, s) for s in sents for p in premises]
        probs = np.asarray(self.predict(pairs)).reshape(len(sents), len(premises), 3)
        ent = probs[:, :, self.ENT].max(axis=1)
        con = probs[:, :, self.CON].max(axis=1)
        return (float((ent > self.thr).mean()),
                float(((con > self.thr) & (ent <= self.thr)).mean()), len(sents))


def load_generations():
    rows = []
    for p in sorted(OUT.glob("generations_*.jsonl")):
        with open(p) as f:
            rows += [json.loads(l) for l in f]
    return pd.DataFrame(rows)


def score(gens, questions, retrieval, cfg, nli, sim_fn, rouge_fn):
    q = questions.set_index("qid")
    hits = {r["qid"]: r for r in retrieval}
    gold_chunks = {r.qid: chunk_text(r.reference, cfg["CHUNK_WORDS"], cfg["CHUNK_OVERLAP"])
                   for r in questions.itertuples()}
    out = []
    for g in gens.itertuples():
        ref = q.loc[g.qid, "reference"]
        s, c, n_sent = nli.scores(g.answer, gold_chunks[g.qid])
        psg = g.passages if isinstance(g.passages, list) else None
        faith = nli.scores(g.answer, [p["text"] for p in psg])[0] if psg else np.nan
        cids = cited_ids(g.answer) if psg else []
        row = {"qid": g.qid, "model_key": g.model_key, "condition": g.condition,
               "source": q.loc[g.qid, "source"], "qtype": q.loc[g.qid, "qtype"],
               "answer": g.answer, "n_sentences": n_sent,
               "support_rate": s, "contradiction_rate": c, "faithfulness": faith,
               "semantic_sim": sim_fn(g.answer, ref), "rougeL": rouge_fn(ref, g.answer),
               "abstained": bool(ABSTAIN_PAT.search(g.answer)),
               "cited": (len(cids) > 0) if psg else np.nan,
               "cited_ids": json.dumps(cids),
               "hit_truncated": g.hit_truncated}
        for k in cfg["HIT_AT_K_REPORTED"]:
            row[f"hit_answer@{k}"] = hits[g.qid][f"hit_answer@{k}"]
            row[f"hit_page@{k}"] = hits[g.qid][f"hit_page@{k}"]
        out.append(row)
    return pd.DataFrame(out)


def main():
    cfg = load_config()
    from rouge_score import rouge_scorer
    from sentence_transformers import SentenceTransformer
    qpath = sorted(DATA.glob("questions_frozen_*.csv"))[-1]
    questions = pd.read_csv(qpath)
    with open(OUT / "retrieval.jsonl") as f:
        retrieval = [json.loads(l) for l in f]
    gens = load_generations()

    emb = SentenceTransformer(cfg["EVAL_EMBED"])
    cache = {}

    def sim(a, b):
        for t in (a, b):
            if t not in cache:
                cache[t] = emb.encode([t], normalize_embeddings=True)[0]
        return float(np.dot(cache[a], cache[b]))

    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    nli = NLIScorer(cfg["NLI_MODEL"], thr=cfg["NLI_THRESHOLD"])
    df = score(gens, questions, retrieval, cfg, nli, sim,
               lambda ref, ans: rs.score(ref, ans)["rougeL"].fmeasure)
    df.to_csv(OUT / "scored.csv", index=False)
    print(df.groupby(["model_key", "condition"])[
        ["support_rate", "contradiction_rate", "faithfulness", "semantic_sim", "rougeL",
         "abstained", "cited"]].mean().round(3))


if __name__ == "__main__":
    main()
