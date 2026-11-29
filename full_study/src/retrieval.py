"""Step 1 of the run: retrieve passages ONCE for every frozen question.

Retrieval is model-independent, so it is done once and both LLMs receive
exactly the same passages. That removes retrieval as a source of difference
between the small and the large model (RQ3).

For each question we save:
  ranked_top10      the top-10 chunks with no exclusion (for hit@1/3/5/10)
  passages_rag      top-k chunks, no exclusion                      (condition: rag)
  passages_removed  top-k chunks after removing every excluded page (condition: source_removed)
  passage_oracle    the full gold answer as a single passage         (condition: oracle)
  hit@k             gold ANSWER in top-k, and gold PAGE in top-k

Usage (Colab/Kaggle, GPU optional):
  python full_study/src/retrieval.py --questions full_study/data/questions_frozen_2026-11-28.csv
Output: full_study/outputs/retrieval.jsonl
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import DATA, OUT, chunk_text, load_config


def build_chunks(corpus: pd.DataFrame, size: int, overlap: int) -> pd.DataFrame:
    rows = []
    for r in corpus[corpus.in_index].itertuples():
        for j, ch in enumerate(chunk_text(r.answer, size, overlap)):
            rows.append({"chunk_id": len(rows), "answer_id": r.answer_id,
                         "page_id": r.page_id, "chunk_no": j, "text": ch})
    return pd.DataFrame(rows)


class Retriever:
    def __init__(self, chunks: pd.DataFrame, embedder, query_prefix: str = ""):
        import faiss
        self.chunks = chunks.reset_index(drop=True)
        self.embedder = embedder
        self.prefix = query_prefix
        emb = embedder.encode(self.chunks.text.tolist(), batch_size=256,
                              normalize_embeddings=True, show_progress_bar=True)
        emb = np.asarray(emb, dtype="float32")
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def search(self, question: str, depth: int):
        q = self.embedder.encode([self.prefix + question], normalize_embeddings=True)
        scores, idx = self.index.search(np.asarray(q, dtype="float32"), depth)
        out = []
        for s, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            row = self.chunks.iloc[i]
            out.append({"chunk_id": int(row.chunk_id), "answer_id": row.answer_id,
                        "page_id": row.page_id, "score": float(s), "text": row.text})
        return out

    def top_k(self, question: str, k: int, exclude_pages=frozenset()):
        depth = k * 20
        while True:
            hits = [h for h in self.search(question, depth) if h["page_id"] not in exclude_pages]
            if len(hits) >= k or depth >= self.index.ntotal:
                return hits[:k]
            depth = min(depth * 4, self.index.ntotal)


def hit_at(ranked, gold, key, k):
    return any(h[key] == gold for h in ranked[:k])


def run(questions: pd.DataFrame, retriever: Retriever, cfg: dict):
    k = cfg["TOP_K"]
    out = []
    for q in questions.itertuples():
        excl = frozenset(json.loads(q.exclude_pages_source_removed))
        ranked = retriever.search(q.question, max(cfg["HIT_AT_K_REPORTED"]))
        removed = retriever.top_k(q.question, k, exclude_pages=excl)
        assert not any(p["page_id"] in excl for p in removed)
        rec = {
            "qid": q.qid,
            "gold_answer_id": q.gold_answer_id,
            "gold_page_id": q.gold_page_id,
            "ranked_top10": [{kk: h[kk] for kk in ("chunk_id", "answer_id", "page_id", "score")}
                             for h in ranked],
            "passages_rag": ranked[:k],
            "passages_removed": removed,
            "passage_oracle": [{"chunk_id": None, "answer_id": q.gold_answer_id,
                                "page_id": q.gold_page_id, "score": None, "text": q.reference}],
        }
        for kk in cfg["HIT_AT_K_REPORTED"]:
            rec[f"hit_answer@{kk}"] = hit_at(ranked, q.gold_answer_id, "answer_id", kk)
            rec[f"hit_page@{kk}"] = hit_at(ranked, q.gold_page_id, "page_id", kk)
        out.append(rec)
    return out


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    corpus = pd.read_csv(DATA / "corpus.csv")
    questions = pd.read_csv(args.questions)
    chunks = build_chunks(corpus, cfg["CHUNK_WORDS"], cfg["CHUNK_OVERLAP"])
    print(f"{corpus.in_index.sum()} indexed answers -> {len(chunks)} chunks")
    embedder = SentenceTransformer(cfg["EMBED_MODEL"], device=args.device)
    retriever = Retriever(chunks, embedder, cfg["QUERY_PREFIX"])
    recs = run(questions, retriever, cfg)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "retrieval.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    for kk in cfg["HIT_AT_K_REPORTED"]:
        print(f"hit@{kk}: answer {np.mean([r[f'hit_answer@{kk}'] for r in recs]):.1%}"
              f" | page {np.mean([r[f'hit_page@{kk}'] for r in recs]):.1%}")


if __name__ == "__main__":
    main()
