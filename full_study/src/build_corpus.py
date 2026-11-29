"""Build the knowledge base and question pool from the ORIGINAL MedQuAD XML.

Why not the Hugging Face copy used in the pilot?
  The HF copy (keivalya/MedQuad-MedicalQnADataset) has the same 16,407 answered
  pairs but drops the metadata the full study needs: the source website
  (needed for stratified sampling), the page each answer came from (needed for
  a leak-free source-removed condition), and a traceable licence.

Usage:
  python full_study/src/build_corpus.py --medquad /path/to/MedQuAD
Outputs (full_study/data/):
  corpus.csv           one row per answered QA pair (the knowledge base)
  corpus_manifest.json counts, MedQuAD commit, SHA-256 of corpus.csv
"""
import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from common import DATA, corpus_content_sha256, load_config, normalise, sha256_file


def parse_subset(folder: Path):
    short = folder.name.split("_", 1)[0]               # "3" for 3_GHR_QA
    rows = []
    for f in sorted(folder.glob("*.xml")):
        root = ET.parse(f).getroot()
        # File name, not the XML id attribute: a few CancerGov files reuse the same id.
        page_id = f"{short}-{f.stem}"
        for qa in root.iter("QAPair"):
            q, a = qa.find("Question"), qa.find("Answer")
            ans = " ".join((a.text or "").split()) if a is not None else ""
            if not ans:
                continue
            rows.append({
                "answer_id": f"{page_id}-{qa.get('pid')}",
                "medquad_qid": q.get("qid"),
                "page_id": page_id,
                "source": root.get("source"),
                "subset": folder.name,
                "url": root.get("url"),
                "focus": (root.findtext("Focus") or "").strip(),
                "qtype": q.get("qtype"),
                "question": " ".join((q.text or "").split()),
                "answer": ans,
            })
    return rows


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--medquad", required=True)
    args = ap.parse_args()
    mq = Path(args.medquad)

    try:
        commit = subprocess.check_output(["git", "-C", str(mq), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    if commit != cfg["MEDQUAD_COMMIT"]:
        print(f"WARNING: MedQuAD commit {commit} differs from frozen {cfg['MEDQUAD_COMMIT']}")

    rows = []
    for sub in cfg["MEDQUAD_SUBSETS"]:
        rows += parse_subset(mq / sub)
    df = pd.DataFrame(rows)
    assert df.answer_id.is_unique, "answer_id must be unique"
    df["n_words"] = df.answer.str.split().str.len()
    df["answer_norm"] = df.answer.map(normalise)

    # Exact-duplicate answers: keep the first copy in the index (as the pilot did),
    # but remember every page that carries the same text so source removal can drop all of them.
    dup_pages = df.groupby("answer_norm")["page_id"].apply(lambda s: sorted(set(s))).to_dict()
    df["pages_with_same_text"] = df.answer_norm.map(lambda t: json.dumps(dup_pages[t]))
    df["in_index"] = ~df.duplicated(subset="answer_norm", keep="first")

    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / "corpus.csv"
    df.drop(columns=["answer_norm"]).to_csv(out, index=False)

    manifest = {
        "medquad_commit": commit,
        "answered_pairs": int(len(df)),
        "unique_answers_indexed": int(df.in_index.sum()),
        "pages": int(df.page_id.nunique()),
        "by_source": df.source.value_counts().to_dict(),
        "corpus_sha256": sha256_file(out),
        "corpus_content_sha256": corpus_content_sha256(df),
    }
    with open(DATA / "corpus_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
