"""Shared paths, config loading and small text helpers for the full study."""
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # full_study/
DATA = ROOT / "data"
OUT = Path(os.environ.get("STUDY_OUT", ROOT / "outputs"))   # override for tests
CONFIG_PATH = ROOT / "config_full.json"


def load_config():
    with open(CONFIG_PATH) as f:
        return json.load(f)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_ws = re.compile(r"\s+")


def normalise(text):
    """Lower-case, collapse whitespace: used only for duplicate / leakage checks."""
    return _ws.sub(" ", text.lower()).strip()


def shingles(text, n=5):
    w = normalise(re.sub(r"[^\w\s]", " ", text)).split()
    if len(w) < n:
        return {" ".join(w)}
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def chunk_text(text, size, overlap):
    """Identical to the pilot notebook's chunker."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    chunks, step = [], size - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def corpus_content_sha256(df):
    """Hash of (answer_id, page_id, answer) rows, independent of CSV formatting."""
    h = hashlib.sha256()
    for r in df.sort_values("answer_id")[["answer_id", "page_id", "answer"]].itertuples(index=False):
        h.update("\t".join(map(str, r)).encode() + b"\n")
    return h.hexdigest()


def questions_content_sha256(df):
    """Hash of the frozen set's content, independent of CSV formatting."""
    h = hashlib.sha256()
    cols = ["qid", "gold_answer_id", "gold_page_id", "question", "reference",
            "exclude_pages_source_removed"]
    for r in df.sort_values("qid")[cols].itertuples(index=False):
        h.update("\t".join(map(str, r)).encode() + b"\n")
    return h.hexdigest()
