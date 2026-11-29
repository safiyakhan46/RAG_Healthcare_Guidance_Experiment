"""Step 2 of the run: generate answers for one model, all four conditions.

  closed_book     question only
  rag             question + top-k retrieved passages
  source_removed  question + top-k passages with the gold page (and copies) removed
  oracle          question + the gold passage (upper bound if retrieval were perfect)

Resumable: answers are appended to outputs/generations_<model_key>.jsonl and
any (qid, condition) already there is skipped, so a Colab/Kaggle disconnect
loses at most one batch. Every record stores the full settings, so results can
be recomputed later without re-running the model.

Usage:
  python full_study/src/generate.py --model small
  python full_study/src/generate.py --model large           # 7B in 4-bit
  python full_study/src/generate.py --model large --fallback  # 3B fp16 if 7B will not fit
"""
import argparse
import datetime as dt
import json
import platform

from common import OUT, ROOT, load_config, sha256_file

PROMPTS_PATH = ROOT / "prompts.json"


def load_prompts():
    with open(PROMPTS_PATH) as f:
        return json.load(f)


def build_messages(P, question, passages=None):
    if passages is None:
        return [{"role": "system", "content": P["closed_book_system"]},
                {"role": "user", "content": P["closed_book_user"].format(question=question)}]
    ctx = P["passage_separator"].join(
        P["passage_format"].format(i=i + 1, text=p["text"]) for i, p in enumerate(passages))
    return [{"role": "system", "content": P["rag_system"]},
            {"role": "user", "content": P["rag_user"].format(passages=ctx, question=question)}]


def passages_for(cond, rec):
    return {"closed_book": None, "rag": rec["passages_rag"],
            "source_removed": rec["passages_removed"], "oracle": rec["passage_oracle"]}[cond]


def load_model(spec):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec["id"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"device_map": "auto", "torch_dtype": torch.float16}
    if spec.get("quantization") == "nf4-4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(spec["id"], **kw).eval()
    return tok, model


def make_generator(tok, model, max_new_tokens):
    import torch

    @torch.no_grad()
    def gen(message_lists):
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                   for m in message_lists]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        n_new = (new != tok.pad_token_id).sum(dim=1).tolist()
        texts = [t.strip() for t in tok.batch_decode(new, skip_special_tokens=True)]
        return texts, n_new
    return gen


def run(model_key, spec, retrieval, questions, generator, cfg, out_path, batch_size):
    P = load_prompts()
    prompts_sha = sha256_file(PROMPTS_PATH)
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["qid"], r["condition"]))
    settings = {"model_key": model_key, "model_id": spec["id"], "dtype": spec["dtype"],
                "quantization": spec.get("quantization"), "top_k": cfg["TOP_K"],
                "max_new_tokens": cfg["MAX_NEW_TOKENS"], "temperature": 0, "do_sample": False,
                "chunk_words": cfg["CHUNK_WORDS"], "chunk_overlap": cfg["CHUNK_OVERLAP"],
                "embed_model": cfg["EMBED_MODEL"], "prompts_sha256": prompts_sha,
                "python": platform.python_version()}
    try:
        import torch
        import transformers
        settings.update(torch=torch.__version__, transformers=transformers.__version__,
                        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    except Exception:
        pass

    qmap = {q["qid"]: q for q in questions}
    with open(out_path, "a") as f:
        for cond in cfg["CONDITIONS"]:
            todo = [r for r in retrieval if (r["qid"], cond) not in done]
            for i in range(0, len(todo), batch_size):
                batch = todo[i:i + batch_size]
                msgs = [build_messages(P, qmap[r["qid"]]["question"], passages_for(cond, r))
                        for r in batch]
                texts, n_new = generator(msgs)
                for r, m, a, n in zip(batch, msgs, texts, n_new):
                    psg = passages_for(cond, r)
                    f.write(json.dumps({
                        "qid": r["qid"], "model_key": model_key, "condition": cond,
                        "answer": a, "n_new_tokens": int(n),
                        "hit_truncated": int(n) >= cfg["MAX_NEW_TOKENS"],
                        "passages": psg, "messages": m,
                        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "settings": settings}) + "\n")
                f.flush()
                print(f"{model_key} {cond}: {min(i + batch_size, len(todo))}/{len(todo)}", flush=True)


def main():
    import pandas as pd
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["small", "large"], required=True)
    ap.add_argument("--fallback", action="store_true", help="use the 3B fallback for 'large'")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--batch-size", type=int, default=cfg["BATCH_SIZE"])
    args = ap.parse_args()

    spec = cfg["FALLBACK_LARGE_MODEL"] if (args.model == "large" and args.fallback) \
        else cfg["MODELS"][args.model]
    qpath = args.questions or sorted((ROOT / "data").glob("questions_frozen_*.csv"))[-1]
    questions = pd.read_csv(qpath).to_dict("records")
    with open(OUT / "retrieval.jsonl") as f:
        retrieval = [json.loads(l) for l in f]
    assert [r["qid"] for r in retrieval] == [q["qid"] for q in questions], \
        "retrieval.jsonl does not match the frozen question set"

    tok, model = load_model(spec)
    gen = make_generator(tok, model, cfg["MAX_NEW_TOKENS"])
    run(args.model, spec, retrieval, questions, gen, cfg,
        OUT / f"generations_{args.model}.jsonl", args.batch_size)


if __name__ == "__main__":
    main()
