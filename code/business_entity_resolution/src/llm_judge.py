"""Zero-shot LLM judge for uncertain pairs (Qwen2.5-7B-Instruct, Apache-2.0, 7.6B).

Reads a parquet with columns a, b (the "name | address" texts of the S1
entity and the candidate record) and writes llm = logit(Yes) - logit(No).

  python llm_judge.py in.parquet out.parquet [n_rows]
"""
import sys
import time

import polars as pl
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-7B-Instruct"
SYSTEM = (
    "You are an expert at business entity resolution. Two records come from different databases "
    "and may be noisy: abbreviations, typos, transliteration, dropped or added legal forms "
    "(Ltd, LLC, Pvt, SARL, SAS), generic suffixes (Group, & Sons, Et Fils, Services, France), "
    "missing or partial addresses. They refer to the SAME business only if the distinctive name "
    "matches and nothing contradicts it (a different distinctive name word, a different house "
    "number or street, a conflicting legal form or city). Answer with Yes or No only."
)


def prompt(tok, a, b):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Record A: {a}\nRecord B: {b}\nSame business?"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    df = pl.read_parquet(src)
    if len(sys.argv) > 3:
        df = df.head(int(sys.argv[3]))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32 if dev == "cpu" else torch.float16).to(dev).eval()
    yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    ps = [prompt(tok, a, b) for a, b in zip(df["a"].to_list(), df["b"].to_list())]
    order = sorted(range(len(ps)), key=lambda i: len(ps[i]))
    out = [0.0] * len(ps)
    bs = 16 if dev == "cpu" else 64
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            x = tok([ps[i] for i in idx], return_tensors="pt", padding=True).to(dev)
            logits = model(**x).logits[:, -1, :].float()
            d = (logits[:, yes] - logits[:, no]).cpu().tolist()
            for i, v in zip(idx, d):
                out[i] = v
            if (s // bs) % 10 == 0:
                print(f"[{time.time() - t0:6.0f}s] {s + len(idx)}/{len(ps)}", flush=True)
    df.with_columns(pl.Series("llm", out, dtype=pl.Float32)).write_parquet(dst)
    print("wrote", dst, flush=True)


if __name__ == "__main__":
    main()
