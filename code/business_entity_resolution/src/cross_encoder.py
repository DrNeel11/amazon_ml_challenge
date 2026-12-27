"""Multilingual transformer cross-encoder score (Ditto-style) as a pair feature.

The hand-built similarity features are tuned on India/US text and break on
France (generic suffixes like "Et Fils"/"Groupe", "Cie"~"Compagnie",
accents). A pretrained multilingual language model fine-tuned on
"name | address" pairs learns the corruption patterns from India/US and
carries its knowledge of French text to the unseen country.

Leakage control: the cross-encoder is fine-tuned only on the stage-2 rows of
train entities in CE_FOLD 0; stage 2 is then trained on CE_FOLD 1 entities,
for which the score is out-of-sample (validation and test are never seen).

  python cross_encoder.py train        # fine-tune -> <WORK>/ce_model/
  python cross_encoder.py score_pool   # train+val stage-2 rows -> ce_pool.parquet
  python cross_encoder.py score_test   # test_scored.parquet pairs -> ce_test.parquet
"""
import os
import sys
import time

import numpy as np
import polars as pl
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import PP, WORK

# CE_BASE / CE_NAME select the pretrained model and output names (both
# candidates are MIT / Apache-2.0 licensed, well under the 8B-parameter cap).
BASE = os.environ.get("CE_BASE", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
NAME = os.environ.get("CE_NAME", "ce")
OUT = f"{WORK}/{NAME}_model"
LR = float(os.environ.get("CE_LR", "3e-5"))
MAX_LEN = 96
TRAIN_ROWS = int(os.environ.get("CE_ROWS", "1600000"))
BATCH = 256
INFER_BATCH = 2048
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def ce_fold(ids):
    return (ids.hash(seed=123) % 2).to_numpy()


# France: S1 addresses carry the region, ~26% of copies the departement instead
# (see fr_patch.py). With CE_FR_STRIP=1 both are removed from the raw address
# the cross-encoder reads, for France rows only.
_AREAS = r"(hauts-de-france|nouvelle-aquitaine|pays de la loire|pas-de-calais|loire-atlantique|gironde|nord)"


def _address(expr_country):
    a = pl.col("business_address").fill_null("")
    if os.environ.get("CE_FR_STRIP") != "1":
        return a
    fixed = (a.str.replace_all(r"(?i),\s*" + _AREAS + r"\s*,", ",")
              .str.replace(r"(?i)^\s*" + _AREAS + r"\s*,\s*", "")
              .str.replace(r"(?i),\s*" + _AREAS + r"\s*$", "")
              .str.strip_chars(" ,"))
    return pl.when(expr_country == "France").then(fixed).otherwise(a)


def texts(split_list):
    return pl.concat([
        pl.scan_parquet(f"{PP}/{sp}_{s}/*.parquet").select(
            "entity_id",
            pl.concat_str([pl.col("business_name").fill_null(""), _address(pl.col("country"))],
                          separator=" | ").alias("txt"))
        for sp in split_list for s in ("s1", "s2", "s3")
    ]).collect()


def attach_text(pairs, txt):
    return (pairs.join(txt.rename({"entity_id": "source1_entity_id", "txt": "a"}), on="source1_entity_id", how="left", maintain_order="left")
                 .join(txt.rename({"txt": "b"}), on="entity_id", how="left", maintain_order="left")
                 .with_columns(pl.col("a").fill_null(""), pl.col("b").fill_null("")))


def cmd_train():
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).cuda()
    tr = pl.read_parquet(f"{WORK}/stage2_train.parquet", columns=["source1_entity_id", "entity_id", "is_match", "p1"])
    # CE_TRAIN_FOLD=1 trains the cross-fitted twin model on the other half
    tr = tr.filter(pl.Series(ce_fold(tr["source1_entity_id"]) == int(os.environ.get("CE_TRAIN_FOLD", "0"))))
    pos, neg = tr.filter(pl.col("is_match") == 1), tr.filter(pl.col("is_match") == 0)
    n_pos = min(pos.height, TRAIN_ROWS // 2)
    # negatives: hard ones (high stage-1 score) first — that is where the decision is made
    neg = neg.sort("p1", descending=True).head(TRAIN_ROWS - n_pos)
    d = pl.concat([pos.sample(n_pos, seed=1), neg]).sample(fraction=1.0, shuffle=True, seed=2)
    d = attach_text(d, texts(["train"]))
    log(f"train pairs {d.height} (positives {n_pos})")
    a, b, y = d["a"].to_list(), d["b"].to_list(), torch.tensor(d["is_match"].to_numpy(), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = (len(a) + BATCH - 1) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    model.train()
    for i in range(steps):
        sl = slice(i * BATCH, (i + 1) * BATCH)
        x = tok(a[sl], b[sl], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(**x).logits.squeeze(-1)
        loss = binary_cross_entropy_with_logits(logit.float(), y[sl].cuda())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if i % 500 == 0:
            log(f"step {i}/{steps} loss {loss.item():.4f}")
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    log("saved", OUT)


_TOK = None


def _tok_chunk(args):
    """Worker: tokenize one chunk of text pairs to fixed-width int32 arrays."""
    global _TOK
    if _TOK is None:
        _TOK = AutoTokenizer.from_pretrained(OUT)
    a, b = args
    x = _TOK(a, b, truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="np")
    return x["input_ids"].astype(np.int32), x["attention_mask"].astype(np.int8)


def score(pairs, txt):
    """Tokenization is the bottleneck on one core, so it runs across a
    process pool; pairs are then sorted by length so each GPU batch is
    trimmed to its own longest pair instead of padding everything to MAX_LEN."""
    from multiprocessing import Pool
    model = AutoModelForSequenceClassification.from_pretrained(OUT).cuda().half().eval()
    d = attach_text(pairs.select("source1_entity_id", "entity_id"), txt)
    a, b = d["a"].to_list(), d["b"].to_list()
    step = 50_000
    with Pool(24) as pool:
        parts = pool.map(_tok_chunk, [(a[i:i + step], b[i:i + step]) for i in range(0, len(a), step)])
    ids = np.concatenate([p[0] for p in parts]); mask = np.concatenate([p[1] for p in parts])
    del parts
    log(f"tokenized {len(a)} pairs")
    lens = mask.sum(axis=1)
    order = np.argsort(lens, kind="stable")
    out = np.empty(len(a), dtype=np.float32)
    bs = 4096
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            w = int(lens[idx].max())
            x_ids = torch.from_numpy(ids[idx, :w].astype(np.int64)).cuda(non_blocking=True)
            x_mask = torch.from_numpy(mask[idx, :w].astype(np.int64)).cuda(non_blocking=True)
            out[idx] = model(input_ids=x_ids, attention_mask=x_mask).logits.squeeze(-1).float().cpu().numpy()
            if (s // bs) % 500 == 0:
                log(f"scored {s}/{len(order)}")
    return d.select("source1_entity_id", "entity_id").with_columns(pl.Series("ce", out))


def cmd_score_pool():
    cols = ["source1_entity_id", "entity_id"]
    tr = pl.read_parquet(f"{WORK}/stage2_train.parquet", columns=cols)
    skip = os.environ.get("CE_SKIP_FOLD")  # the fold this model was trained on (in-sample, not needed)
    if skip is not None:
        tr = tr.filter(pl.Series(ce_fold(tr["source1_entity_id"]) != int(skip)))
    pairs = pl.concat([tr, pl.read_parquet(f"{WORK}/stage2_val.parquet", columns=cols)])
    score(pairs, texts(["train"])).write_parquet(f"{WORK}/{NAME}_pool.parquet")
    log("wrote ce_pool")


def cmd_score_test():
    pairs = pl.read_parquet(sys.argv[2] if len(sys.argv) > 2 else f"{WORK}/test_scored.parquet", columns=["source1_entity_id", "entity_id"])
    score(pairs, texts(["test"])).write_parquet(f"{WORK}/{NAME}_test{os.environ.get('CE_OUT_TAG', '')}.parquet")
    log("wrote ce_test")


if __name__ == "__main__":
    {"train": cmd_train, "score_pool": cmd_score_pool, "score_test": cmd_score_test}[sys.argv[1]]()
