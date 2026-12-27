"""Candidate generation: TF-IDF top-K per view, unioned, with per-view cosines.

For each (split, country, other-source) this writes one parquet of candidate
pairs with the cosine similarity of every view (name / addr / all / cross)
computed for *every* pair in the union — not just the views that retrieved
it — so the classifier sees a complete, comparable score vector per pair.

Top-K per view (see tfidf_blocking.py for what each view contains):
    name 5, addr 10, all 20, cross 10
measured on 20k-entity train samples at 98.3% (India S2), 98.0% (US S3),
96.3% (India S3) true-match recall at ~33 candidates per entity per source.

The S1 x S2 sparse products are the slow part and scipy's sparse matmul is
single-threaded, so the top-K step fans out across worker processes, each
loading the (transposed) candidate-side matrix from disk once. Vocabularies
and S1-side matrices are built once per (split, country) and reused for both
S2 and S3.

Train only uses a hash-sampled subset of S1 entities (TRAIN_S1_FRACTION):
the classifier doesn't need every train entity, and candidate generation is
the most expensive stage. The IDF statistics and the S2/S3 side always use
the full corpus.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import polars as pl
import scipy.sparse as sp

from tfidf_blocking import VIEWS, build_vocab, build_matrix, topk_neighbors

from config import CANDS as OUT, PP, TMP
MAX_DF = 5000
TOPK = {"name": 10, "addr": 10, "all": 20, "cross": 10}
# Reverse direction: each S2/S3 record also nominates its top-K S1 entities.
# In dense areas (one building, many businesses; common names) a corrupted
# true copy falls outside its entity's top-K, but the entity is usually near
# the top of the *record's* list: reverse top-5 over these views recovered
# ~51% of forward-blocking misses on train (India S3, US S2). The address
# view alone recovered little and is skipped.
TOPK_REV = {"name": 5, "all": 5, "cross": 5}
# ER_WIDE=1: roughly double every list (for a large-memory machine). The
# final candidate file is written after the stage-1 filter, so wider
# retrieval here does not enlarge the submitted candidate set.
if os.environ.get("ER_WIDE") == "1":
    TOPK = {"name": 20, "addr": 20, "all": 40, "cross": 20}
    TOPK_REV = {"name": 10, "addr": 5, "all": 10, "cross": 10}
TRAIN_S1_FRACTION = 1.0
N_WORKERS = int(os.environ.get("ER_WORKERS", "8"))
ROWS_PER_TASK = 20000

def split_countries(split):
    """Countries present in a split's Source-1 file, read from the data:
    country is an open set of labels (test adds France), never hard-coded."""
    return sorted(pl.scan_parquet(f"{PP}/{split}_s1/*.parquet").select(pl.col("country").unique()).collect()["country"].drop_nulls())

_A = None
_BT = None


def _init_worker(a_path, bt_path):
    global _A, _BT
    _A = sp.load_npz(a_path).tocsr()
    _BT = sp.load_npz(bt_path).tocsr()


def _topk_task(args):
    start, stop, k = args
    rs, cs = [], []
    for r, c, _ in topk_neighbors(_A[start:stop], _BT, k):
        rs.append(r + start)
        cs.append(c)
    if not rs:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    return np.concatenate(rs), np.concatenate(cs)


def parallel_topk(A, BT, k, tag):
    os.makedirs(TMP, exist_ok=True)
    a_path = f"{TMP}/{tag}_A.npz"
    bt_path = f"{TMP}/{tag}_BT.npz"
    sp.save_npz(a_path, A, compressed=False)
    sp.save_npz(bt_path, BT, compressed=False)
    tasks = [(s, min(s + ROWS_PER_TASK, A.shape[0]), k) for s in range(0, A.shape[0], ROWS_PER_TASK)]
    with Pool(N_WORKERS, initializer=_init_worker, initargs=(a_path, bt_path)) as pool:
        parts = pool.map(_topk_task, tasks)
    os.remove(a_path)
    os.remove(bt_path)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def pair_cosine(A, B, rows, cols, chunk=2_000_000):
    out = np.empty(len(rows), dtype=np.float32)
    for s in range(0, len(rows), chunk):
        r, c = rows[s : s + chunk], cols[s : s + chunk]
        out[s : s + chunk] = np.asarray(A[r].multiply(B[c]).sum(axis=1)).ravel()
    return out


def s1_rows(split, country):
    lf = pl.scan_parquet(f"{PP}/{split}_s1/*.parquet").filter(pl.col("country") == country)
    if split == "train":
        lf = lf.filter(pl.col("entity_id").hash(seed=11) % 1000 < int(TRAIN_S1_FRACTION * 1000))
    return lf


def run_country(split, country):
    corpus = [
        pl.scan_parquet(f"{PP}/{split}_{s}/*.parquet").filter(pl.col("country") == country)
        for s in ("s1", "s2", "s3")
    ]
    s1 = s1_rows(split, country)
    vocabs, A = {}, {}
    ids1 = None
    for v, view in VIEWS.items():
        t = time.time()
        vocabs[v] = build_vocab(view, corpus, MAX_DF)
        ids1, A[v] = build_matrix(view, s1, *vocabs[v])
        print(f"[{split}/{country}] view={v} vocab={vocabs[v][0].height} A={A[v].shape} ({time.time()-t:.0f}s)", flush=True)

    os.makedirs(OUT, exist_ok=True)
    for src_i, src in enumerate(("s2", "s3")):
        other = corpus[src_i + 1]
        B, rows_l, cols_l = {}, [], []
        for v, view in VIEWS.items():
            t = time.time()
            ids2, B[v] = build_matrix(view, other, *vocabs[v])
            r, c = parallel_topk(A[v], B[v].T.tocsr(), TOPK[v], f"{split}_{country}_{src}_{v}")
            rows_l.append(r)
            cols_l.append(c)
            print(f"[{split}/{country}/{src}] view={v} topk pairs={len(r)} ({time.time()-t:.0f}s)", flush=True)
            if v in TOPK_REV:
                t = time.time()
                rb, ca = parallel_topk(B[v], A[v].T.tocsr(), TOPK_REV[v], f"{split}_{country}_{src}_{v}_rev")
                rows_l.append(ca)
                cols_l.append(rb)
                print(f"[{split}/{country}/{src}] view={v} reverse topk pairs={len(rb)} ({time.time()-t:.0f}s)", flush=True)

        key = np.unique(np.concatenate(rows_l).astype(np.int64) * B["all"].shape[0] + np.concatenate(cols_l))
        rows = (key // B["all"].shape[0]).astype(np.int32)
        cols = (key % B["all"].shape[0]).astype(np.int32)
        cand = pl.DataFrame(
            {
                "source1_entity_id": ids1.gather(rows),
                "entity_id": ids2.gather(cols),
                **{f"cos_{v}": pair_cosine(A[v], B[v], rows, cols) for v in VIEWS},
            }
        )
        path = f"{OUT}/{split}_{country}_{src}.parquet"
        cand.write_parquet(path)
        print(f"[{split}/{country}/{src}] union pairs={cand.height} "
              f"({cand.height / len(ids1):.1f}/S1) -> {path}", flush=True)
        del B


if __name__ == "__main__":
    splits = sys.argv[1:] if len(sys.argv) > 1 else ["train", "test"]
    for split in splits:
        for country in split_countries(split):
            run_country(split, country)
