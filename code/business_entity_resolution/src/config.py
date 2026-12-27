"""Paths shared by every pipeline stage.

WORK holds all intermediate data (preprocessed parquet, candidates, features,
caches); it lives outside the repo because it is tens of GB. Override it with
the ER_WORK environment variable (e.g. ER_WORK=/data/work on a Linux box).
Dataset, models and output locations are resolved relative to the repository
root (<root>/code/business_entity_resolution/src/config.py -> <root>).
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
WORK = os.environ.get("ER_WORK", "D:/ml_amazon_work").replace("\\", "/")

DATASET = f"{ROOT}/dataset"
GT = f"{DATASET}/train/train_ground_truth.tsv"
MODELS = f"{ROOT}/models"
OUTPUT = f"{ROOT}/output"

PP = f"{WORK}/pp"
CANDS = f"{WORK}/tfidf_cands"
FEATS = f"{WORK}/feats"
TMP = f"{WORK}/tfidf_tmp"
