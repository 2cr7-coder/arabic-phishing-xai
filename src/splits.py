"""python -m src.splits  ->  configs/split_manifest.csv (+ .meta.json)"""
import hashlib
import json

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from .config import (MANIFEST, MANIFEST_META, N_FOLDS, NEAR_DUP_THRESHOLD,
                     RAW_CSV, SEEDS)
from .data import load_raw


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def near_dup_groups(texts, threshold):
    sim = process.cdist(texts, texts, scorer=fuzz.ratio,
                        dtype=np.float32, workers=-1)
    near = sim >= threshold
    np.fill_diagonal(near, False)
    _, gid = connected_components(csr_matrix(near), directed=False)
    return near, gid


def build_manifest():
    raw = load_raw()
    n_raw = len(raw)
    exact_dups_raw = int(raw.duplicated("norm").sum())

    # 1) نصوص بتسميتين مختلفتين: نشيلها كلها (مش نختار واحدة)
    nun = raw.groupby("norm")["y"].nunique()
    conflict_norms = set(nun[nun > 1].index)
    conflict_rows = int(raw["norm"].isin(conflict_norms).sum())
    kept = raw[~raw["norm"].isin(conflict_norms)]

    # 2) تكرار تام: نحتفظ بأول نسخة
    u = kept.drop_duplicates("norm", keep="first").reset_index(drop=True)

    # 3) شبه التكرار -> مجموعات
    near, gid = near_dup_groups(u["norm"].tolist(), NEAR_DUP_THRESHOLD)
    u["group_id"] = gid
    y = u["y"].to_numpy()
    r, c = np.where(np.triu(near))
    cross_label_pairs = int((y[r] != y[c]).sum())
    sizes = pd.Series(gid).value_counts()

    # 4) folds لكل seed (group-aware + stratified)
    for seed in SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        fold = np.full(len(u), -1)
        for k, (_, te) in enumerate(sgkf.split(u, y, gid)):
            fold[te] = k
        u[f"fold_s{seed}"] = fold

        te_idx, tr_idx = np.where(fold == 0)[0], np.where(fold != 0)[0]
        assert not near[np.ix_(te_idx, tr_idx)].any(), "تسريب شبه تكرار!"
        assert not set(gid[te_idx]) & set(gid[tr_idx]), "مجموعة في الطرفين!"

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    cols = ["raw_id", "group_id", "y", "char_len"] + [f"fold_s{s}" for s in SEEDS]
    u[cols].to_csv(MANIFEST, index=False)

    meta = {
        "raw_sha256": sha256_of(RAW_CSV),
        "n_raw": n_raw,
        "exact_duplicates_raw": exact_dups_raw,
        "conflict_texts": len(conflict_norms),
        "conflict_rows_dropped": conflict_rows,
        "n_final": len(u),
        "phishing": int(y.sum()),
        "legit": int((y == 0).sum()),
        "near_dup_threshold": NEAR_DUP_THRESHOLD,
        "n_groups": int(len(sizes)),
        "max_group_size": int(sizes.max()),
        "near_pairs": int(len(r)),
        "near_pairs_cross_label": cross_label_pairs,
        "seeds": SEEDS,
        "n_folds": N_FOLDS,
    }
    MANIFEST_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return u


def load_benchmark() -> pd.DataFrame:
    """الدالة الوحيدة اللي كل الفريق يستخدمها لقراءة الداتا المقسّمة."""
    meta = json.loads(MANIFEST_META.read_text(encoding="utf-8"))
    if meta["raw_sha256"] != sha256_of(RAW_CSV):
        raise RuntimeError("ملف الداتا اتغيّر. أعد بناء الـ manifest.")
    man = pd.read_csv(MANIFEST).drop(columns=["y", "char_len"])
    return man.merge(load_raw(), on="raw_id", how="left", validate="one_to_one")


if __name__ == "__main__":
    build_manifest()