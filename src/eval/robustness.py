"""python -m src.eval.robustness

Stress-tests raw vs. normalized vs. char_3_5 models against Arabic obfuscation
(diacritics, tatweel, letter variants, Unicode homoglyphs, combined, Arabizi)
across all 5 seeds. الهجمات نفسها في src/eval/attacks.py.

pipelines:
  raw_*     بدون تنظيف
  norm_*    الـ normalizer القديم (src.data.normalize_ar)
  strong_*  الـ normalizer الجديد (src.preprocess.normalize_arabic)
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.svm import LinearSVC

from ..config import REPORTS, SEEDS
from ..data import normalize_ar
from ..preprocess import normalize_arabic
from ..splits import load_benchmark
from .attacks import ATTACKS, stable_seed

MODELS = {
    "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "SVM": LinearSVC(class_weight="balanced"),
}

_WORD = {"min_df": 2, "sublinear_tf": True}
_CHAR = {"analyzer": "char_wb", "ngram_range": (3, 5), "min_df": 3, "sublinear_tf": True}

# اسم الـ pipeline -> (دالة التنظيف أو None, إعدادات TF-IDF)
PIPELINES = {
    "raw_word": (None, _WORD),
    "norm_word": (normalize_ar, _WORD),
    "norm_char3_5": (normalize_ar, _CHAR),
    "strong_word": (normalize_arabic, _WORD),
    "strong_char3_5": (normalize_arabic, _CHAR),
}


def _prep(texts, fn):
    return [fn(t) for t in texts] if fn else list(texts)


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = load_benchmark()
    rows = []

    for seed in SEEDS:
        fold = df[f"fold_s{seed}"]
        tr, te = df[fold != 0], df[fold == 0]
        y_tr, y_te = tr["y"].to_numpy(), te["y"].to_numpy()

        # Train every pipeline on the clean training split
        trained = {}
        for pname, (fn, vcfg) in PIPELINES.items():
            vec = TfidfVectorizer(**vcfg)
            Xtr = vec.fit_transform(_prep(tr["text"], fn))
            for mname, base in MODELS.items():
                trained[(pname, mname)] = (fn, vec, clone(base).fit(Xtr, y_tr))

        # Attack the test texts (same attacked texts for every pipeline)
        te_raw = te["text"].tolist()
        for atk_name, atk_fn in ATTACKS.items():
            rng = np.random.default_rng(stable_seed(seed, atk_name))
            attacked = [atk_fn(t, rng) for t in te_raw]

            for (pname, mname), (fn, vec, clf) in trained.items():
                pred = clf.predict(vec.transform(_prep(attacked, fn)))
                _, r, f1p, _ = precision_recall_fscore_support(
                    y_te, pred, average="binary", pos_label=1, zero_division=0
                )
                rows.append(
                    {
                        "seed": seed,
                        "pipeline": pname,
                        "model": mname,
                        "attack": atk_name,
                        "acc": accuracy_score(y_te, pred),
                        "macro_f1": f1_score(y_te, pred, average="macro", zero_division=0),
                        "phish_r": r,
                        "phish_f1": f1p,
                    }
                )

    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "robustness_results.csv", index=False, encoding="utf-8-sig")

    order = list(ATTACKS)
    mean = res.groupby(["pipeline", "model", "attack"])[["macro_f1", "phish_r"]].mean()
    print("=== Robustness Test (5-seed mean Macro-F1 & Phishing Recall) ===")
    print(mean.unstack("attack").reindex(columns=order, level=1).round(3).to_string())

    f1 = mean["macro_f1"].unstack("attack")[order]
    print("\n=== Macro-F1 change vs. clean (negative = model got fooled) ===")
    print(f1.sub(f1["clean"], axis=0).drop(columns="clean").round(3).to_string())


if __name__ == "__main__":
    main()
