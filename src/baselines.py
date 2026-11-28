"""python -m src.baselines"""
from math import sqrt

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from .config import LENGTH_THRESHOLD, N_FOLDS, REPORTS, SEEDS
from .data import load_raw
from .splits import load_benchmark

MODELS = {
    "NaiveBayes": MultinomialNB(),
    "SVM": LinearSVC(class_weight="balanced"),
    "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                           random_state=0, n_jobs=-1),
}
# اسم الحالة: (العمود، عدد الحروف المقصوصة)
CONDITIONS = {
    "norm_full": ("norm", None),
    "raw_full": ("text", None),
    "norm_cut150": ("norm", 150),
    "norm_cut70": ("norm", 70),
    "norm_cut30": ("norm", 30),
}


def _vectorizer():
    return TfidfVectorizer(min_df=2, sublinear_tf=True)


def _score(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def _metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="binary", pos_label=1, zero_division=0)
    return dict(acc=accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro", zero_division=0),
                phish_p=p, phish_r=r, phish_f1=f,
                auc=roc_auc_score(y, score),
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def _fit_eval(name, tr_text, y_tr, te_text):
    vec = _vectorizer()
    Xtr, Xte = vec.fit_transform(tr_text), vec.transform(te_text)
    m = clone(MODELS[name]).fit(Xtr, y_tr)
    return m.predict(Xte), _score(m, Xte)


def _text(df, col, cut):
    s = df[col]
    return s.str[:cut] if cut else s


def fit_length_threshold(lengths, y):
    best_t, best_f = 0, -1.0
    for t in range(0, 1001, 5):
        f = f1_score(y, (lengths > t).astype(int), average="macro", zero_division=0)
        if f > best_f:
            best_t, best_f = t, f
    return best_t


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def run_benchmark(df):
    rows = []
    for seed in SEEDS:
        fold = df[f"fold_s{seed}"]
        tr, te = df[fold != 0], df[fold == 0]
        y_tr, y_te = tr["y"].to_numpy(), te["y"].to_numpy()

        # مرجع: طول النص فقط (الـ threshold من train بس)
        t = fit_length_threshold(tr["char_len"].to_numpy(), y_tr)
        pred = (te["char_len"].to_numpy() > t).astype(int)
        rows.append({"seed": seed, "condition": "length_only", "model": "LengthRule",
                     **_metrics(y_te, pred, te["char_len"].to_numpy())})

        for cname, (col, cut) in CONDITIONS.items():
            trt, tet = _text(tr, col, cut), _text(te, col, cut)
            for name in MODELS:
                pred, score = _fit_eval(name, trt, y_tr, tet)
                rows.append({"seed": seed, "condition": cname, "model": name,
                             **_metrics(y_te, pred, score)})
    return pd.DataFrame(rows)


def summarize(res):
    cols = ["acc", "macro_f1", "phish_p", "phish_r", "phish_f1", "auc", "FP", "FN"]
    g = res.groupby(["condition", "model"])[cols]
    return g.mean().round(3).astype(str) + " ± " + g.std(ddof=1).round(3).astype(str)


def counterexamples(df, seed=0):
    """أداء out-of-fold على الأمثلة اللي قاعدة الطول بتغلط فيها."""
    y = df["y"].to_numpy()
    rule_wrong = ((df["char_len"] > LENGTH_THRESHOLD).astype(int).to_numpy() != y)
    fold = df[f"fold_s{seed}"].to_numpy()
    out = []
    for name in MODELS:
        oof = np.full(len(df), -1)
        for k in range(N_FOLDS):
            tr, te = df[fold != k], df[fold == k]
            pred, _ = _fit_eval(name, tr["norm"], tr["y"].to_numpy(), te["norm"])
            oof[fold == k] = pred
        ok = oof == y
        n_w, k_w = int(rule_wrong.sum()), int(ok[rule_wrong].sum())
        lo, hi = wilson(k_w, n_w)
        out.append(dict(model=name, n_counterexamples=n_w, correct=k_w,
                        acc=round(k_w / n_w, 3) if n_w else None,
                        ci95=f"[{lo:.2f}, {hi:.2f}]",
                        acc_on_rest=round(float(ok[~rule_wrong].mean()), 3)))
    return pd.DataFrame(out)


def paper_style(models=("SVM", "LogReg")):
    """نفس إعداد Kanaan: داتا خام بالتكرار + تقسيم عشوائي."""
    raw = load_raw()
    rows = []
    for seed in SEEDS:
        tr, te = train_test_split(raw, test_size=0.2, random_state=seed,
                                  stratify=raw["y"])
        leaked = float(te["norm"].isin(set(tr["norm"])).mean())
        for name in models:
            pred, _ = _fit_eval(name, tr["norm"], tr["y"].to_numpy(), te["norm"])
            rows.append(dict(seed=seed, model=name, leaked_frac=leaked,
                             macro_f1=f1_score(te["y"], pred, average="macro")))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    REPORTS.mkdir(parents=True, exist_ok=True)

    df = load_benchmark()
    res = run_benchmark(df)
    res.to_csv(REPORTS / "baselines_raw.csv", index=False, encoding="utf-8-sig")
    print("=== Benchmark (group-aware split، mean ± SD على", len(SEEDS), "seeds) ===")
    print(summarize(res).to_string())

    print("\n=== الأمثلة اللي قاعدة الطول بتغلط فيها (out-of-fold) ===")
    print(counterexamples(df).to_string(index=False))

    print("\n=== إعداد الورقة (خام + تكرار + تقسيم عشوائي) ===")
    ps = paper_style()
    print(ps.groupby("model")[["macro_f1", "leaked_frac"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()