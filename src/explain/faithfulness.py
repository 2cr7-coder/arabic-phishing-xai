"""python -m src.explain.faithfulness_rf

Non-linear RandomForest vs. LogReg Deletion Faithfulness test (stopwords removed)
using SHAP (TreeExplainer / LinearExplainer) + LIME + Random baseline.
"""
import re
from collections import Counter

import numpy as np
import pandas as pd
import shap
from lime.lime_text import LimeTextExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ..config import REPORTS, SEEDS
from ..eval.controls import strip_stopwords
from ..splits import load_benchmark

SEED = SEEDS[0]
KS = [1, 3, 5, 10]
LIME_SAMPLES = 400
N_RANDOM = 5
TOP_N = 5
WORD_RE = re.compile(r"(?u)\b\w+\b")


def delete_words(text: str, words) -> str:
    words = {w.lower() for w in words}
    return WORD_RE.sub(lambda m: "" if m.group().lower() in words else m.group(), text)


def ranked(scores: dict) -> list[str]:
    return [w for w, s in sorted(scores.items(), key=lambda t: -t[1]) if s > 0]


def get_rf_shap(rf, Xte_d: np.ndarray) -> np.ndarray:
    ex = shap.TreeExplainer(rf)
    sv = ex.shap_values(Xte_d, check_additivity=False)
    if isinstance(sv, list):
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    if sv.ndim == 3:
        return sv[:, :, 1]
    return sv


def eval_model_xai(model_name: str, pipe, texts, y_true, Xte_d, sv_matrix):
    vec = pipe.named_steps["tfidfvectorizer"]
    names = vec.get_feature_names_out()
    vocab = set(names)
    Xte = vec.transform(texts)
    P = pipe.predict_proba(texts)
    preds = P.argmax(axis=1)
    acc = float((preds == y_true).mean())
    print(f"\n[{model_name}] test={len(texts)} | pred_phish={int(preds.sum())} | acc={acc:.3f}")

    lime_ex = LimeTextExplainer(class_names=["legit", "phish"], random_state=SEED)
    rows, top_phish, top_legit = [], Counter(), Counter()

    for i, text in enumerate(texts):
        pred = int(preds[i])
        sign = 1.0 if pred == 1 else -1.0
        p0 = float(P[i, pred])
        idx = Xte[i].indices

        shap_scores = {names[j]: float(sv_matrix[i, j] * sign) for j in idx}
        exp = lime_ex.explain_instance(
            text, pipe.predict_proba, labels=(pred,), num_features=12, num_samples=LIME_SAMPLES
        )
        lime_scores = {w.lower(): float(wt) for w, wt in exp.as_list(label=pred)}

        cands = []
        for m, sc in (("shap", shap_scores), ("lime", lime_scores)):
            r = ranked(sc)
            for w in r[:TOP_N]:
                (top_phish if pred == 1 else top_legit)[w] += 1
            for k in KS:
                cands.append((m, k, delete_words(text, r[:k])))

        pool = sorted({w.lower() for w in WORD_RE.findall(text)} & vocab)
        rng = np.random.default_rng(SEED * 100000 + i)
        for k in KS:
            for _ in range(N_RANDOM):
                pick = list(rng.choice(pool, size=min(k, len(pool)), replace=False)) if pool else []
                cands.append(("random", k, delete_words(text, pick)))

        pa = pipe.predict_proba([c[2] for c in cands])[:, pred]
        for (m, k, _), p in zip(cands, pa):
            rows.append(
                dict(model=model_name, idx=i, pred=pred, method=m, k=k, delta=p0 - float(p), flip=float(p < 0.5))
            )
        if (i + 1) % 60 == 0:
            print(f"  ... {i + 1}/{len(texts)}")

    print(f"[{model_name}] Top phishing words (no stopwords): {[w for w, _ in top_phish.most_common(12)]}")
    print(f"[{model_name}] Top legit words (no stopwords):    {[w for w, _ in top_legit.most_common(12)]}")
    return pd.DataFrame(rows)


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = load_benchmark()
    df["clean"] = df["norm"].map(strip_stopwords)
    fold = df[f"fold_s{SEED}"]
    tr, te = df[fold != 0], df[fold == 0].reset_index(drop=True)
    texts, y_te = te["clean"].tolist(), te["y"].to_numpy()

    # 1) Non-linear RandomForest (no stopwords)
    rf_pipe = make_pipeline(
        TfidfVectorizer(min_df=2, sublinear_tf=True),
        RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=-1),
    ).fit(tr["clean"], tr["y"])
    rf_vec = rf_pipe.named_steps["tfidfvectorizer"]
    rf_clf = rf_pipe.named_steps["randomforestclassifier"]
    Xte_rf_d = rf_vec.transform(texts).toarray()
    sv_rf = get_rf_shap(rf_clf, Xte_rf_d)
    res_rf = eval_model_xai("RandomForest_NoStop", rf_pipe, texts, y_te, Xte_rf_d, sv_rf)

    # 2) Linear LogReg (no stopwords) for fair comparison
    lr_pipe = make_pipeline(
        TfidfVectorizer(min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    ).fit(tr["clean"], tr["y"])
    lr_vec = lr_pipe.named_steps["tfidfvectorizer"]
    lr_clf = lr_pipe.named_steps["logisticregression"]
    Xtr_lr_d = lr_vec.transform(tr["clean"]).toarray()
    Xte_lr_d = lr_vec.transform(texts).toarray()
    sv_lr = (Xte_lr_d - Xtr_lr_d.mean(axis=0)) * lr_clf.coef_[0]
    res_lr = eval_model_xai("LogReg_NoStop", lr_pipe, texts, y_te, Xte_lr_d, sv_lr)

    all_res = pd.concat([res_rf, res_lr], ignore_index=True)
    all_res.to_csv(REPORTS / "xai_rf_vs_lr.csv", index=False, encoding="utf-8-sig")

    print("\n=== Mean confidence drop (larger = more faithful) on Phishing predictions ===")
    ph = all_res[all_res["pred"] == 1].groupby(["model", "idx", "method", "k"], as_index=False)[["delta", "flip"]].mean()
    print(ph.pivot_table(index=["model", "method"], columns="k", values="delta").round(3).to_string())


if __name__ == "__main__":
    main()