"""python -m src.explain.faithfulness

LIME / SHAP / LogReg-coefficients + Deletion faithfulness test
على LogReg (TF-IDF كلمات) فوق نفس split_manifest (seed 0، fold 0 = test).
"""
import re
from collections import Counter

import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ..config import REPORTS, SEEDS
from ..splits import load_benchmark

SEED = SEEDS[0]
KS = [1, 3, 5, 10]          # عدد الكلمات اللي بنحذفها
LIME_SAMPLES = 1000
LIME_FEATURES = 15
N_RANDOM = 10               # عدد مرات الحذف العشوائي لكل إيميل
TOP_N = 5                   # للمقارنة بين الطرق ولعرض أكتر الكلمات
SHOW = 15
METHODS = ["coef", "shap", "lime"]
ORDER = ["coef", "shap", "lime", "random"]
WORD_RE = re.compile(r"(?u)\b\w+\b")


def train(df):
    fold = df[f"fold_s{SEED}"]
    tr, te = df[fold != 0], df[fold == 0].reset_index(drop=True)
    pipe = make_pipeline(
        TfidfVectorizer(min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    ).fit(tr["norm"], tr["y"])
    return pipe, tr, te


def delete_words(text, words):
    """يحذف كل ظهور للكلمات دي من النص (نفس تقطيع الـ vectorizer تقريبًا)."""
    words = {w.lower() for w in words}
    return WORD_RE.sub(
        lambda m: "" if m.group().lower() in words else m.group(), text)


def ranked(scores):
    """الكلمات اللي بتدعم الفئة المتوقعة، من الأقوى للأضعف."""
    return [w for w, s in sorted(scores.items(), key=lambda t: -t[1]) if s > 0]


def shap_matrix(clf, Xtr, Xte):
    Xtr_d, Xte_d = Xtr.toarray(), Xte.toarray()
    formula = (Xte_d - Xtr_d.mean(axis=0)) * clf.coef_[0]   # SHAP الخطي (log-odds)
    try:
        import shap
        ex = shap.LinearExplainer(clf, Xtr_d, feature_perturbation="interventional")
        sv = ex.shap_values(Xte_d)
        if isinstance(sv, list):
            sv = sv[-1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, -1]
        print(f"[SHAP] أقصى فرق عن الصيغة المغلقة = {np.abs(sv - formula).max():.2e}")
        return sv
    except Exception as e:
        print(f"[SHAP] مكتبة shap فشلت ({type(e).__name__}: {e}). استخدمت الصيغة المغلقة.")
        return formula


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else np.nan


def summarize(res):
    per = (res.groupby(["raw_id", "pred", "method", "k"], as_index=False)
              [["delta", "flip"]].mean())
    for pred, label in ((1, "متوقع فيشنج"), (0, "متوقع سليم")):
        sub = per[per["pred"] == pred]
        n = sub["raw_id"].nunique()
        if n == 0:
            continue
        print(f"\n===== {label} (n={n} إيميل) =====")
        print("متوسط نزول احتمال الفئة المتوقعة بعد حذف أهم k كلمات (أكبر = أصدق):")
        print(sub.pivot_table(index="method", columns="k", values="delta")
                 .reindex(ORDER).round(3).to_string())
        print("نسبة الإيميلات اللي القرار اتقلب فيها:")
        print(sub.pivot_table(index="method", columns="k", values="flip")
                 .reindex(ORDER).round(3).to_string())
        rnd = sub[sub["method"] == "random"].set_index(["raw_id", "k"])["delta"]
        win = {}
        for m in METHODS:
            s = sub[sub["method"] == m].set_index(["raw_id", "k"])["delta"]
            win[m] = (s > rnd.reindex(s.index)).astype(float).groupby(level="k").mean()
        print("نسبة الإيميلات اللي الطريقة فيها أحسن من الحذف العشوائي:")
        print(pd.DataFrame(win).T.round(3).to_string())


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = load_benchmark()
    pipe, tr, te = train(df)
    vec = pipe.named_steps["tfidfvectorizer"]
    clf = pipe.named_steps["logisticregression"]
    names = vec.get_feature_names_out()
    vocab = set(names)
    coef = clf.coef_[0]

    texts, ids = te["norm"].tolist(), te["raw_id"].tolist()
    P = pipe.predict_proba(texts)
    preds = P.argmax(axis=1)
    acc = float((preds == te["y"].to_numpy()).mean())
    print(f"test={len(te)} | متوقع فيشنج={int(preds.sum())} | accuracy={acc:.3f} "
          f"| vocab={len(vocab)}")

    Xtr, Xte = vec.transform(tr["norm"]), vec.transform(texts)
    SV = shap_matrix(clf, Xtr, Xte)
    lime_ex = LimeTextExplainer(class_names=["legit", "phish"], random_state=SEED)

    rows, tops, top_rows = [], [], []
    for i, (rid, text) in enumerate(zip(ids, texts)):
        pred = int(preds[i])
        sign = 1.0 if pred == 1 else -1.0
        p0 = float(P[i, pred])
        idx, vals = Xte[i].indices, Xte[i].data

        scores = {
            "coef": {names[j]: float(v * coef[j] * sign) for j, v in zip(idx, vals)},
            "shap": {names[j]: float(SV[i, j] * sign) for j in idx},
        }
        exp = lime_ex.explain_instance(
            text, pipe.predict_proba, labels=(pred,),
            num_features=LIME_FEATURES, num_samples=LIME_SAMPLES)
        scores["lime"] = {w.lower(): float(wt) for w, wt in exp.as_list(label=pred)}

        cands, top5 = [], {}
        for m in METHODS:
            r = ranked(scores[m])
            top5[m] = r[:TOP_N]
            for rank, w in enumerate(top5[m], 1):
                top_rows.append(dict(raw_id=rid, pred=pred, method=m,
                                     rank=rank, word=w, score=scores[m][w]))
            for k in KS:
                cands.append((m, k, delete_words(text, r[:k])))

        # خط الأساس: كلمات عشوائية من نفس الإيميل (من داخل الـ vocab عشان العدل)
        pool = sorted({w.lower() for w in WORD_RE.findall(text)} & vocab)
        rng = np.random.default_rng(SEED * 100000 + i)
        for k in KS:
            for _ in range(N_RANDOM):
                pick = (list(rng.choice(pool, size=min(k, len(pool)), replace=False))
                        if pool else [])
                cands.append(("random", k, delete_words(text, pick)))

        pa = pipe.predict_proba([c[2] for c in cands])[:, pred]
        for (m, k, _), p in zip(cands, pa):
            rows.append(dict(raw_id=rid, pred=pred, method=m, k=k,
                             delta=p0 - float(p), flip=float(p < 0.5)))
        tops.append((pred, top5))
        if (i + 1) % 25 == 0:
            print(f"  ... {i + 1}/{len(texts)}")

    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "xai_deletion.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(top_rows).to_csv(REPORTS / "xai_top_words.csv",
                                  index=False, encoding="utf-8-sig")

    summarize(res)

    print("\n===== اتفاق الطرق (Jaccard على أعلى 5 كلمات، المتوسط) =====")
    for a, b in (("coef", "shap"), ("coef", "lime"), ("shap", "lime")):
        v = np.nanmean([jaccard(t[a], t[b]) for _, t in tops])
        print(f"{a:>5} vs {b:<5}: {v:.3f}")

    print(f"\n===== أكتر الكلمات ظهورًا في أعلى {TOP_N} (حسب الطريقة والفئة المتوقعة) =====")
    for pred, label in ((1, "فيشنج"), (0, "سليم")):
        for m in METHODS:
            c = Counter(w for p, t in tops if p == pred for w in t[m])
            print(f"[{label}] {m}: {[w for w, _ in c.most_common(SHOW)]}")


if __name__ == "__main__":
    main()