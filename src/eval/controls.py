"""python -m src.eval.controls

1) Dataset provenance & URL/length audit -> configs/dataset_audit.json
2) Length-matched evaluation (kills length shortcut)
3) Arabic stopwords ablation (addresses XAI preposition finding)
4) Word vs. Char n-gram TF-IDF comparison across all 5 seeds
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


from ..config import MANIFEST_META, REPORTS, ROOT, SEEDS
from ..splits import load_benchmark

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|net|org|info|biz|edu|gov)\b)",
    re.IGNORECASE,
)
LATIN_RE = re.compile(r"[A-Za-z]")
DIGIT_RE = re.compile(r"\d")
WORD_RE = re.compile(r"(?u)\b\w+\b")

# كلمات وقف شائعة بالصيغ المطبّعة (ى->ي، أ/إ/آ->ا)
AR_STOPWORDS = {
    "من", "في", "علي", "على", "الي", "إلى", "عن", "مع", "حتي", "حتى",
    "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "الذين", "ان", "إن", "أن",
    "انا", "أنا", "انت", "أنت", "نحن", "هو", "هي", "هم", "ما", "لا", "لم",
    "لن", "هل", "قد", "كان", "كانت", "يكون", "او", "أو", "ثم", "و", "ف",
    "ب", "ك", "ل", "فقط", "نعم", "كل", "اي", "أي", "غير", "بين", "عند",
    "بعد", "قبل", "تحت", "فوق", "لكن", "ولكن", "اذا", "إذا", "لو", "كما",
    "لان", "لأن", "يا", "بك", "لك", "له", "لها", "بها", "فيها", "عليه",
    "منها", "منه", "اليوم", "شيء", "ليس", "ليست",
}

MODELS = {
    "NaiveBayes": MultinomialNB(),
    "SVM": LinearSVC(class_weight="balanced"),
    "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=0, n_jobs=-1
    ),
}


def strip_stopwords(text: str) -> str:
    tokens = WORD_RE.findall(str(text))
    kept = [t for t in tokens if t.lower() not in AR_STOPWORDS]
    return " ".join(kept) if kept else str(text)


def audit_dataset_details(df: pd.DataFrame) -> dict:
    meta = json.loads(MANIFEST_META.read_text(encoding="utf-8"))
    summary = {
        "dataset_name": "Kanaan-style Arabic Phishing/Spam Email Benchmark (Kaggle)",
        "provenance_status": "Exact Kaggle dataset URL/license to be recorded in final register; raw CSV excluded from GitHub",
        "audit_counts": meta,
        "by_class": {},
        "length_overlap_counts": {},
    }
    for y_val, label in ((0, "legitimate"), (1, "phishing")):
        sub = df[df["y"] == y_val]
        lens = sub["char_len"]
        has_url = sub["text"].str.contains(URL_RE, regex=True)
        has_at = sub["text"].str.contains("@", regex=False)
        has_latin = sub["text"].str.contains(LATIN_RE, regex=True)
        has_digit = sub["text"].str.contains(DIGIT_RE, regex=True)
        summary["by_class"][label] = {
            "count": int(len(sub)),
            "len_mean": round(float(lens.mean()), 1),
            "len_min": int(lens.min()),
            "len_p25": int(lens.quantile(0.25)),
            "len_median": int(lens.median()),
            "len_p75": int(lens.quantile(0.75)),
            "len_p95": int(lens.quantile(0.95)),
            "len_max": int(lens.max()),
            "url_count": int(has_url.sum()),
            "url_pct": round(float(has_url.mean() * 100), 2),
            "at_symbol_pct": round(float(has_at.mean() * 100), 2),
            "latin_pct": round(float(has_latin.mean() * 100), 2),
            "digit_pct": round(float(has_digit.mean() * 100), 2),
        }

    for lo, hi in ((0, 200), (100, 350), (150, 500), (201, 10000)):
        sub = df[(df["char_len"] >= lo) & (df["char_len"] <= hi)]
        summary["length_overlap_counts"][f"{lo}_to_{hi}"] = {
            "total": int(len(sub)),
            "legit": int((sub["y"] == 0).sum()),
            "phishing": int((sub["y"] == 1).sum()),
        }
    return summary


def _eval_vec(tr_text, y_tr, te_text, y_te, vec_cfg):
    vec = TfidfVectorizer(**vec_cfg)
    Xtr, Xte = vec.fit_transform(tr_text), vec.transform(te_text)
    out = []
    for name, base in MODELS.items():
        m = clone(base).fit(Xtr, y_tr)
        pred = m.predict(Xte)
        p, r, f, _ = precision_recall_fscore_support(
            y_te, pred, average="binary", pos_label=1, zero_division=0
        )
        out.append(
            {
                "model": name,
                "acc": accuracy_score(y_te, pred),
                "macro_f1": f1_score(y_te, pred, average="macro", zero_division=0),
                "phish_p": p,
                "phish_r": r,
                "phish_f1": f,
            }
        )
    return out


def length_match_series(frame: pd.DataFrame, col: str, rng) -> pd.Series:
    """Truncates phishing messages to lengths sampled from legit length distribution."""
    legit_lens = frame.loc[frame["y"] == 0, "char_len"].to_numpy()
    texts = frame[col].tolist()
    ys = frame["y"].to_numpy()
    matched = []
    for txt, y in zip(texts, ys):
        if y == 1:
            t_len = int(rng.choice(legit_lens))
            matched.append(str(txt)[:t_len])
        else:
            matched.append(str(txt))
    return pd.Series(matched, index=frame.index)


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = load_benchmark()
    df["norm_nostop"] = df["norm"].map(strip_stopwords)

    # 1) Save dataset audit JSON
    audit = audit_dataset_details(df)
    audit_path = ROOT / "configs" / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORTS / "dataset_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== 1) Dataset Details & URL Coverage ===")
    print(json.dumps(audit["by_class"], ensure_ascii=False, indent=2))
    print("Length bands:", json.dumps(audit["length_overlap_counts"], ensure_ascii=False))

    # 2) Controlled experiments across 5 seeds
    rows = []
    for seed in SEEDS:
        fold = df[f"fold_s{seed}"]
        tr, te = df[fold != 0], df[fold == 0]
        y_tr, y_te = tr["y"].to_numpy(), te["y"].to_numpy()

        # A: Word TF-IDF (full normalized)
        for r in _eval_vec(tr["norm"], y_tr, te["norm"], y_te, {"min_df": 2, "sublinear_tf": True}):
            rows.append({"seed": seed, "condition": "word_norm_full", **r})

        # B: Word TF-IDF with Arabic stopwords removed
        for r in _eval_vec(tr["norm_nostop"], y_tr, te["norm_nostop"], y_te, {"min_df": 2, "sublinear_tf": True}):
            rows.append({"seed": seed, "condition": "word_no_stopwords", **r})

        # C: Char 3-5 gram TF-IDF (full normalized)
        for r in _eval_vec(
            tr["norm"], y_tr, te["norm"], y_te,
            {"analyzer": "char_wb", "ngram_range": (3, 5), "min_df": 3, "sublinear_tf": True},
        ):
            rows.append({"seed": seed, "condition": "char_3_5_full", **r})

        # D: Length-matched (phishing truncated to legit length distribution)
        rng = np.random.default_rng(seed + 100)
        tr_lm = length_match_series(tr, "norm", rng)
        te_lm = length_match_series(te, "norm", rng)

        # LengthRule sanity check on length-matched test set (should collapse!)
        tr_lens = tr_lm.str.len().to_numpy()
        te_lens = te_lm.str.len().to_numpy()
        best_t = max(
            range(0, 301, 5),
            key=lambda t: f1_score(y_tr, (tr_lens > t).astype(int), average="macro", zero_division=0),
        )
        pred_lr = (te_lens > best_t).astype(int)
        p, rec, f1p, _ = precision_recall_fscore_support(y_te, pred_lr, average="binary", pos_label=1, zero_division=0)
        rows.append({
            "seed": seed,
            "condition": "length_matched",
            "model": "LengthRule",
            "acc": accuracy_score(y_te, pred_lr),
            "macro_f1": f1_score(y_te, pred_lr, average="macro", zero_division=0),
            "phish_p": p,
            "phish_r": rec,
            "phish_f1": f1p,
        })

        for r in _eval_vec(tr_lm, y_tr, te_lm, y_te, {"min_df": 2, "sublinear_tf": True}):
            rows.append({"seed": seed, "condition": "length_matched", **r})

        # E: Length-matched + NO stopwords (hardest lexical test!)
        tr_lm_ns = tr_lm.map(strip_stopwords)
        te_lm_ns = te_lm.map(strip_stopwords)
        for r in _eval_vec(tr_lm_ns, y_tr, te_lm_ns, y_te, {"min_df": 2, "sublinear_tf": True}):
            rows.append({"seed": seed, "condition": "length_matched_no_stop", **r})

    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "controls_results.csv", index=False, encoding="utf-8-sig")

    cols = ["acc", "macro_f1", "phish_p", "phish_r", "phish_f1"]
    g = res.groupby(["condition", "model"])[cols]
    summary = g.mean().round(3).astype(str) + " ± " + g.std(ddof=1).round(3).astype(str)
    print("\n=== 2) Controlled Experiments (5 seeds, mean ± SD) ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()