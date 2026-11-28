"""python -m src.eval.robustness

Stress-tests raw vs. normalized vs. char_3_5 models against Arabic obfuscation
(diacritics, tatweel, letter variants, Unicode homoglyphs) across all 5 seeds.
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
from ..splits import load_benchmark

DIACRITICS = list("\u064E\u064F\u0650\u0652\u0651")  # فتحة، ضمة، كسرة، سكون، شدة
HOMOGLYPHS = {"ي": "\u06CC", "ك": "\u06A9", "ه": "\u06C1"}  # حروف متشابهة شكلًا (Unicode)


def inject_diacritics(text: str, rng, rate: float = 0.35) -> str:
    out = []
    for ch in str(text):
        out.append(ch)
        if "\u0621" <= ch <= "\u064A" and rng.random() < rate:
            out.append(str(rng.choice(DIACRITICS)))
    return "".join(out)


def inject_tatweel(text: str, rng, rate: float = 0.30) -> str:
    out = []
    chars = list(str(text))
    for i, ch in enumerate(chars):
        out.append(ch)
        if (
            "\u0628" <= ch <= "\u064A"
            and ch not in "ادذرزو"
            and i + 1 < len(chars)
            and "\u0621" <= chars[i + 1] <= "\u064A"
            and rng.random() < rate
        ):
            out.append("\u0640")
    return "".join(out)


def swap_variants(text: str, rng, rate: float = 0.50) -> str:
    swaps = {"ا": "أ", "ي": "ى", "ة": "ه"}
    return "".join(swaps[c] if c in swaps and rng.random() < rate else c for c in str(text))


def inject_homoglyphs(text: str, rng, rate: float = 0.50) -> str:
    return "".join(HOMOGLYPHS[c] if c in HOMOGLYPHS and rng.random() < rate else c for c in str(text))


ATTACKS = {
    "clean": lambda s, rng: s,
    "diacritics": inject_diacritics,
    "tatweel": inject_tatweel,
    "letter_variants": swap_variants,
    "homoglyphs": inject_homoglyphs,
}

MODELS = {
    "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "SVM": LinearSVC(class_weight="balanced"),
}


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = load_benchmark()
    rows = []

    for seed in SEEDS:
        fold = df[f"fold_s{seed}"]
        tr, te = df[fold != 0], df[fold == 0]
        y_tr, y_te = tr["y"].to_numpy(), te["y"].to_numpy()

        # Train 3 pipeline variants on clean training split
        configs = {
            "raw_word": (False, {"min_df": 2, "sublinear_tf": True}),
            "norm_word": (True, {"min_df": 2, "sublinear_tf": True}),
            "norm_char3_5": (True, {"analyzer": "char_wb", "ngram_range": (3, 5), "min_df": 3, "sublinear_tf": True}),
        }

        trained = {}
        for cname, (use_norm, vcfg) in configs.items():
            vec = TfidfVectorizer(**vcfg)
            tr_in = tr["norm"] if use_norm else tr["text"]
            Xtr = vec.fit_transform(tr_in)
            for mname, base in MODELS.items():
                clf = clone(base).fit(Xtr, y_tr)
                trained[(cname, mname)] = (use_norm, vec, clf)

        # Attack ONLY phishing/all test texts consistently
        te_raw = te["text"].tolist()
        for atk_name, atk_fn in ATTACKS.items():
            rng = np.random.default_rng(seed * 1000 + abs(hash(atk_name)) % 997)
            attacked = [atk_fn(t, rng) for t in te_raw]

            for (cname, mname), (use_norm, vec, clf) in trained.items():
                te_in = [normalize_ar(t) for t in attacked] if use_norm else attacked
                pred = clf.predict(vec.transform(te_in))
                _, r, f1p, _ = precision_recall_fscore_support(
                    y_te, pred, average="binary", pos_label=1, zero_division=0
                )
                rows.append(
                    {
                        "seed": seed,
                        "pipeline": cname,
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

    piv = res.groupby(["pipeline", "model", "attack"])[["macro_f1", "phish_r"]].mean().round(3)
    print("=== Robustness Test (5-seed mean Macro-F1 & Phishing Recall) ===")
    print(piv.unstack("attack").to_string())


if __name__ == "__main__":
    main()