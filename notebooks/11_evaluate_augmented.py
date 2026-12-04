"""Phase 5: does the synthetic data break the length shortcut? (experiments A-G of PLAN.md)

Rules: real messages are the only test data in A-F; synthetic messages generated from a seed that is
in the test fold never enter training (leak_free); every CV result is repeated over REPEATS shuffles.
Placeholders like [رابط] are stripped from all text before modelling so they can't be a shortcut.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.augment.evaluation import LONG, best_length_rule, leak_free, make_model, subset_accuracy  # noqa: E402
from src.augment.text import strip_placeholders  # noqa: E402

REPEATS = 5
TRUNC_REPEATS = 2

real = pd.read_csv(ROOT / "data/seeds/real_clean.csv")
syn = pd.read_csv(ROOT / "data/synthetic/clean.csv")
for df in (real, syn):
    df["x"] = df["text"].map(strip_placeholders)
syn = syn.rename(columns={"label": "y"})
y_real = real["y"].to_numpy()
long_legit = (real["y"] == 0) & (real["len"] > LONG)
short_phish = (real["y"] == 1) & (real["len"] <= LONG)
print(f"real: {len(real)} ({int(y_real.sum())} phishing) | synthetic: {len(syn)} ({int(syn['y'].sum())} phishing) | "
      f"hard real cases: {int(long_legit.sum())} long legit, {int(short_phish.sum())} short phishing")
results = {"sizes": {"real": len(real), "synthetic": len(syn), "long_legit": int(long_legit.sum()),
                     "short_phish": int(short_phish.sum())}}


def cv_on_real(train_syn: pd.DataFrame | None, repeats: int = REPEATS, trunc: int | None = None):
    """Out-of-fold predictions on every real message, for each repeat."""
    xr = real["x"].str[:trunc] if trunc else real["x"]
    preds, n_syn_used = [], []
    for r in range(repeats):
        pred = np.zeros(len(real), dtype=int)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(xr, y_real):
            X, Y = xr.iloc[tr].tolist(), y_real[tr].tolist()
            if train_syn is not None:
                s = leak_free(train_syn, real["row_id"].iloc[te])
                n_syn_used.append(len(s))
                sx = s["x"].str[:trunc] if trunc else s["x"]
                X, Y = X + sx.tolist(), Y + s["y"].tolist()
            m = make_model().fit(X, Y)
            pred[te] = m.predict(xr.iloc[te].tolist())
        preds.append(pred)
    return preds, (int(np.mean(n_syn_used)) if n_syn_used else 0)


def summarise(preds) -> dict:
    f1 = [f1_score(y_real, p, average="macro") for p in preds]
    ll = [subset_accuracy(y_real, p, long_legit) for p in preds]
    sp = [subset_accuracy(y_real, p, short_phish) for p in preds]
    return {
        "macro_f1_mean": round(float(np.mean(f1)), 4), "macro_f1_std": round(float(np.std(f1)), 4),
        "long_legit_correct_mean": round(float(np.mean([c for c, _ in ll])), 2), "long_legit_total": ll[0][1],
        "short_phish_correct_mean": round(float(np.mean([c for c, _ in sp])), 2), "short_phish_total": sp[0][1],
    }


# ---- A / B / C: real-only vs augmented, overall and on the hard cases -----------------------
print("\n[A-C] 5x5-fold CV on real messages")
configs = {"A_real_only": None, "B_real_plus_synthetic": syn}
for g in sorted(syn["generator"].unique()):
    configs[f"B_real_plus_{g}"] = syn[syn["generator"] == g]
results["cv"] = {}
for name, s in configs.items():
    preds, n_used = cv_on_real(s)
    res = summarise(preds) | {"synthetic_in_training_mean": n_used}
    results["cv"][name] = res
    print(f"  {name:26s} macroF1={res['macro_f1_mean']:.3f}±{res['macro_f1_std']:.3f}  "
          f"long-legit {res['long_legit_correct_mean']:.1f}/{res['long_legit_total']}  "
          f"short-phish {res['short_phish_correct_mean']:.1f}/{res['short_phish_total']}  (synthetic used ≈{n_used})")

# ---- D: how much does length alone reveal the class? -----------------------------------------
print("\n[D] best single length threshold (accuracy)")
results["length_rule"] = {}
both = pd.concat([real[["len", "y"]], syn[["len", "y"]]])
for name, df in (("real", real), ("synthetic", syn), ("real_plus_synthetic", both)):
    acc, t, direction = best_length_rule(df["len"], df["y"])
    majority = float(max(df["y"].mean(), 1 - df["y"].mean()))
    results["length_rule"][name] = {"accuracy": round(acc, 4), "threshold": t, "direction": direction,
                                    "majority_baseline": round(majority, 4)}
    print(f"  {name:20s} acc={acc:.3f} (phishing if len {direction} {t})  majority-class baseline={majority:.3f}")

# ---- E: truncation control ---------------------------------------------------------------------
print(f"\n[E] truncation (macro-F1 on real, {TRUNC_REPEATS} repeats)")
results["truncation"] = {}
for n in (30, 70, 150, None):
    row = {}
    for name, s in (("A_real_only", None), ("B_real_plus_synthetic", syn)):
        preds, _ = cv_on_real(s, repeats=TRUNC_REPEATS, trunc=n)
        row[name] = round(float(np.mean([f1_score(y_real, p, average="macro") for p in preds])), 4)
    results["truncation"][str(n or "all")] = row
    print(f"  first {str(n or 'all'):>4s} chars: real-only {row['A_real_only']:.3f} | augmented {row['B_real_plus_synthetic']:.3f}")

# ---- F: what the model relies on (word-level, as notebook 05) ----------------------------------
print("\n[F] strongest words (word TF-IDF + logistic regression, trained on all rows)")


def top_words(texts, ys, k=20):
    vec = TfidfVectorizer(min_df=3)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, ys)
    w, order = vec.get_feature_names_out(), clf.coef_[0].argsort()
    return {"legit": [w[i] for i in order[:k]], "phish": [w[i] for i in order[-k:][::-1]]}


results["top_words"] = {
    "real_only": top_words(real["x"], y_real),
    "real_plus_synthetic": top_words(pd.concat([real["x"], syn["x"]]), np.concatenate([y_real, syn["y"]])),
}
# The words are Arabic; consoles render Arabic badly, so they go to a UTF-8 file and the console
# only shows the non-Arabic tokens (link residue such as com/http, numbers).
with open("results/top_words.txt", "w", encoding="utf-8") as f:
    for name, tw in results["top_words"].items():
        f.write(f"{name}\n  phishing: {' · '.join(tw['phish'])}\n  legit:    {' · '.join(tw['legit'])}\n\n")
for name, tw in results["top_words"].items():
    latin = [w for w in tw["phish"] if re.fullmatch(r"[A-Za-z0-9]+", w)]
    print(f"  {name:20s} non-Arabic tokens in phishing top-20: {latin or 'none'}")
print("  full Arabic word lists: results/top_words.txt")

# ---- G: generalisation to messages unlike the old dataset --------------------------------------
# Test set: every synthetic message that passed the quality checks (passed_quality.csv), before the
# length balancing; a test set needs correct labels, not balance. The augmented model is trained on
# real + the OTHER generator's balanced messages only, so no test message (or its generator) is seen.
print("\n[G] test on synthetic messages that passed quality checks (modern types, all lengths)")
passed = pd.read_csv(ROOT / "data/synthetic/passed_quality.csv").rename(columns={"label": "y"})
passed["x"] = passed["text"].map(strip_placeholders)
results["generalisation"] = {}
gens = sorted(passed["generator"].unique())


def eval_on(train_x, train_y, test: pd.DataFrame) -> dict:
    m = make_model().fit(list(train_x), list(train_y))
    p = m.predict(test["x"].tolist())
    y = test["y"].to_numpy()
    out = {"n": len(test), "n_phish": int(y.sum()), "n_legit": int((y == 0).sum()),
           "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
           "phish_recall": round(float(recall_score(y, p, pos_label=1)), 4),
           "legit_recall": round(float(recall_score(y, p, pos_label=0)), 4)}
    for b in ("short", "medium", "long"):
        for cls, name in ((1, "phish"), (0, "legit")):
            sub = ((test["bucket"] == b) & (test["y"] == cls)).to_numpy()
            if sub.any():
                out[f"{name}_{b}_recall"] = round(float((p[sub] == cls).mean()), 4)
                out[f"{name}_{b}_n"] = int(sub.sum())
    zs = (test["seed_ids"] == "[]").to_numpy()
    if zs.any() and len(set(y[zs])) == 2:
        out["zero_shot_n"] = int(zs.sum())
        out["zero_shot_macro_f1"] = round(float(f1_score(y[zs], p[zs], average="macro")), 4)
    return out


for test_g in gens:
    test = passed[passed["generator"] == test_g]
    other = syn[syn["generator"] != test_g]  # balanced training messages of the other generator
    r_only = eval_on(real["x"], y_real, test)
    r_aug = eval_on(pd.concat([real["x"], other["x"]]), np.concatenate([y_real, other["y"]]), test)
    r_aug["synthetic_in_training"] = len(other)
    results["generalisation"][f"test_{test_g}"] = {"train_real_only": r_only, "train_real_plus_other_generator": r_aug}
    for name, r in (("real only", r_only), (f"real + {len(other)} other-gen", r_aug)):
        print(f"  test={test_g:7s} (n={r['n']}: {r['n_phish']} phish / {r['n_legit']} legit) train={name:20s} "
              f"macroF1={r['macro_f1']:.3f}  phish-recall={r['phish_recall']:.3f}  legit-recall={r['legit_recall']:.3f}  "
              f"short-phish={r.get('phish_short_recall', float('nan')):.3f}  long-legit={r.get('legit_long_recall', float('nan')):.3f}")

out = ROOT / "results/eval_results.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nsaved {out.relative_to(ROOT)}")
