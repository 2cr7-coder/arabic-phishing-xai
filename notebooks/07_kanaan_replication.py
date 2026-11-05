import sys
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix)

sys.stdout.reconfigure(encoding="utf-8")

df = pd.read_csv("data/raw/dataset.csv")
TEXT, LABEL = "محتوى الإيميل", "نوع الإيميل"
df["y"] = df[LABEL].astype(str).str.contains("Phish").astype(int)

def norm(t):
    t = str(t)
    t = re.sub(r"[\u064B-\u0652\u0640]", "", t)
    t = re.sub("[إأآ]", "ا", t).replace("ى", "ي")
    return re.sub(r"\s+", " ", t).strip()

df["norm"] = df[TEXT].map(norm)

models = {
    "NaiveBayes": MultinomialNB(),
    "SVM": LinearSVC(),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=0),
    "LogReg": LogisticRegression(max_iter=1000),
}

for seed in [0, 1, 2]:
    tr, te = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["y"])
    vec = TfidfVectorizer()
    Xtr, Xte = vec.fit_transform(tr["norm"]), vec.transform(te["norm"])
    print(f"--- seed {seed} | test: سليم={int((te.y==0).sum())}, فيشنج={int((te.y==1).sum())}")
    for name, m in models.items():
        m.fit(Xtr, tr["y"])
        pred = m.predict(Xte)
        score = m.decision_function(Xte) if hasattr(m, "decision_function") \
            else m.predict_proba(Xte)[:, 1]
        p, r, f, _ = precision_recall_fscore_support(te["y"], pred, average="macro")
        tn, fp, fn, tp = confusion_matrix(te["y"], pred).ravel()
        print(f"{name:13s} acc={accuracy_score(te.y, pred):.3f} macroP={p:.3f} "
              f"macroR={r:.3f} macroF1={f:.3f} AUC={roc_auc_score(te.y, score):.3f} "
              f"| TN={tn} FP={fp} FN={fn} TP={tp}")

print("\nجدول الورقة (Table 2): acc / P / R / F1 / AUC")
print("NB  0.94 0.89 0.96 0.92 0.90")
print("SVM 0.99 1.0  0.98 0.99 0.98")
print("RF  0.94 0.94 0.88 0.91 0.94")
print("LSTM 0.96 0.99 0.97 0.98 0.96")