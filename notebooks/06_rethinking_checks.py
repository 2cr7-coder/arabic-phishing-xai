import sys
import re
import numpy as np
import pandas as pd
from rapidfuzz import process, fuzz
from sklearn.model_selection import train_test_split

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
n = len(df)

# 1) تكرار تام
dups = df[df.duplicated("norm")]
print(f"[1] تكرار تام: {len(dups)} من {n} ({100*len(dups)/n:.1f}%)")
print("    حسب الفئة (0=سليم, 1=فيشنج):", dups["y"].value_counts().to_dict())

# 2) تضارب تسميات
conf = df.groupby("norm")["y"].nunique()
print("[2] نصوص بتسميتين مختلفتين:", int((conf > 1).sum()))

# 3) شبه التكرار (تشابه >= 90%) على النصوص الفريدة
u = df.drop_duplicates("norm").reset_index(drop=True)
texts = list(u["norm"])
sim = process.cdist(texts, texts, scorer=fuzz.ratio, dtype=np.uint8, workers=-1)
np.fill_diagonal(sim, 0)
near = sim >= 90
has_near = near.any(axis=1)
print(f"[3] نصوص ليها شبيه (>=90%): {int(has_near.sum())} من {len(u)} ({100*has_near.mean():.1f}%)")
rows, cols = np.where(np.triu(near))
cross = sum(1 for i, j in zip(rows, cols) if u["y"][i] != u["y"][j])
print("    أزواج شبه متطابقة بتسميات مختلفة:", cross)

# 4) تسريب بين train وtest في تقسيم عشوائي
tr, te = train_test_split(np.arange(len(u)), test_size=0.2,
                          random_state=0, stratify=u["y"])
leak = near[np.ix_(te, tr)].any(axis=1)
print(f"[4] إيميلات اختبار ليها شبيه في التدريب: {int(leak.sum())} من {len(te)} ({100*leak.mean():.1f}%)")

# 5) بدايات متكررة (نظير domain overrepresentation في Rethinking)
u["open"] = u["norm"].str[:25]
top = u.groupby(["y", "open"]).size().sort_values(ascending=False).head(8)
print("[5] أكتر بدايات متكررة (فئة، أول 25 حرف، العدد):")
print(top.to_string())