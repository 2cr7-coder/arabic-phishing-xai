import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

print("==================================================")
print("تقرير التدقيق الجنائي لبيانات Kanaan / Arabic Phishing")
print("==================================================")

df = pd.read_csv("data/raw/dataset.csv")
print(f"1. إجمالي عدد الصفوف الكلي: {len(df)}")

df["target"] = df["نوع الإيميل"].apply(lambda x: 1 if "Phish" in str(x) else 0)
p_cnt = (df["target"] == 1).sum()
l_cnt = (df["target"] == 0).sum()
print(f"2. توزيع الفئات:")
print(f"   - احتيالي (Phishing): {p_cnt}")
print(f"   - سليم (Legitimate): {l_cnt}")

df["char_len"] = df["محتوى الإيميل"].astype(str).str.len()
avg_p = df[df["target"] == 1]["char_len"].mean()
avg_l = df[df["target"] == 0]["char_len"].mean()
print(f"3. فحص أطوال النصوص (متوسط الحروف):")
print(f"   - متوسط طول الفيشنج: {round(avg_p, 1)} حرف")
print(f"   - متوسط طول السليم: {round(avg_l, 1)} حرف")

def norm_ar(t):
    t = str(t)
    t = re.sub(r"[ً-ْـ]", "", t)
    t = re.sub(r"[إأآ]", "ا", t).replace("ى", "ي")
    return re.sub(r"\s+", " ", t).strip()

df["norm_text"] = df["محتوى الإيميل"].apply(norm_ar)
dups = df.duplicated(subset=["norm_text"]).sum()
print(f"4. فحص التكرار التطبيقي:")
print(f"   - الرسائل المكررة: {dups}")

df_clean = df.drop_duplicates(subset=["norm_text"]).copy()
print(f"   - الحجم الفعلي بعد حذف التكرار: {len(df_clean)}")

X_tr, X_te, y_tr, y_te = train_test_split(df_clean["norm_text"], df_clean["target"], test_size=0.2, random_state=42, stratify=df_clean["target"])

vec = TfidfVectorizer(max_features=5000, analyzer="char_wb", ngram_range=(2, 5))
X_tr_v = vec.fit_transform(X_tr)
X_te_v = vec.transform(X_te)

clf = LogisticRegression(class_weight="balanced", max_iter=1000)
clf.fit(X_tr_v, y_tr)
preds = clf.predict(X_te_v)

print("\n==================================================")
print("نتائج تدريب نموذج الـ Baseline الحقيقي:")
print("==================================================")
print(classification_report(y_te, preds, target_names=["Legitimate", "Phishing"]))
print("مصفوفة الارتباك (Confusion Matrix):")
print(confusion_matrix(y_te, preds))
