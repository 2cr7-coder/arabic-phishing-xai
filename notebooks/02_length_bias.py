import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv("data/raw/dataset.csv")
df["target"] = df["نوع الإيميل"].apply(lambda x: 1 if "Phish" in str(x) else 0)
df["char_len"] = df["محتوى الإيميل"].astype(str).str.len()

print("==================================================")
print("تجربة المصنف الأعمى (تصنيف مبني فقط على طول النص)")
print("==================================================")

best_thresh = 0
best_acc = 0

for thresh in range(50, 500, 10):
    preds = (df["char_len"] > thresh).astype(int)
    acc = accuracy_score(df["target"], preds)
    if acc > best_acc:
        best_acc = acc
        best_thresh = thresh

final_preds = (df["char_len"] > best_thresh).astype(int)

print(f"أفضل حد فاصل (Threshold): {best_thresh} حرف")
print(f"الدقة الكلية بدون قراءة أي كلمة: {best_acc * 100:.2f}%")
print("\nتقرير أداء النموذج الأعمى:")
print(classification_report(df["target"], final_preds, target_names=["Legitimate", "Phishing"]))
