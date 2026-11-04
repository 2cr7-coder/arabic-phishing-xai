import sys
import pandas as pd
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8")

df = pd.read_csv("data/raw/dataset.csv")
print("الأعمدة:", df.columns.tolist())

TEXT, LABEL = "محتوى الإيميل", "نوع الإيميل"
df["y"] = df[LABEL].astype(str).str.contains("Phish").astype(int)
df["len"] = df[TEXT].astype(str).str.len()
df["long"] = df["len"] > 200

print(pd.crosstab(df["long"], df["y"], margins=True))

pipe = make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
df["pred"] = cross_val_predict(
    pipe, df[TEXT].astype(str), df["y"],
    cv=StratifiedKFold(5, shuffle=True, random_state=0),
)
print("Macro-F1 كلي:", round(f1_score(df["y"], df["pred"], average="macro"), 3))

groups = [
    ("سليم طويل", (df["y"] == 0) & df["long"]),
    ("فيشنج قصير", (df["y"] == 1) & ~df["long"]),
]
for name, mask in groups:
    sub = df[mask]
    print(name, "العدد:", len(sub), "| الصح:", int((sub["pred"] == sub["y"]).sum()))