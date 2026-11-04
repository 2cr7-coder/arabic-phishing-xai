import sys
import pandas as pd
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8")

df = pd.read_csv("data/raw/dataset.csv")
TEXT, LABEL = "محتوى الإيميل", "نوع الإيميل"
df["y"] = df[LABEL].astype(str).str.contains("Phish").astype(int)
text = df[TEXT].astype(str)

for n in [30, 70, 150, None]:
    t = text.str[:n] if n else text
    pipe = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    pred = cross_val_predict(
        pipe, t, df["y"], cv=StratifiedKFold(5, shuffle=True, random_state=0)
    )
    print("قص لأول", n or "الكل", "حرف | Macro-F1 =",
          round(f1_score(df["y"], pred, average="macro"), 3))