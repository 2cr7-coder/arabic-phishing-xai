import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")

df = pd.read_csv("data/raw/dataset.csv")
TEXT, LABEL = "محتوى الإيميل", "نوع الإيميل"
y = df[LABEL].astype(str).str.contains("Phish").astype(int)

vec = TfidfVectorizer(min_df=3)
X = vec.fit_transform(df[TEXT].astype(str))
clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X, y)

words = vec.get_feature_names_out()
order = clf.coef_[0].argsort()
print("أقوى كلمات للسليم:", [words[i] for i in order[:20]])
print("أقوى كلمات للفيشنج:", [words[i] for i in order[-20:][::-1]])