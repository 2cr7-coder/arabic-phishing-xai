"""python -m src.explain.arabic_rationale

Clean Arabic plain-language rationale generator + safe URL/text cue inspection.
Designed to be imported directly by the Streamlit MVP.
"""
import re

import numpy as np
from lime.lime_text import LimeTextExplainer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ..config import SEEDS
from ..data import normalize_ar
from ..eval.controls import AR_STOPWORDS, URL_RE, strip_stopwords
from ..splits import load_benchmark

WORD_RE = re.compile(r"(?u)\b\w+\b")


def extract_safe_cues(raw_text: str) -> list[str]:
    """Static, safe surface cues (never opens or fetches any URL)."""
    cues = []
    urls = URL_RE.findall(raw_text)
    if urls:
        cues.append(f"يحتوي على {len(urls)} رابط/نطاق نصي (تم فحصه نصياً فقط دون فتحه)")
    if "@" in raw_text:
        cues.append("يحتوي على الرمز '@' أو عنوان بريدي داخل النص")
    if re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", raw_text):
        cues.append("يحتوي على عنوان IP رقمي مباشر")
    if len(raw_text.strip()) < 80:
        cues.append("الرسالة قصيرة جداً (< 80 حرفاً)، ما يزيد احتمال عدم اليقين")
    return cues


def build_default_pipeline(seed: int = SEEDS[0]):
    df = load_benchmark()
    fold = df[f"fold_s{seed}"]
    tr = df[fold != 0]
    tr_clean = tr["norm"].map(strip_stopwords)
    pipe = make_pipeline(
        TfidfVectorizer(min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    ).fit(tr_clean, tr["y"])
    return pipe, df[fold == 0].reset_index(drop=True)


def explain_email(raw_text: str, pipe, lime_samples: int = 500, top_k: int = 5) -> dict:
    norm = normalize_ar(raw_text)
    clean = strip_stopwords(norm)
    proba = pipe.predict_proba([clean])[0]
    p_phish = float(proba[1])
    pred = int(p_phish >= 0.5)
    conf = p_phish if pred == 1 else float(proba[0])

    # Confidence / uncertainty band
    if abs(p_phish - 0.5) < 0.15:
        uncertainty = "حالة حدّية (ثقة متوسطة/منخفضة) — يُنصح بالمراجعة اليدوية قبل أي إجراء."
    elif conf >= 0.85:
        uncertainty = "ثقة عالية من النموذج، ومع ذلك القرار استرشادي ولا يضمن الأمان المطلق."
    else:
        uncertainty = "ثقة متوسطة — يُفضّل التحقق من الجهة المُرسِلة عبر قناة رسمية."

    explainer = LimeTextExplainer(class_names=["سليم", "تصيد"], random_state=SEEDS[0])
    exp = explainer.explain_instance(
        clean, pipe.predict_proba, labels=(pred,), num_features=12, num_samples=lime_samples
    )
    pos_words = [
        (w, round(float(wt), 3))
        for w, wt in exp.as_list(label=pred)
        if wt > 0 and w.lower() not in AR_STOPWORDS
    ][:top_k]

    cues = extract_safe_cues(raw_text)
    words_str = "، ".join(f"«{w}»" for w, _ in pos_words) if pos_words else "لا توجد كلمات مفردة بارزة"

    if pred == 1:
        verdict_ar = "تصيّد احتيالي محتمل (Phishing)"
        summary_ar = (
            f"صُنّفت الرسالة كتصيّد باحتمال {p_phish*100:.1f}%. "
            f"أبرز الكلمات الداعمة للقرار: {words_str}. "
            f"{uncertainty}"
        )
    else:
        verdict_ar = "رسالة سليمة مرجّحة (Legitimate)"
        summary_ar = (
            f"صُنّفت الرسالة كسليمة باحتمال {(1-p_phish)*100:.1f}%. "
            f"أبرز الكلمات الداعمة للقرار: {words_str}. "
            f"{uncertainty}"
        )

    return {
        "verdict": verdict_ar,
        "pred": pred,
        "p_phish": round(p_phish, 4),
        "confidence": round(conf, 4),
        "top_words": pos_words,
        "safe_cues": cues,
        "uncertainty_note": uncertainty,
        "rationale_ar": summary_ar,
    }


def main():
    pipe, te = build_default_pipeline()
    samples = [
        ("عينة تصيد (من الاختبار)", te[te["y"] == 1].iloc[0]["text"]),
        ("عينة سليم (من الاختبار)", te[te["y"] == 0].iloc[0]["text"]),
        ("عينة قصيرة تجريبية", "عاجل يرجى تحديث بيانات حسابك البنكي عبر http://verify-bank.example.com"),
    ]
    for title, txt in samples:
        out = explain_email(txt, pipe)
        print(f"\n--- {title} ---")
        print("القرار:", out["verdict"], f"| p_phish={out['p_phish']}")
        print("الكلمات:", out["top_words"])
        print("المؤشرات الآمنة:", out["safe_cues"])
        print("التفسير:", out["rationale_ar"])


if __name__ == "__main__":
    main()