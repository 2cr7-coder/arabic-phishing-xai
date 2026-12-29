"""streamlit run app.py

Phishing Email Detector (27SUDTP220) — Interactive Triage & Audit MVP
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.config import REPORTS, ROOT, SEEDS
from src.eval.controls import strip_stopwords
from src.explain.arabic_rationale import explain_email
from src.splits import load_benchmark

st.set_page_config(
    page_title="Phishing Email Detector — Arabic XAI Triage MVP",
    page_icon="🛡️",
    layout="wide",
)

PRESETS = {
    "اختر مثالاً جاهزاً (أو اكتب نصك بالأسفل)...": "",
    "1. تصيّد مالي كلاسيكي (عربي)": (
        "سيدي العزيز، أنا مدير حسابات في بنك دولي وأود التواصل معك بخصوص معاملة مالية "
        "بقيمة 12 مليون دولار أمريكي. يرجى الرد العاجل على البريد الإلكتروني الخاص بي "
        "وتأكيد بياناتك البنكية لتحويل الأموال فوراً."
    ),
    "2. تصيّد قصير عاجل مع رابط مشبوه": (
        "تنبيه عاجل: تم إيقاف حسابك البنكي مؤقتاً، يرجى تحديث بياناتك وتأكيد الهوية فوراً "
        "عبر الرابط التالي http://192.168.10.5/verify لتجنب الإغلاق النهائي."
    ),
    "3. إيميل رسمي سليم طويل مع رابط (حالة تحدٍ)": (
        "السادة أعضاء هيئة التدريس والطلاب، نحيطكم علماً بأن جدول الامتحانات النهائية "
        "للفصل الدراسي الأول قد تم نشره على البوابة الرسمية للجامعة عبر الرابط "
        "https://portal.sut.edu.eg/exams يرجى مراجعة المواعيد بدقة والتواصل مع شؤون الطلاب."
    ),
    "4. رسالة محادثة يومية سليمة": (
        "مرحبا كيف حالك اليوم؟ أتمنى أن تكون بخير، هل سنلتقي في الجامعة الساعة العاشرة صباحاً لمراجعة المشروع؟"
    ),
}


@st.cache_resource
def load_models():
    df = load_benchmark()
    fold = df[f"fold_s{SEEDS[0]}"]
    tr = df[fold != 0]
    tr_clean = tr["norm"].map(strip_stopwords)

    lr_pipe = make_pipeline(
        TfidfVectorizer(min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    ).fit(tr_clean, tr["y"])

    rf_pipe = make_pipeline(
        TfidfVectorizer(min_df=2, sublinear_tf=True),
        RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEEDS[0], n_jobs=-1),
    ).fit(tr_clean, tr["y"])

    return {
        "Logistic Regression (TF-IDF, No Stopwords)": lr_pipe,
        "Random Forest (TF-IDF, No Stopwords)": rf_pipe,
    }


def load_json_if_exists(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def main():
    st.title("🛡️ Phishing Email Detector")
    st.caption(
        "Explainable Arabic Phishing Triage Prototype · QMS Code: 27SUDTP220 · CET291 · "
        "ElSewedy University of Technology – Polytechnic of Egypt (SUTech)"
    )

    with st.sidebar:
        st.header("إعدادات النموذج")
        models = load_models()
        model_choice = st.selectbox("اختر نموذج التحليل:", list(models.keys()))
        lime_samples = st.slider("دقة تفسير LIME (عدد العينات):", 200, 1000, 400, step=100)
        st.markdown("---")
        st.info(
            "⚠️ **تنبيه أمني:** هذا النموذج أداة فحص استرشادية (Triage MVP) ولا يفتح أي روابط "
            "خارجية ولا يغني عن التحقق اليدوي في الحالات الحدية."
        )

    tab1, tab2, tab3 = st.tabs([
        "🔍 فحص إيميل وتفسير القرار (Live Triage)",
        "📊 التدقيق الجنائي للداتا ونتائج الأبحاث",
        "⚙️ المعمارية والالتزام القانوني",
    ])

    with tab1:
        st.subheader("تحليل نص إيميل عربي وتفسير أسباب التصنيف")
        preset_key = st.selectbox("جرّب أحد الأمثلة التوضيحية:", list(PRESETS.keys()))
        default_text = PRESETS[preset_key]
        email_text = st.text_area(
            "أدخل نص الإيميل (الموضوع + المحتوى):",
            value=default_text,
            height=160,
            placeholder="الصق هنا نص الإيميل العربي المراد فحصه...",
        )

        if st.button("تحليل الإيميل وتفسير القرار", type="primary"):
            if not email_text.strip():
                st.warning("من فضلك أدخل نص الإيميل أولاً.")
            else:
                with st.spinner("جاري التحليل وحساب تفسير LIME..."):
                    result = explain_email(email_text, models[model_choice], lime_samples=lime_samples, top_k=6)

                c1, c2, c3 = st.columns(3)
                c1.metric("النتيجة", "تصيّد (Phishing)" if result["pred"] == 1 else "سليم (Legitimate)")
                c2.metric("احتمال التصيد", f"{result['p_phish']*100:.1f}%")
                c3.metric("ثقة القرار", f"{result['confidence']*100:.1f}%")

                if result["pred"] == 1:
                    st.error(f"**{result['verdict']}**\n\n{result['rationale_ar']}")
                else:
                    st.success(f"**{result['verdict']}**\n\n{result['rationale_ar']}")

                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown("#### أبرز الكلمات المؤثرة (LIME)")
                    if result["top_words"]:
                        w_df = pd.DataFrame(result["top_words"], columns=["Word", "Weight"])
                        fig, ax = plt.subplots(figsize=(5, 3))
                        ax.barh(w_df["Word"][::-1], w_df["Weight"][::-1])
                        ax.set_xlabel("LIME Contribution")
                        ax.set_title("Top Words Supporting Verdict")
                        st.pyplot(fig)
                    else:
                        st.write("لم يتم رصد كلمات مفردة مؤثرة ضمن قاموس التدريب.")

                with col_r:
                    st.markdown("#### المؤشرات السطحية والروابط (فحص نصي آمن)")
                    if result["safe_cues"]:
                        for cue in result["safe_cues"]:
                            st.warning(f"• {cue}")
                    else:
                        st.info("• لم يتم رصد روابط أو عناوين IP أو رموز '@' داخل النص.")
                    st.caption("ملاحظة: لا يتم فتح أو استدعاء أي رابط حي مطلقاً.")

    with tab2:
        st.subheader("نتائج التدقيق الجنائي ومقاومة الاختصارات (5-Seed Benchmark)")
        audit = load_json_if_exists(ROOT / "configs" / "dataset_audit.json")
        if audit:
            counts = audit["audit_counts"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("البيانات الخام", f"{counts['n_raw']}")
            k2.metric("بعد إزالة التكرار", f"{counts['n_final']}", f"-{counts['exact_duplicates_raw']} dups")
            k3.metric("تغطية الروابط (سليم)", f"{audit['by_class']['legitimate']['url_pct']}%")
            k4.metric("تغطية الروابط (فيشنج)", f"{audit['by_class']['phishing']['url_pct']}%")

            ev = load_json_if_exists(ROOT / "results" / "eval_results.json")
            if ev:
                rule = ev["length_rule"]["real"]
                f1_a = ev["cv"]["A_real_only"]["macro_f1_mean"]
                shorter = "أطول من" if rule["direction"] == ">" else "أقصر من أو يساوي"
                st.info(
                    f"📌 **اكتشاف فخ الطول (Length Shortcut):** متوسط طول التصيد "
                    f"**{audit['by_class']['phishing']['len_mean']}** حرف مقابل "
                    f"**{audit['by_class']['legitimate']['len_mean']}** حرف للسليم. قاعدة طول واحدة "
                    f"({shorter} {rule['threshold']} حرف) بتوصل **{rule['accuracy']*100:.2f}%** على البيانات الأصلية، "
                    f"مقابل **{rule['majority_baseline']*100:.2f}%** لو قلنا كل حاجة سليمة. "
                    f"الموديل النصي الكامل بيجيب **{f1_a:.3f} Macro-F1**، وده بيخلّي سؤال "
                    "\"الموديل بيتعلم الطول ولا المحتوى؟\" هو السؤال الأول."
                )

        ctrl_path = REPORTS / "controls_results.csv"
        if ctrl_path.exists():
            st.markdown("#### مقارنة الأداء: كامل النص vs مساواة الطول (`length_matched`) vs إزالة كلمات الوقف")
            cdf = pd.read_csv(ctrl_path)
            piv = cdf.groupby(["condition", "model"])[["acc", "macro_f1", "phish_r", "phish_f1"]].mean().round(3)
            st.dataframe(piv, use_container_width=True)

        rob_path = REPORTS / "robustness_results.csv"
        if rob_path.exists():
            st.markdown("#### مقاومة التحايل العربي (`Macro-F1` عبر 5 seeds)")
            rdf = pd.read_csv(rob_path)
            rpiv = rdf.groupby(["pipeline", "model", "attack"])["macro_f1"].mean().round(3).unstack("attack")
            st.dataframe(rpiv, use_container_width=True)

        xai_path = REPORTS / "xai_rf_vs_lr.csv"
        if xai_path.exists():
            st.markdown("#### اختبار صدق التفسير بالحذف (`Deletion Faithfulness`: نزول الثقة بعد حذف k كلمات)")
            xdf = pd.read_csv(xai_path)
            xph = xdf[xdf["pred"] == 1].groupby(["model", "method", "k"])["delta"].mean().round(3).unstack("k")
            st.dataframe(xph, use_container_width=True)

    with tab3:
        st.subheader("معمارية النظام والضوابط الأخلاقية والقانونية")
        st.markdown(
            """
            1. **Input & Validation:** التحقق من الترميز واستخراج الروابط نصياً فقط دون فتحها.
            2. **Arabic Text Path:** تطبيع متحكم فيه (`normalize_ar`) + إزالة كلمات الوقف + نماذج TF-IDF متعددة البذور (`split_manifest.csv`).
            3. **Modular extensions:** تطبيع عربي متقدم (`src/preprocess`)، بيانات LLM صناعية مفلترة (`src/augment`)، وتمثيل بياني اختياري `src/graph` (GAT تجريبي، مش داخل الـ MVP). خصائص الروابط/HTML لسه مش مدموجة في الـ pipeline.
            4. **Explainability & Faithfulness:** تفسيرات LIME/SHAP موثقة باختبار الحذف + تفسير عربي مبسط مع تنبيه عدم اليقين.
            5. **الامتثال القانوني:** متوافق مع قانون حماية البيانات الشخصية المصري **151/2020** وقانون مكافحة جرائم تقنية المعلومات **175/2018** (لا يتم نشر البيانات الخام أو فحص أنظمة حية).
            """
        )


if __name__ == "__main__":
    main()