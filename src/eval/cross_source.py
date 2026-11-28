"""python -m src.eval.cross_source [--csv path/to/external.csv]

Evaluates trained models on an out-of-distribution challenge set (labeled
separately as handcrafted_challenge_test) OR an independent external CSV.
Specifically tests the two failure modes uncovered in our audit:
  1) Formal long legitimate Arabic emails with natural URLs
  2) Short phishing lures & Arabizi phishing attempts
"""
import argparse

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from ..config import REPORTS, SEEDS
from ..data import normalize_ar
from ..eval.controls import strip_stopwords
from ..splits import load_benchmark

CHALLENGE_SAMPLES = [
    # 6 Formal long legitimate Arabic emails WITH natural URLs (hard test for length/URL bias!)
    (0, "formal_legit_url", "السادة أعضاء هيئة التدريس والطلاب، نحيطكم علماً بأن جدول الامتحانات النهائية للفصل الدراسي الأول قد تم نشره على البوابة الرسمية للجامعة عبر الرابط https://portal.sut.edu.eg/exams يرجى مراجعة المواعيد بدقة والتواصل مع شؤون الطلاب في حال وجود أي تعارض."),
    (0, "formal_legit_url", "عزيزي العميل، نشكرك على تسوقك معنا. تم شحن طلبك رقم 48291 بنجاح ويمكنك متابعة حالة الشحنة ومراجعة الفاتورة الإلكترونية من خلال حسابك على موقعنا الرسمي https://orders.example-store.eg/track في أي وقت. مع خالص التحية، فريق خدمة العملاء."),
    (0, "formal_legit_url", "تأكيد حضور الاجتماع الأسبوعي: نود تذكيركم بموعد اجتماع مراجعة المشروع يوم الخميس الساعة العاشرة صباحاً في قاعة الاجتماعات الرئيسية، كما يمكنكم الاطلاع على جدول الأعمال والمستندات المرفقة عبر منصة العمل https://docs.company.com/agenda/q4."),
    (0, "formal_legit_url", "عزيزي المشترك، تم تجديد اشتراكك الشهري في باقة الإنترنت المنزلي بنجاح وتم خصم قيمة الفاتورة المعتادة. للاطلاع على تفاصيل الاستهلاك وتحميل إيصال السداد يرجى زيارة تطبيق الخدمة أو صفحة الفواتير https://billing.telecom.eg/invoices."),
    (0, "formal_legit_url", "تهنئة من إدارة الموارد البشرية: يسرنا دعوتكم لحضور ورشة العمل التدريبية حول الأمن السيبراني وحماية البيانات يوم الثلاثاء القادم. للتسجيل وتأكيد الحضور يرجى استخدام نموذج التدريب الداخلي على https://intranet.org.eg/training."),
    (0, "formal_legit_url", "مرحباً أحمد، أرسلت لك النسخة المحدثة من التقرير الفني والملفات المرجعية على المستودع المشترك https://github.com/example/project-docs يرجى مراجعة القسم الثالث وإضافة ملاحظاتك قبل نهاية الأسبوع. تحياتي."),
    # 4 Short urgent Arabic phishing lures (hard test against short-text = legit bias!)
    (1, "short_arabic_phish", "تم إيقاف حسابك البنكي مؤقتاً، يرجى تأكيد الهوية فوراً عبر http://192.168.10.5/verify"),
    (1, "short_arabic_phish", "مبروك ربحت جائزة مالية 50000 جنيه، اضغط هنا لاستلام المبلغ http://claim-prize-eg.xyz/win"),
    (1, "short_arabic_phish", "تنبيه عاجل: محاولة دخول غير مصرح بها على بريدك، حدث كلمة المرور الآن bit.ly/reset-pass-now"),
    (1, "short_arabic_phish", "يرجى إرسال رمز التحقق OTP لتحديث محفظتك الإلكترونية وتجنب إغلاق الحساب خلال ساعة."),
    # 2 Arabizi phishing attempts (explicitly tests non-Arabic-script gap!)
    (1, "arabizi_phish", "3agel: hesabak fel bank et2afal, edkhol hena http://bank-misr-login.info/update 3ashan tefakk el7azr"),
    (1, "arabizi_phish", "Mabrook! Kesebt 10000 EGP, eb3at rakam el kora we el OTP 3ala el link da"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Optional external CSV with text & label columns")
    args = parser.parse_args()

    df = load_benchmark()
    fold = df[f"fold_s{SEEDS[0]}"]
    tr = df[fold != 0]

    # Train 2 clean pipelines: with stopwords vs without stopwords
    pipes = {
        "LogReg_norm": make_pipeline(TfidfVectorizer(min_df=2, sublinear_tf=True), LogisticRegression(max_iter=1000, class_weight="balanced")).fit(tr["norm"], tr["y"]),
        "SVM_norm_nostop": make_pipeline(TfidfVectorizer(min_df=2, sublinear_tf=True), LinearSVC(class_weight="balanced")).fit(tr["norm"].map(strip_stopwords), tr["y"]),
        "SVM_char3_5": make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True), LinearSVC(class_weight="balanced")).fit(tr["norm"], tr["y"]),
    }

    if args.csv:
        ext = pd.read_csv(args.csv)
        eval_df = pd.DataFrame({
            "y": ext["label"].astype(int),
            "category": "external_csv",
            "text": ext["text"].astype(str),
        })
    else:
        eval_df = pd.DataFrame(CHALLENGE_SAMPLES, columns=["y", "category", "text"])

    eval_df["norm"] = eval_df["text"].map(normalize_ar)
    eval_df["clean"] = eval_df["norm"].map(strip_stopwords)

    print(f"=== Out-of-Distribution / Challenge Evaluation (n={len(eval_df)}) ===")
    for name, pipe in pipes.items():
        inp = eval_df["clean"] if "nostop" in name else eval_df["norm"]
        pred = pipe.predict(inp)
        acc = accuracy_score(eval_df["y"], pred)
        mf1 = f1_score(eval_df["y"], pred, average="macro", zero_division=0)
        print(f"\n[{name}] Overall Acc={acc:.3f} | Macro-F1={mf1:.3f}")
        tmp = eval_df.assign(pred=pred, ok=(pred == eval_df["y"]))
        print(tmp.groupby("category")[["y", "ok"]].agg(n=("y", "count"), correct=("ok", "sum")))

    REPORTS.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(REPORTS / "cross_source_challenge_cases.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()