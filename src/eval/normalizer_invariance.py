"""python -m src.eval.normalizer_invariance

مقياس مباشر للـ normalizer (من غير ما نحتاج موديل): لكل هجمة إملائية، كام % من
النصوص بترجع بالظبط لنفس النص المعياري بعد التنظيف؟
    invariant  <=>  normalize(attack(x)) == normalize(x)
بيقارن الـ normalizer القديم (src.data.normalize_ar) بالجديد (normalize_arabic).
100% معناها إن الهجمة دي ما بتأثرش على الموديل أصلاً (لأن النص بعد التنظيف نفسه).

بيستخدم الداتا الحقيقية لو موجودة في data/raw/dataset.csv، وإلا بيستخدم جمل تجريبية.
"""
import numpy as np
import pandas as pd

from ..config import RAW_CSV, SEEDS
from ..data import normalize_ar as normalize_legacy
from ..preprocess import normalize_arabic
from .attacks import ATTACKS, NORMALIZABLE, stable_seed

SAMPLES = [
    "عاجل: يرجى تحديث بيانات حسابك البنكي خلال ٢٤ ساعة وإلا سيتم إيقاف الخدمة https://verify-bank.example.com",
    "السادة أعضاء هيئة التدريس، نحيطكم علماً بأن جدول الامتحانات النهائية تم نشره على البوابة الرسمية للجامعة.",
    "مبروك! لقد ربحت جائزة قيمتها ١٠٠٠٠ دولار، أرسل بياناتك الشخصية ورقم بطاقتك للمطالبة بها.",
    "تم شحن طلبك رقم 48291 بنجاح، يمكنك متابعة حالة الشحنة من خلال حسابك على موقعنا الرسمي.",
    "تنبيه أمني: تم تسجيل دخول مشبوه إلى حسابك من جهاز غير معروف، اضغط هنا لتأكيد هويتك فوراً.",
    "نذكّركم بموعد اجتماع مراجعة المشروع يوم الخميس الساعة العاشرة صباحاً في قاعة الاجتماعات الرئيسية.",
    "عزيزي العميل، مؤسستنا المالية تطلب منك تأكيد كلمة المرور ورمز التحقق لتفادي تجميد المحفظة الإلكترونية.",
    "يسعدنا إبلاغكم بقبولكم في برنامج المنح الدراسية، يرجى مراجعة شؤون الطلاب لاستكمال الإجراءات.",
]


def load_texts() -> list[str]:
    if RAW_CSV.exists():
        from ..data import load_raw

        return load_raw()["text"].tolist()
    print("[info] data/raw/dataset.csv مش موجود، هستخدم جمل تجريبية.\n")
    return SAMPLES


def invariance_rate(norm_fn, attack_fn, texts, seed: int, name: str) -> float:
    rng = np.random.default_rng(stable_seed(seed, name))
    ok = sum(norm_fn(attack_fn(t, rng)) == norm_fn(t) for t in texts)
    return ok / len(texts)


def main():
    texts = load_texts()
    rows = []
    for name in NORMALIZABLE:
        for label, fn in (("legacy normalize_ar", normalize_legacy), ("new normalize_arabic", normalize_arabic)):
            rates = [invariance_rate(fn, ATTACKS[name], texts, s, name) for s in SEEDS]
            rows.append({"attack": name, "normalizer": label, "invariant_%": round(100 * float(np.mean(rates)), 1)})
    res = pd.DataFrame(rows).pivot(index="attack", columns="normalizer", values="invariant_%").loc[list(NORMALIZABLE)]
    print(f"=== Normalizer invariance (n={len(texts)} texts, mean of {len(SEEDS)} seeds) ===")
    print(res.to_string())


if __name__ == "__main__":
    main()
