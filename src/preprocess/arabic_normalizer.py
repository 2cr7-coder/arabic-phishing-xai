"""Arabic text normalizer  (src/preprocess/arabic_normalizer.py)

مكان واحد لتنظيف النص العربي قبل التدريب أو التنبؤ. مفيش اعتماد على أي مكتبة
خارجية (stdlib بس).

الاستخدام:
    from src.preprocess import normalize_arabic
    normalize_arabic("عَـــاجِل: حسابُكَ سيُغلَق ٢٤ ساعة")   # -> "عاجل: حسابك سيغلق 24 ساعه"

    # مع sklearn:
    TfidfVectorizer(preprocessor=normalize_arabic)

    # إيقاف خطوة معيّنة (للـ ablation):
    normalize_arabic(text, taa_marbuta=False)

كل خطوة ليها دالة لوحدها (remove_diacritics, normalize_alef, ...)، و
`normalize_arabic` بتجمعها بالترتيب الصح. النتيجة idempotent:
normalize_arabic(normalize_arabic(x)) == normalize_arabic(x).

ملاحظة: التوحيد ده lossy عن قصد (ة->ه، ى->ي، ؤ->و، ئ->ي). الهدف إن أي تحايل
إملائي يرجّع لنفس الشكل المعياري، مش إننا نحافظ على الإملاء الأصلي. لو محتاجين
النص الأصلي للعرض (مثلاً في تفسير XAI) نحتفظ بالعمود الأصلي `text`.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# ───────────────────────────── الثوابت ─────────────────────────────

# التشكيل: فتحتان…سكون (064B-0652) + علامات تانية (0653-065F: مدّة، همزة فوق/تحت…)
# + الألف الخنجرية (0670)
_DIACRITICS = re.compile("[\u064B-\u065F\u0670]")
# علامات الضبط القرآنية (06D6-06ED)
_QURANIC_MARKS = re.compile("[\u06D6-\u06ED]")
_TATWEEL = re.compile("\u0640")

# حروف غير مرئية بتتستخدم لكسر الكلمات من غير ما العين تلاحظ:
# soft-hyphen، ALM، zero-width (ZWSP/ZWNJ/ZWJ/LRM/RLM)، bidi controls، word-joiner، BOM
_INVISIBLE = re.compile(
    "[\u00AD\u061C\u200B-\u200F\u202A-\u202E\u2060-\u2064\u2066-\u2069\uFEFF]"
)
_SPACES = re.compile(r"\s+")

# أ إ آ ٱ ٲ ٳ  ->  ا
_ALEF_MAP = {ord(c): "ا" for c in "\u0623\u0625\u0622\u0671\u0672\u0673"}
# ؤ -> و ، ئ -> ي  (كرسي الهمزة)
_HAMZA_MAP = {ord("\u0624"): "و", ord("\u0626"): "ي"}
# ى (ألف مقصورة) -> ي
_YAA_MAP = {ord("\u0649"): "ي"}
# ة -> ه
_TAA_MARBUTA_MAP = {ord("\u0629"): "ه"}
# حروف فارسية/أردية شكلها قريب جداً من العربي (بتتستخدم كـ homoglyphs):
#   ی ې ۍ ێ ے ۓ -> ي  |  ک ڪ -> ك  |  ہ ھ ە ۀ ۂ ۃ -> ه
_LOOKALIKE_MAP = {
    **{ord(c): "ي" for c in "\u06CC\u06D0\u06CD\u06CE\u06D2\u06D3"},
    **{ord(c): "ك" for c in "\u06A9\u06AA"},
    **{ord(c): "ه" for c in "\u06C1\u06BE\u06D5\u06C0\u06C2\u06C3"},
}
# أرقام هندية (٠-٩) وفارسية (۰-۹) -> 0-9
_DIGIT_MAP = {
    **{0x0660 + i: str(i) for i in range(10)},
    **{0x06F0 + i: str(i) for i in range(10)},
}
# علامات ترقيم عربية -> ASCII
_PUNCT_MAP = {
    ord("\u060C"): ",",   # ،
    ord("\u061B"): ";",   # ؛
    ord("\u061F"): "?",   # ؟
    ord("\u066A"): "%",   # ٪
    ord("\u066B"): ".",   # ٫ (فاصلة عشرية)
    ord("\u066C"): ",",   # ٬ (فاصل الآلاف)
}


# ───────────────────────── دوال الخطوات الفردية ─────────────────────────

def _as_str(text) -> str:
    if text is None or (isinstance(text, float) and text != text):  # None / NaN
        return ""
    return str(text)


def remove_diacritics(text) -> str:
    """إزالة التشكيل + الألف الخنجرية + علامات الضبط القرآنية."""
    return _QURANIC_MARKS.sub("", _DIACRITICS.sub("", _as_str(text)))


def remove_tatweel(text) -> str:
    """إزالة التطويل (ـ)."""
    return _TATWEEL.sub("", _as_str(text))


def remove_invisible(text) -> str:
    """إزالة الحروف غير المرئية (zero-width / bidi / soft-hyphen / BOM)."""
    return _INVISIBLE.sub("", _as_str(text))


def normalize_alef(text) -> str:
    """أ إ آ ٱ -> ا"""
    return _as_str(text).translate(_ALEF_MAP)


def normalize_hamza(text) -> str:
    """الهمزة على كرسي: ؤ -> و ، ئ -> ي  (أ/إ بتتعالج في normalize_alef)."""
    return _as_str(text).translate(_HAMZA_MAP)


def normalize_yaa(text) -> str:
    """ى -> ي"""
    return _as_str(text).translate(_YAA_MAP)


def normalize_taa_marbuta(text) -> str:
    """ة -> ه"""
    return _as_str(text).translate(_TAA_MARBUTA_MAP)


def normalize_lookalikes(text) -> str:
    """الحروف الفارسية/الأردية المشابهة شكلاً: ی->ي ، ک->ك ، ہ->ه ..."""
    return _as_str(text).translate(_LOOKALIKE_MAP)


def normalize_digits(text) -> str:
    """الأرقام الهندية/الفارسية -> ASCII."""
    return _as_str(text).translate(_DIGIT_MAP)


def normalize_punctuation(text) -> str:
    """علامات الترقيم العربية (، ؛ ؟ ٪) -> ASCII."""
    return _as_str(text).translate(_PUNCT_MAP)


def normalize_spaces(text) -> str:
    """تقليص أي مسافات/أسطر متتالية لمسافة واحدة + strip."""
    return _SPACES.sub(" ", _as_str(text)).strip()


# ─────────────────────────── الـ pipeline الكامل ───────────────────────────

@lru_cache(maxsize=None)
def _letter_table(alef, hamza, yaa, taa_marbuta, lookalikes, digits, punctuation):
    table: dict[int, str] = {}
    if alef:
        table.update(_ALEF_MAP)
    if hamza:
        table.update(_HAMZA_MAP)
    if yaa:
        table.update(_YAA_MAP)
    if taa_marbuta:
        table.update(_TAA_MARBUTA_MAP)
    if lookalikes:
        table.update(_LOOKALIKE_MAP)
    if digits:
        table.update(_DIGIT_MAP)
    if punctuation:
        table.update(_PUNCT_MAP)
    return table


def normalize_arabic(
    text,
    *,
    nfkc: bool = True,
    invisible: bool = True,
    diacritics: bool = True,
    tatweel: bool = True,
    alef: bool = True,
    hamza: bool = True,
    yaa: bool = True,
    taa_marbuta: bool = True,
    lookalikes: bool = True,
    digits: bool = True,
    punctuation: bool = True,
    spaces: bool = True,
) -> str:
    """التنظيف الكامل. كل الخطوات شغالة افتراضياً؛ أوقف اللي مش عايزه بـ False.

    الترتيب:
      1. NFKC          يحوّل أشكال العرض (ﻋ ﺎ ﺟ ﻞ) والـ ligatures (ﻻ، ﷲ) لحروف عادية
      2. invisible     zero-width / bidi / soft-hyphen
      3. diacritics    تشكيل + ألف خنجرية + علامات قرآنية
      4. tatweel       ـ
      5. حروف          alef / hamza / yaa / taa_marbuta / lookalikes / digits / punctuation
      6. spaces        تقليص المسافات
    """
    t = _as_str(text)
    if nfkc:
        t = unicodedata.normalize("NFKC", t)
    if invisible:
        t = _INVISIBLE.sub("", t)
    if diacritics:
        t = _QURANIC_MARKS.sub("", _DIACRITICS.sub("", t))
    if tatweel:
        t = _TATWEEL.sub("", t)
    table = _letter_table(alef, hamza, yaa, taa_marbuta, lookalikes, digits, punctuation)
    if table:
        t = t.translate(table)
    if spaces:
        t = _SPACES.sub(" ", t).strip()
    return t
