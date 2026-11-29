"""Text perturbations for robustness testing (pure Python + numpy, no sklearn).

الغرض: نختبر هل الموديل بيتخدع لو نفس رسالة التصيّد اتكتبت بشكل مختلف.
كل دالة: (text, rng) -> text. بتتطبّق على بيانات الاختبار بس، والتدريب بيفضل على نص نضيف.

مجموعتين:
  * إملائية (diacritics / tatweel / letter_variants / homoglyphs / combined_ortho):
    الـ normalizer المفروض يلغي تأثيرها بالكامل -> نقيسه بـ normalizer_invariance.
  * Arabizi (arabizi_50 / arabizi_full): كتابة العربي بحروف لاتينية وأرقام.
    مش ممكن الـ normalizer يرجّعها لعربي، فالمقياس هنا هو نزول أداء الموديل.
"""
import re
import zlib

import numpy as np

DIACRITICS = list("\u064E\u064F\u0650\u0652\u0651")  # فتحة، ضمة، كسرة، سكون، شدة
HOMOGLYPHS = {"ي": "\u06CC", "ك": "\u06A9", "ه": "\u06C1"}  # حروف متشابهة شكلًا (Unicode)

# Arabizi: بنختار عشوائياً من الاحتمالات الشائعة لكل حرف (3=ع، 7=ح، 5=خ، 2=ء/ق، 6=ط، 8=غ، 9=ق/ص).
# ده stress test مش transliteration دقيق: مفيش إضافة حركات (مثلاً "حسابك" -> "7sabk").
ARABIZI_MAP = {
    "ا": ["a"], "أ": ["a", "2"], "إ": ["e", "2"], "آ": ["aa"], "ء": ["2"],
    "ب": ["b"], "ت": ["t"], "ث": ["th", "s"], "ج": ["j", "g"], "ح": ["7"],
    "خ": ["5", "kh"], "د": ["d"], "ذ": ["z", "th"], "ر": ["r"], "ز": ["z"],
    "س": ["s"], "ش": ["sh", "ch"], "ص": ["9", "s"], "ض": ["d", "9"],
    "ط": ["6", "t"], "ظ": ["z", "6"], "ع": ["3"], "غ": ["8", "gh"], "ف": ["f"],
    "ق": ["2", "q", "9"], "ك": ["k"], "ل": ["l"], "م": ["m"], "ن": ["n"],
    "ه": ["h"], "ة": ["a", "h"], "و": ["w", "o"], "ي": ["y", "i"], "ى": ["a"],
    "ئ": ["e"], "ؤ": ["o"],
}
# كلمة عربية = حروف + تشكيل + تطويل (عشان التشكيل ما يقسمش الكلمة)
_ARABIC_RUN = re.compile("[\u0621-\u0652\u0670]+")


def stable_seed(seed: int, name: str) -> int:
    """seed ثابت بين كل التشغيلات (hash() بتاع Python بيتغير مع كل process)."""
    return seed * 1000 + zlib.crc32(name.encode("utf-8")) % 997


# ───────────── هجمات إملائية ─────────────

def inject_diacritics(text: str, rng, rate: float = 0.35) -> str:
    out = []
    for ch in str(text):
        out.append(ch)
        if "\u0621" <= ch <= "\u064A" and rng.random() < rate:
            out.append(str(rng.choice(DIACRITICS)))
    return "".join(out)


def inject_tatweel(text: str, rng, rate: float = 0.30) -> str:
    out = []
    chars = list(str(text))
    for i, ch in enumerate(chars):
        out.append(ch)
        if (
            "\u0628" <= ch <= "\u064A"
            and ch not in "ادذرزو"
            and i + 1 < len(chars)
            and "\u0621" <= chars[i + 1] <= "\u064A"
            and rng.random() < rate
        ):
            out.append("\u0640")
    return "".join(out)


def swap_variants(text: str, rng, rate: float = 0.50) -> str:
    swaps = {"ا": "أ", "ي": "ى", "ة": "ه"}
    return "".join(swaps[c] if c in swaps and rng.random() < rate else c for c in str(text))


def inject_homoglyphs(text: str, rng, rate: float = 0.50) -> str:
    return "".join(HOMOGLYPHS[c] if c in HOMOGLYPHS and rng.random() < rate else c for c in str(text))


def combined_ortho(text: str, rng) -> str:
    """الأربع هجمات الإملائية فوق بعض (تطويل -> تشكيل -> تبديل أشكال -> homoglyphs)."""
    t = inject_tatweel(text, rng)
    t = inject_diacritics(t, rng)
    t = swap_variants(t, rng)
    return inject_homoglyphs(t, rng)


# ───────────── Arabizi ─────────────

def arabizi(text: str, rng, rate: float = 0.5) -> str:
    """كل كلمة عربية بتتحوّل لـ Arabizi باحتمال `rate`. الروابط والحروف اللاتينية الأصلية ما بتتلمسش."""

    def _convert(match: re.Match) -> str:
        if rng.random() >= rate:
            return match.group(0)
        out = []
        for ch in match.group(0):
            opts = ARABIZI_MAP.get(ch)  # التشكيل/التطويل مش في الـ map فبيتشال
            if opts:
                out.append(opts[0] if len(opts) == 1 else opts[int(rng.integers(len(opts)))])
        return "".join(out)

    return _ARABIC_RUN.sub(_convert, str(text))


ATTACKS = {
    "clean": lambda s, rng: s,
    "diacritics": inject_diacritics,
    "tatweel": inject_tatweel,
    "letter_variants": swap_variants,
    "homoglyphs": inject_homoglyphs,
    "combined_ortho": combined_ortho,
    "arabizi_50": lambda s, rng: arabizi(s, rng, 0.5),
    "arabizi_full": lambda s, rng: arabizi(s, rng, 1.0),
}

# الهجمات اللي الـ normalizer المفروض يلغيها تماماً
NORMALIZABLE = ("diacritics", "tatweel", "letter_variants", "homoglyphs", "combined_ortho")


if __name__ == "__main__":
    demo = "عاجل: يرجى تحديث بيانات حسابك البنكي عبر الرابط http://verify-bank.example.com"
    for name, fn in ATTACKS.items():
        print(f"{name:16s} {fn(demo, np.random.default_rng(stable_seed(0, name)))}")
