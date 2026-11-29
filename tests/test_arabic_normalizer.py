"""python -m pytest tests/ -v"""
import numpy as np
import pytest

from src.data import normalize_ar as normalize_legacy
from src.eval.attacks import ARABIZI_MAP, ATTACKS, NORMALIZABLE, arabizi, stable_seed
from src.preprocess import (
    normalize_alef,
    normalize_arabic,
    normalize_digits,
    normalize_hamza,
    normalize_lookalikes,
    normalize_punctuation,
    normalize_taa_marbuta,
    normalize_yaa,
    remove_diacritics,
    remove_invisible,
    remove_tatweel,
)

SAMPLES = [
    "عاجل: يرجى تحديث بيانات حسابك البنكي خلال ٢٤ ساعة https://verify-bank.example.com",
    "السادة أعضاء هيئة التدريس، نحيطكم علماً بأن جدول الامتحانات تم نشره على البوابة الرسمية.",
    "مبروك! ربحت جائزة، أرسل رقم بطاقتك وكلمة المرور للمطالبة بها فوراً.",
    "إدارة المؤسسة تطلب منك تأكيد هويتك لتفادي إيقاف المحفظة الإلكترونية.",
    "رئيس مستشفى الجامعة يدعوكم لحضور مؤتمر الصحة يوم الخميس الساعة 10.",
]


# ───────── الخطوات الفردية ─────────

def test_remove_diacritics():
    assert remove_diacritics("مَرْحَبًا") == "مرحبا"
    assert remove_diacritics("هٰذا") == "هذا"           # ألف خنجرية
    assert remove_diacritics("ٱلْحَمْدُ") == "ٱلحمد"      # التشكيل بس، الألف ما بتتلمسش هنا


def test_remove_tatweel():
    assert remove_tatweel("عـــاجـــل") == "عاجل"


def test_alef_and_hamza():
    assert normalize_alef("أحمد إبراهيم آمن ٱلله") == "احمد ابراهيم امن الله"
    assert normalize_hamza("مؤسسة رئيس") == "موسسة رييس"


def test_yaa_and_taa_marbuta():
    assert normalize_yaa("على مستشفى") == "علي مستشفي"
    assert normalize_taa_marbuta("مدرسة") == "مدرسه"


def test_lookalikes():
    assert normalize_lookalikes("ی ک ہ ھ") == "ي ك ه ه"


def test_digits_and_punctuation():
    assert normalize_digits("٢٠٢٥ ۱۲۳") == "2025 123"
    assert normalize_punctuation("نعم، لا؟ ٥٪") == "نعم, لا? ٥%"


def test_invisible_chars():
    assert remove_invisible("ع\u200bا\u200cج\u200dل\u200f") == "عاجل"
    assert normalize_arabic("ح\u00adساب\ufeff") == "حساب"


def test_presentation_forms_and_ligatures():
    assert normalize_arabic("\uFECB\uFE8E\uFE9E\uFEDE") == "عاجل"   # ﻋﺎﺞﻞ
    assert normalize_arabic("\uFDF2") == "الله"                      # ﷲ
    assert normalize_arabic("\uFEFB") == "لا"                        # ﻻ


# ───────── الـ pipeline ─────────

def test_full_pipeline():
    assert normalize_arabic("عَـــاجِل: حسابُكَ سيُغلَق ٢٤ ساعة") == "عاجل: حسابك سيغلق 24 ساعه"
    assert normalize_arabic("  كلمة \n\t  وكلمة  ") == "كلمه وكلمه"


def test_flags_turn_steps_off():
    assert normalize_arabic("مدرسة", taa_marbuta=False) == "مدرسة"
    assert normalize_arabic("أحمد", alef=False) == "أحمد"
    assert normalize_arabic("٢٠٢٥", digits=False) == "٢٠٢٥"
    assert normalize_arabic("مَرْحَبًا", diacritics=False) == "مَرْحَبًا"


@pytest.mark.parametrize("bad", [None, float("nan"), ""])
def test_empty_inputs(bad):
    assert normalize_arabic(bad) == ""


def test_latin_urls_and_case_untouched():
    url = "http://Bank-Verify.com/login?id=7&x=A_b"
    assert normalize_arabic(url) == url
    assert normalize_arabic(f"افتح {url} الآن") == f"افتح {url} الان"


@pytest.mark.parametrize("text", SAMPLES)
def test_idempotent(text):
    once = normalize_arabic(text)
    assert normalize_arabic(once) == once


def test_legacy_parity_when_new_steps_off():
    """لو قفلنا الخطوات الجديدة، النتيجة لازم تطابق normalize_ar القديم (ضمان إننا ما كسرناش حاجة)."""
    legacy_like = dict(
        nfkc=False, invisible=False, hamza=False, taa_marbuta=False,
        lookalikes=False, digits=False, punctuation=False,
    )
    for text in SAMPLES + ["قَالَ لِي: مُرْحَبًا يـا صَدِيقِي"]:
        assert normalize_arabic(text, **legacy_like) == normalize_legacy(text)


# ───────── مقاومة الهجمات الإملائية (الـ normalizer لازم يلغيها بالكامل) ─────────

@pytest.mark.parametrize("attack", NORMALIZABLE)
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("text", SAMPLES)
def test_orthographic_attacks_are_neutralized(attack, seed, text):
    rng = np.random.default_rng(stable_seed(seed, attack))
    attacked = ATTACKS[attack](text, rng)
    assert normalize_arabic(attacked) == normalize_arabic(text)


# ───────── Arabizi ─────────

def test_arabizi_full_has_no_arabic_letters_and_keeps_urls():
    rng = np.random.default_rng(0)
    out = arabizi("حسابك على http://verify-bank.example.com", rng, rate=1.0)
    assert not any("\u0621" <= c <= "\u064A" for c in out)
    assert "http://verify-bank.example.com" in out


def test_arabizi_rate_zero_is_identity():
    rng = np.random.default_rng(0)
    assert arabizi(SAMPLES[0], rng, rate=0.0) == SAMPLES[0]


def test_arabizi_known_letters_use_expected_digits():
    assert ARABIZI_MAP["ح"] == ["7"] and ARABIZI_MAP["ع"] == ["3"] and ARABIZI_MAP["خ"][0] == "5"


def test_stable_seed_is_deterministic():
    # الـ hash() العادي بتاع Python بيتغيّر مع كل تشغيل؛ stable_seed لازم يفضل ثابت
    assert stable_seed(0, "homoglyphs") == stable_seed(0, "homoglyphs")
    assert stable_seed(1, "tatweel") != stable_seed(2, "tatweel")
