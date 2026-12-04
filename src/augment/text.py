"""Shared Arabic text utilities (same normalisation as notebooks 01, 06, 07)."""
import re

TEXT_COL = "محتوى الإيميل"
LABEL_COL = "نوع الإيميل"

_DIACRITICS = re.compile(r"[ً-ْـ]")
_ALEF = re.compile("[إأآ]")
_SPACES = re.compile(r"\s+")
# "%2E" / "%2C" URL-encoding left in the raw data with the "%" stripped, e.g. "السيد  2E مايك".
_URL_ENC = {"2E": ".", "2C": "،"}
_URL_ENC_RE = re.compile(r"\s*\b(2E|2C)\b\s*")
_PLACEHOLDER_RE = re.compile(r"\[[^\[\]]{1,30}\]")


def norm(text) -> str:
    """Normalise Arabic for duplicate detection: strip diacritics/tatweel, unify alef and yaa, squash spaces."""
    t = _DIACRITICS.sub("", str(text))
    t = _ALEF.sub("ا", t).replace("ى", "ي")
    return _SPACES.sub(" ", t).strip()


def search_form(text) -> str:
    """norm() plus taa marbuta -> haa, for keyword matching that ignores ة/ه spelling."""
    return norm(text).replace("ة", "ه")


def clean_artifacts(text) -> str:
    """Repair the stripped URL-encoding in the raw dataset ("2E" -> ".", "2C" -> "،") and squash spaces."""
    t = _URL_ENC_RE.sub(lambda m: _URL_ENC[m.group(1)] + " ", str(text))
    return _SPACES.sub(" ", t).strip()


def label_of(raw_label) -> int:
    """1 = phishing, 0 = legitimate (labels look like 'Phish Email - 6' / 'Legal Email - 7')."""
    return int("Phish" in str(raw_label))


def strip_placeholders(text) -> str:
    """Remove [placeholder] tokens such as [رابط] so they can't act as a class shortcut in experiments."""
    return _SPACES.sub(" ", _PLACEHOLDER_RE.sub(" ", str(text))).strip()
