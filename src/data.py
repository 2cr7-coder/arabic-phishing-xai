import re
import pandas as pd
from .config import RAW_CSV, TEXT_COL, LABEL_COL, PHISH_TOKEN

_MARKS = re.compile(r"[\u064B-\u0652\u0640]")   # تشكيل + تطويل
_ALEF = re.compile(r"[إأآ]")
_SPACES = re.compile(r"\s+")


def normalize_ar(text) -> str:
    t = _MARKS.sub("", str(text))
    t = _ALEF.sub("ا", t).replace("ى", "ي")
    return _SPACES.sub(" ", t).strip()


def load_raw() -> pd.DataFrame:
    """يرجّع: raw_id, text, norm, y, char_len. الدالة الوحيدة اللي تقرأ الـ CSV."""
    df = pd.read_csv(RAW_CSV)
    for c in (TEXT_COL, LABEL_COL):
        if c not in df.columns:
            raise KeyError(f"العمود {c!r} مش موجود. الأعمدة: {df.columns.tolist()}")

    df["raw_id"] = range(len(df))
    labels = df[LABEL_COL].astype(str).str.strip()
    is_phish = labels.str.contains(PHISH_TOKEN, case=False, regex=False)
    is_legal = labels.str.contains("Legal", case=False, regex=False)
    if not (is_phish ^ is_legal).all():
        bad = labels[~(is_phish ^ is_legal)].head(5).tolist()
        raise ValueError(f"تسميات مش Phish ولا Legal: {bad}")
    df["y"] = is_phish.astype(int)

    n_null = int(df[TEXT_COL].isna().sum())
    if n_null:
        print(f"[warn] حذف {n_null} صف نصه فاضي")
        df = df[df[TEXT_COL].notna()].copy()

    df["text"] = df[TEXT_COL].astype(str)
    df["norm"] = df["text"].map(normalize_ar)
    df["char_len"] = df["text"].str.len()
    return df[["raw_id", "text", "norm", "y", "char_len"]].reset_index(drop=True)