"""Phase 1: build the cleaned real dataset and pick few-shot seeds per category.

Outputs
  data/seeds/real_clean.csv  one row per unique real message (row_id = row in data/raw/dataset.csv)
  data/seeds/seeds.csv       (category, row_id) pairs usable as few-shot examples
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.augment.taxonomy import CATEGORIES, MIN_SEEDS  # noqa: E402
from src.augment.text import LABEL_COL, TEXT_COL, clean_artifacts, label_of, norm, search_form  # noqa: E402

# Adult/explicit chat exists among the legitimate messages; never use it as a seed.
EXPLICIT = re.compile(r"قضيب|جنس|عاري|عاريه|مهبل|ثدي|نيك|شهوه|القفص|سيدتي الصغيره|عشيقه")
# Yahoo/ad footers glued to some phishing emails ("ياهو! Platinum ...") make poor seeds.
AD_FOOTER = re.compile(r"ياهو!|Yahoo!|NCAA")

SEED_MIN_LEN, SEED_MAX_LEN = 30, 2500

df = pd.read_csv(ROOT / "data/raw/dataset.csv")
df["row_id"] = df.index
df["y"] = df[LABEL_COL].map(label_of)
df["text"] = df[TEXT_COL].map(clean_artifacts)
df["norm"] = df["text"].map(norm)
df["len"] = df["text"].str.len()

before = len(df)
real = df.drop_duplicates("norm").copy()
print(f"real messages: {before} -> {len(real)} after removing exact duplicates")
print(f"URL-encoding artifacts repaired in {int((df[TEXT_COL].astype(str) != df['text']).sum())} raw rows (2E/2C + spacing)")

out = ROOT / "data/seeds"
out.mkdir(parents=True, exist_ok=True)
real[["row_id", "y", "text", "len"]].to_csv(out / "real_clean.csv", index=False, encoding="utf-8")

real["search"] = real["text"].map(search_form)
usable = real[
    real["len"].between(SEED_MIN_LEN, SEED_MAX_LEN)
    & ~real["search"].str.contains(EXPLICIT)
    & ~real["text"].str.contains(AD_FOOTER)
]
print(f"usable as seeds (length {SEED_MIN_LEN}-{SEED_MAX_LEN}, no explicit content, no ad footer): {len(usable)}")

rows = []
print(f"\n{'category':18s} {'class':6s} {'seeds':>6s}  mode")
curated_ids = {i for c in CATEGORIES for i in (c.seed_ids or ())}
for c in CATEGORIES:
    same_class = usable[usable["y"] == c.label]
    if c.seed_ids is not None:
        pool = same_class[same_class["row_id"].isin(c.seed_ids)]
        missing = set(c.seed_ids) - set(pool["row_id"])
        if missing:
            print(f"  ! {c.key}: hand-picked seeds not usable (duplicate, wrong class or filtered): {sorted(missing)}")
        how = "hand-picked"
    elif c.seed_pattern is not None:
        # keyword pool, minus messages hand-assigned to another category
        pool = same_class[same_class["search"].str.contains(c.seed_pattern) & ~same_class["row_id"].isin(curated_ids)]
        how = "keyword"
    else:
        pool = same_class.iloc[0:0]
        how = "-"
    mode = "few-shot" if len(pool) >= MIN_SEEDS else "zero-shot"
    print(f"{c.key:18s} {('phish' if c.label else 'legit'):6s} {len(pool):6d}  {mode:9s} ({how})")
    if mode == "few-shot":
        rows += [{"category": c.key, "row_id": r} for r in pool["row_id"]]

seeds = pd.DataFrame(rows)
seeds.to_csv(out / "seeds.csv", index=False, encoding="utf-8")
print(f"\nwrote {len(seeds)} (category, seed) pairs from {seeds['row_id'].nunique()} distinct real messages")
