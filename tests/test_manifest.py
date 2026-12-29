"""Integrity of the committed split manifest, with no dataset needed.

The manifest is the contract between the data, the notebooks and the app: if it drifts, every number in
results/ stops being reproducible. These tests fail loudly instead.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "split_manifest.csv"
META = ROOT / "configs" / "split_manifest.meta.json"


def load():
    return pd.read_csv(MANIFEST), json.loads(META.read_text(encoding="utf-8"))


def test_columns():
    df, meta = load()
    assert list(df.columns) == ["raw_id", "group_id", "y", "char_len"] + [
        f"fold_s{s}" for s in meta["seeds"]
    ]


def test_counts_match_meta():
    df, meta = load()
    assert len(df) == meta["n_final"]
    assert int(df["y"].sum()) == meta["phishing"]
    assert int((df["y"] == 0).sum()) == meta["legit"]
    assert df["raw_id"].is_unique
    assert df["char_len"].min() > 0


def test_every_seed_has_complete_folds():
    df, meta = load()
    for s in meta["seeds"]:
        folds = df[f"fold_s{s}"]
        assert folds.notna().all()
        assert set(folds.unique()) == set(range(meta["n_folds"]))


def test_near_duplicate_groups_never_straddle_folds():
    df, meta = load()
    for s in meta["seeds"]:
        per_group = df.groupby("group_id")[f"fold_s{s}"].nunique()
        assert int(per_group.max()) == 1
