"""Helpers for leakage-safe evaluation of the augmented training set."""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

LONG = 200  # the threshold notebook 02 found; "long" = more than 200 characters


def make_model():
    """Same classifier as notebooks 03/04: character 2-5 grams + balanced logistic regression."""
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def seed_set(seed_ids_json: str) -> set[int]:
    return set(json.loads(seed_ids_json)) if isinstance(seed_ids_json, str) and seed_ids_json else set()


def leak_free(synth: pd.DataFrame, test_row_ids) -> pd.DataFrame:
    """Drop synthetic messages whose few-shot seeds include any real message in the test fold.

    The Few-Shot augmentation paper generated 10 variants per real message and then split at
    random, so a test message's own variants could sit in training. This rules that out.
    """
    test = set(int(i) for i in test_row_ids)
    mask = synth["seed_ids"].map(lambda s: not (seed_set(s) & test))
    return synth[mask.to_numpy()]


def best_length_rule(lengths, y) -> tuple[float, int, str]:
    """Best accuracy of a one-threshold rule on length alone (either direction), as in notebook 02."""
    lengths, y = np.asarray(lengths), np.asarray(y)
    best = (0.0, 0, ">")
    for t in np.unique(np.quantile(lengths, np.linspace(0.01, 0.99, 197)).round()):
        for direction in (">", "<="):
            pred = (lengths > t) if direction == ">" else (lengths <= t)
            acc = float((pred.astype(int) == y).mean())
            if acc > best[0]:
                best = (acc, int(t), direction)
    return best


def subset_accuracy(y, pred, mask) -> tuple[int, int]:
    """(correct, total) on the rows selected by mask."""
    m = np.asarray(mask)
    return int((np.asarray(pred)[m] == np.asarray(y)[m]).sum()), int(m.sum())
