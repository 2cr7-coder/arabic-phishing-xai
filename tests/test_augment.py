"""Offline tests (no API calls): text cleaning, JSON parsing, prompts, leakage filter, length rule."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.augment.evaluation import best_length_rule, leak_free, subset_accuracy
from src.augment.prompts import generation_prompt, judge_prompt
from src.augment.providers import _parse_json
from src.augment.taxonomy import CATEGORIES, CATEGORY_BY_KEY, LENGTH_BY_KEY, target_per_cell
from src.augment.text import clean_artifacts, label_of, norm, search_form, strip_placeholders


def test_norm_unifies_alef_yaa_and_strips_diacritics():
    assert norm("أَحْـــمَد  إلى") == "احمد الي"


def test_search_form_ignores_taa_marbuta():
    assert search_form("جائزة") == search_form("جائزه")


def test_clean_artifacts_repairs_stripped_url_encoding():
    assert clean_artifacts("أنا السيد  2E مايك أتو  2C مدير") == "أنا السيد. مايك أتو، مدير"


def test_clean_artifacts_keeps_real_numbers():
    assert clean_artifacts("سأمنحك 20٪ من المبلغ") == "سأمنحك 20٪ من المبلغ"


def test_label_of():
    assert label_of("Phish Email - 6") == 1 and label_of("Legal Email - 7") == 0


def test_strip_placeholders():
    assert strip_placeholders("اضغط على [رابط] خلال [تاريخ].") == "اضغط على خلال ."


def test_parse_json_handles_fences_and_stray_text():
    assert _parse_json('```json\n{"messages": ["أ"]}\n```') == {"messages": ["أ"]}
    assert _parse_json('إليك النتيجة: {"messages": ["ب"]} شكرًا') == {"messages": ["ب"]}
    assert _parse_json("not json") is None
    assert _parse_json('["a"]') is None  # top level must be an object


def test_generation_prompt_carries_count_length_and_seeds():
    p = generation_prompt(CATEGORY_BY_KEY["account_alert"], LENGTH_BY_KEY["short"], 7, ["مثال حقيقي"])
    assert "7" in p and "40" in p and "200" in p and "مثال حقيقي" in p


def test_legit_prompt_forbids_credential_requests():
    p = generation_prompt(CATEGORY_BY_KEY["bank_notice"], LENGTH_BY_KEY["long"], 5, [])
    assert "سليمة" in p and "كلمات مرور" in p


def test_judge_prompt_lists_every_id():
    p = judge_prompt([("m0", "نص"), ("m1", "نص آخر")])
    assert "[id=m0]" in p and "[id=m1]" in p


def test_categories_cover_both_classes():
    assert {c.label for c in CATEGORIES} == {0, 1}
    assert target_per_cell(1, 1800) == 100  # 6 phishing categories x 3 lengths


def test_leak_free_drops_synthetic_seeded_from_test_rows():
    syn = pd.DataFrame({"seed_ids": ["[1, 2]", "[3]", "[]", "[5, 9]"]})
    kept = leak_free(syn, [2, 9])
    assert kept["seed_ids"].tolist() == ["[3]", "[]"]


def test_best_length_rule_finds_perfect_split_in_either_direction():
    assert best_length_rule([10, 20, 300, 400], [0, 0, 1, 1])[0] == 1.0
    assert best_length_rule([10, 20, 300, 400], [1, 1, 0, 0])[0] == 1.0


def test_subset_accuracy():
    assert subset_accuracy([0, 1, 1], [0, 0, 1], [True, True, False]) == (1, 2)
