# Arabic Phishing XAI 


## Arabic preprocessing (`src/preprocess/`)

```python
from src.preprocess import normalize_arabic
normalize_arabic("عَـــاجِل: حسابُكَ سيُغلَق ٢٤ ساعة")   # 'عاجل: حسابك سيغلق 24 ساعه'
```

`normalize_arabic` does: NFKC, invisible-char removal, diacritics/tatweel removal, alef/hamza/yaa/taa-marbuta
unification, Persian/Urdu look-alike letters (ی ک ہ), Arabic-Indic digits, Arabic punctuation, whitespace.
Each step has its own function and a keyword flag (e.g. `taa_marbuta=False`) for ablations.

> `src/data.normalize_ar` is intentionally left unchanged: `src/splits.py` uses it for exact-duplicate removal and
> near-duplicate grouping, so changing it would change `configs/split_manifest.csv` for everyone.

## Robustness testing

```bash
python -m pytest tests -v                      # unit tests (no dataset needed)
python -m src.eval.normalizer_invariance       # does normalize(attack(x)) == normalize(x)?  (no dataset needed)
python -m src.eval.robustness                  # model stress test (needs data/raw/dataset.csv)
```

Attacks live in `src/eval/attacks.py`: diacritics, tatweel, letter variants, homoglyphs, combined orthographic,
and Arabizi (`arabizi_50`, `arabizi_full`).
