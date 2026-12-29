import sys
from pathlib import Path

# طباعة العربي على ويندوز
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "dataset.csv"
MANIFEST = ROOT / "configs" / "split_manifest.csv"
MANIFEST_META = ROOT / "configs" / "split_manifest.meta.json"
# results/ هو النسخة اللي بتتحفظ في git، والجداول بتتكتب في results/tables/ عشان التطبيق
# يلاقيها بعد أي clone. مجلد reports/ بقى scratch محلي ومش بيتحفظ.
RESULTS = ROOT / "results"
REPORTS = RESULTS / "tables"

TEXT_COL = "محتوى الإيميل"
LABEL_COL = "نوع الإيميل"
PHISH_TOKEN = "Phish"

SEEDS = [0, 1, 2, 3, 4]
N_FOLDS = 5                 # fold 0 = test (~20%)
NEAR_DUP_THRESHOLD = 90     # fuzz.ratio
LENGTH_THRESHOLD = 205      # للتقرير فقط: نفس رقم results/eval_results.json (0.9803)