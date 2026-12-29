# أحمد نادر — ليد الفريق

## الدور
بنية الريبو، تنظيف الداتا والتقسيم، الـ baselines، تجارب تحيّز الطول، الـ XAI واختبار الصدق، تطبيق
Streamlit، والمراجعة والدمج لكل فرع.

## اللي اتعمل
| الحاجة | الملفات | الكوميت |
|---|---|---|
| بنية المشروع الأولية | `src/config.py`, `src/data.py`, `src/splits.py`, `README.md`, `.gitignore` | `103dbb0` (3 نوفمبر 2026) |
| التدقيق الجنائي والأساسيات | `src/audit.py`, `src/baselines.py`, `configs/dataset_audit.json` | `553573c`, `3223947` |
| سكريبتات تحيّز الطول | `notebooks/02_length_bias.py`, `notebooks/03_length_proof.py` | `2c69072` |
| التقطيع، أهم الخصائص، فحص Rethinking ونسخ Kanaan | `notebooks/04–07` | `33a56dc`, `45110e7` |
| الـ split manifest المثبّت | `configs/split_manifest.csv`, `configs/split_manifest.meta.json` | `f372ed9` |
| اختبار صدق التفسير بالحذف (LIME/SHAP) | `src/explain/faithfulness.py` | `06362ca` |
| ضوابط الطول والكلمات الوقف والـ char-ngram | `src/eval/controls.py` | `7445225` |
| التفسير العربي و RF ضد LR | `src/explain/arabic_rationale.py`, `src/explain/faithfulness_rf.py` (اتشال في التنضيف: كان نسخة حرفية من `faithfulness.py`) | `402bb79` |
| مقاومة التحايل والمقارنة مع مصدر تاني | `src/eval/robustness.py`, `src/eval/cross_source.py` | `87826c4`, `cb2b132` |
| تطبيق Streamlit | `app.py` | `1f74e44` |
| مرجع GAT اختياري (مش داخل الـ MVP) | `src/graph/`, `graph-requirements.txt` | `2a77dfa` (24 ديسمبر 2026) |
| مراجعة ودمج فرع حمدي | PR #2 | `97f4bf9` |
| مراجعة ودمج فرع تركي | PR #3 | `d03d8fa` |

## الحالة
شغله كله مدموج في `main`. `git log --author="Ahmed Nader"` بيرجّع 16 كوميت (13 بشغل + 3 دمج) باسم
واحد وبإيميلين بتوعه، ونفس الشخص. مفيش أحمد تاني في الريبو.

## المتبقي
1. الجداول التلاتة في `results/tables/` (الضوابط، المقاومة، صدق التفسير) موجودة في الريبو. إعادة
   توليدها محتاجة `data/raw/dataset.csv`، والداتا نفسها مش في الريبو (مش من حقنا ننشرها).
2. الـ graph benchmark (`src/graph/`) مش مقاس ومفيش رقم من الريبو جاي منه.
3. خصائص الروابط/HTML (شغل عبد الرحمن) لسه مش مدموجة، والتطبيق بيقول كده صريح.
