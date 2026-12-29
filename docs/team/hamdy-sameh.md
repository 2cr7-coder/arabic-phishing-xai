# حمدي سامح — Arabic NLP والتطبيع

## الدور
التطبيع العربي (تشكيل، تطويل، ألف/همزة/ياء، الحروف الشبيهة، الأرقام)، وهجمات التحايل الكتابي،
واختبارات الثبات والمقاومة.

## اللي اتعمل (كوميت `d6f2895`، 29 نوفمبر 2026، مدموج في `97f4bf9` عن طريق PR #2)
| الحاجة | الملف |
|---|---|
| normalizer كامل بدون مكتبات خارجية، وكل خطوة ليها flag للـ ablation | `src/preprocess/arabic_normalizer.py` |
| 8 هجمات (تشكيل، تطويل، تبديل أشكال، homoglyphs، combined، Arabizi) بـ seeds ثابتة | `src/eval/attacks.py` |
| قياس الثبات تحت التطبيع | `src/eval/normalizer_invariance.py` |
| pipelines `strong_*` جوه تقييم المقاومة | `src/eval/robustness.py` |
| تستات | `tests/test_arabic_normalizer.py`, `tests/conftest.py` |
| الشرح | `docs/arabic_preprocessing.md` |
| الأدلة (كونسول) | `docs/evidence/hamdy_invariance.txt`, `docs/evidence/robustness_diff.txt` |

`normalize_ar` القديمة ما اتلمستش، فالـ split_manifest فضل زي ما هو.

## الحالة
مدموج في `main`. التستات بتاعته بتشتغل من غير داتا (`pytest tests -q`).

## ملاحظات المراجعة
- قوي: التصميم المنظم، الاختبارات، ومعالجة الحروف الفارسية الشبيهة، و`normalize_ar` القديمة ما اتلمستش.
- جزء من نزول `raw_word` تحت التشكيل سببه tokenizer الكلمات الافتراضي، مش الـ normalizer نفسه.
- Arabizi مش بيتحل بالـ normalizer (بنقيس النزول بس).

## المتبقي
1. نتايج ablation على الـ benchmark الموحد بـ 5 seeds.
2. نتايج robustness بـ `strong_*` مع تفسير.
3. قائمة خصائص الروابط من الأبحاث لعبد الرحمن.
4. تقرير قصير للدكتورة.

لوج الكونسول الكبير (`reports/hamdy_pytest.txt`، 77 كيلو) اتشال في التنضيف ده؛ النتيجة نفسها موجودة
في التستات اللي بتتشغل بأمر واحد.
