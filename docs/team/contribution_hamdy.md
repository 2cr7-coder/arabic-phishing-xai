# مساهمة حمدي سامح (Arabic NLP & Normalization)

## اللي اتسلّم
- src/preprocess/arabic_normalizer.py: normalizer كامل بدون مكتبات خارجية، وكل خطوة ليها flag للـ ablation.
- src/eval/attacks.py: 8 هجمات (تشكيل، تطويل، تبديل أشكال، homoglyphs، combined، Arabizi) بـ seeds ثابتة.
- src/eval/normalizer_invariance.py و src/eval/robustness.py (pipelines strong_*).
- tests/ و docs/arabic_preprocessing.md.

## تقييم
- قوي: التصميم المنظم، الاختبارات، معالجة الحروف الفارسية الشبيهة، وعدم تعديل normalize_ar القديم (حماية split_manifest).
- ملاحظة: جزء من نزول raw_word تحت التشكيل سببه tokenizer الكلمات الافتراضي.
- Arabizi مش بيتحل بالـ normalizer (بنقيس النزول بس).

## المتبقي على حمدي
1. نتايج ablation على الـ benchmark الموحد بـ 5 seeds.
2. نتايج robustness بـ strong_* مع تفسير.
3. قائمة خصائص الروابط من الأبحاث لعبد الرحمن.
4. تقرير قصير للدكتورة.
