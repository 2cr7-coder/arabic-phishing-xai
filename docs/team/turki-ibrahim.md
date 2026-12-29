# تركي إبراهيم — LLMs و Few-Shot و Synthetic Data

## الدور
خط توليد بيانات عربية بالـ LLM بنفس الأطوال للفئتين، فلترة الجودة والحكم الأعمى، التقييم، الرسومات،
والعرض.

## اللي اتعمل (كوميت `e09f975`، 4 ديسمبر 2026، مدموج في `d03f8fa` عن طريق PR #3)
| الحاجة | الملف |
|---|---|
| التصنيف والـ prompts والـ providers وفلترة الجودة | `src/augment/` |
| اختيار الـ seeds، التوليد، الفلترة، التقييم، الرسومات | `notebooks/08_select_seeds.py` … `notebooks/12_figures.py` |
| التقرير والخطة والشرح | `docs/synthetic_augmentation/REPORT.md`, `PLAN.md`, `README.md` |
| العرض | `presentation/` (`preview.html` هو المبني، `project/` هو المصدر) |
| الأرقام والرسومات | `results/eval_results.json`, `results/filter_report.json`, `results/figures/`, `results/top_words*.txt` |
| البايبلاين على ويندوز | `run_pipeline.ps1` |
| تستات (من غير أي API) | `tests/test_augment.py` |

## الحالة
مدموج في `main`. 2,571 رسالة اتولّدت، 1,672 اتحفظوا بعد الفلترة. الداتا الصناعية نفسها مش في الريبو
(مولّدة وقابلة لإعادة الإنتاج، ومحتاجة مفاتيح API).

## المتبقي (من `docs/team/contribution_turki.md`)
1. تجربة وزن أقل أو كمية أقل للصناعي (أو gpt-oss لوحده).
2. تقييم بشري لعينة 100 رسالة.
3. Structured LLM rationale baseline (مطلوب في الـ Proposal).
4. إعادة التقييم على `configs/split_manifest.csv` الموحد — الأرقام الحالية بـ StratifiedKFold،
   فهي مش قابلة للمقارنة المباشرة بأرقام باقي الفريق.
