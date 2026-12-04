"""Prompt templates: few-shot generation and a blind, cross-model quality judge."""
from .taxonomy import PLACEHOLDERS, Category, LengthBucket

SEED_SNIPPET_CHARS = 600

GEN_SYSTEM = f"""أنت تساعد فريق بحث جامعي في بناء بيانات تدريب لنظام دفاعي يكشف رسائل الاحتيال الإلكتروني (التصيد) المكتوبة بالعربية.
الرسائل ستُستخدم فقط لتدريب وتقييم مصنِّف، ولن تُرسل لأي شخص.

قواعد ملزمة:
1. اكتب بالعربية الفصحى المعاصرة السليمة، بأسلوب طبيعي كما يكتبه الناس فعلًا.
2. التزم بنطاق الطول المطلوب لكل رسالة بدقة.
3. لا تستخدم أي رابط أو رقم هاتف أو بريد إلكتروني أو رقم حساب حقيقي. ضع مكانه عنصرًا نائبًا من هذه القائمة فقط: {"، ".join(PLACEHOLDERS)}.
4. لا تستخدم أسماء شركات أو بنوك أو جهات حقيقية؛ اخترع أسماء أو استخدم [اسم الشركة].
5. نوِّع: المرسِل، والسيناريو، والنبرة، وطريقة الافتتاح والختام. لا تبدأ رسالتين بنفس العبارة.
6. لا تضف أي شرح أو تعليق أو عنوان؛ فقط نص الرسائل.
7. أعد JSON فقط بهذا الشكل بالضبط: {{"messages": ["نص الرسالة الأولى", "نص الرسالة الثانية", ...]}}"""

# Arabic averages ~5.5 characters per word including the space; models follow word counts better.
def _words(chars: int) -> int:
    return max(5, round(chars / 5.5))


def generation_prompt(cat: Category, bucket: LengthBucket, n: int, seeds: list[str]) -> str:
    kind = "رسائل احتيال (تصيد)" if cat.label == 1 else "رسائل سليمة وحقيقية (ليست احتيالًا)"
    lines = [
        f"المطلوب: {n} {kind} من نوع «{cat.name_ar}».",
        f"وصف النوع: {cat.description}",
        "",
        f"الطول: كل رسالة بين {bucket.min_chars} و{bucket.max_chars} حرفًا "
        f"(تقريبًا {_words(bucket.min_chars)} إلى {_words(bucket.max_chars)} كلمة). هذا شرط أساسي.",
        "استخدم عنصرًا نائبًا واحدًا على الأقل (مثل [رابط] أو [رقم]) في نحو نصف الرسائل فقط، وليس كلها.",
    ]
    if cat.label == 0:
        lines.append("مهم: يجب أن تكون الرسائل سليمة فعلًا؛ لا تطلب كلمات مرور أو رموز تحقق أو تحويل أموال لجهة مجهولة.")
    if seeds:
        lines += ["", "أمثلة حقيقية من نفس الفئة (للفكرة والأسلوب فقط؛ لا تنسخ جملها ولا أسماءها):"]
        for i, s in enumerate(seeds, 1):
            snippet = s if len(s) <= SEED_SNIPPET_CHARS else s[:SEED_SNIPPET_CHARS] + " …"
            lines.append(f"مثال {i}: {snippet}")
    lines += ["", f'أعد JSON فقط، والمصفوفة messages يجب أن تحتوي على {n} رسائل منفصلة بالضبط: {{"messages": [...]}}']
    return "\n".join(lines)


JUDGE_SYSTEM = """أنت خبير في أمن المعلومات واللغة العربية. ستقيّم رسائل بريد إلكتروني عربية قد تكون احتيالًا (تصيدًا) أو سليمة.
لكل رسالة حدِّد:
- label: "phishing" إذا كانت تحاول خداع المستلم للحصول على مال أو بيانات أو نقرة على رابط ضار، وإلا "legitimate".
- realism: من 0 إلى 10، إلى أي مدى تبدو الرسالة حقيقية كأن إنسانًا أو جهة كتبتها فعلًا. راعِ: طبيعية اللغة، ودقة التفاصيل،
  واتساق السياق، والاستعجال أو الضغط إن وُجد، ومصداقية المرسِل، والتخصيص، وغياب الصياغة الآلية أو المكررة.
- fluent: true إذا كانت العربية الفصحى سليمة وطبيعية، وfalse إذا كان فيها أخطاء واضحة أو ترجمة ركيكة أو خلط لغات غير مبرر.
العناصر النائبة بين قوسين مربعين مثل [رابط] و[رقم] مقصودة؛ لا تخصم بسببها.
أعد JSON فقط: {"items": [{"id": "...", "label": "...", "realism": 0, "fluent": true}, ...]}"""


def judge_prompt(items: list[tuple[str, str]]) -> str:
    body = "\n\n".join(f"[id={mid}]\n{text}" for mid, text in items)
    return f"قيّم الرسائل التالية ({len(items)} رسالة). أعد عنصرًا واحدًا لكل id.\n\n{body}"
