"""What we generate: message categories per class, length buckets, and the generation grid.

Seeds come from the original dataset only (team decision, 2026-11-29). Categories whose
`seed_pattern` finds fewer than MIN_SEEDS real examples are generated zero-shot from the
description alone; that is recorded per message (`seed_ids` empty) and reported.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Category:
    key: str
    label: int  # 1 = phishing, 0 = legitimate
    name_ar: str
    description: str
    seed_pattern: str | None  # regex over search_form() text to pull real seeds from the dataset
    # Hand-reviewed row_ids (row in data/raw/dataset.csv). When set, used instead of seed_pattern,
    # because keyword matching mostly returned 419 scams or SMS chat for the small categories.
    seed_ids: tuple[int, ...] | None = None


@dataclass(frozen=True)
class LengthBucket:
    key: str
    min_chars: int
    max_chars: int
    per_request: int  # messages asked for in one request (fewer for long ones to fit output limits)


MIN_SEEDS = 2
DIALECT = "msa"  # فصحى first (team decision, 2026-11-29)

LENGTHS = [
    LengthBucket("short", 40, 200, 10),
    LengthBucket("medium", 200, 600, 8),
    LengthBucket("long", 600, 1500, 5),
]
LENGTH_BY_KEY = {b.key: b for b in LENGTHS}

CATEGORIES = [
    # ---- phishing ----
    Category(
        "advance_fee", 1, "احتيال الرسوم المقدمة (419)",
        "شخص يدّعي أن لديه مبلغًا كبيرًا (ميراث، صندوق، أموال مجمدة) ويطلب مساعدة المستلم في تحويله مقابل نسبة، "
        "ويطلب بيانات شخصية أو بنكية أو رسومًا مقدمة، مع التأكيد على السرية والاستعجال.",
        r"مليون|دولار|صندوق|ميراث|المعامله|تحويل الاموال|الوصيه",
    ),
    Category(
        "account_alert", 1, "تنبيه حساب مزيف",
        "رسالة تنتحل صفة بنك أو مزود بريد أو خدمة إلكترونية، تدّعي وجود مشكلة في الحساب (تعليق، نشاط مريب، "
        "انتهاء صلاحية) وتطلب من المستلم تأكيد بياناته أو كلمة المرور أو الضغط على رابط خلال مدة قصيرة.",
        None,
        # PayPal, eBay, FCU, Barclays, Wells Fargo, VISA, Bank of America, Amazon, Commonwealth, "suspicious activity"
        seed_ids=(38, 39, 40, 41, 42, 43, 44, 45, 46, 47),
    ),
    Category(
        "prize_lottery", 1, "جائزة أو يانصيب وهمي",
        "رسالة تخبر المستلم أنه فاز بجائزة أو يانصيب أو سحب لم يشارك فيه، وتطلب بياناته أو رسوم تحويل أو "
        "التواصل مع منسق لاستلام الجائزة.",
        None,
        # Holland Casino lotto, "your account won", survey reward, unclaimed-asset claim
        seed_ids=(19, 57, 48, 66),
    ),
    Category(
        "fake_delivery", 1, "شحنة أو طرد وهمي",
        "رسالة تنتحل صفة شركة شحن أو بريد، تدّعي أن هناك طردًا متوقفًا أو رسوم جمارك أو عنوانًا ناقصًا، "
        "وتطلب الدفع أو تأكيد البيانات عبر رابط.",
        None,  # no real delivery-phishing message in the dataset -> zero-shot
    ),
    Category(
        "job_investment", 1, "وظيفة أو استثمار وهمي",
        "عرض عمل من المنزل بأجر مرتفع أو فرصة استثمار بأرباح مضمونة، يطلب رسوم تسجيل أو بيانات بنكية أو "
        "تحويل مبلغ للبدء.",
        None,
        # student "Cisco empowerment programme", PR officer recruiting a remote agent
        seed_ids=(69, 142),
    ),
    Category(
        "impersonation", 1, "انتحال شخصية (مدير أو زميل أو دعم فني)",
        "رسالة تنتحل صفة مدير في العمل أو قسم الدعم الفني أو جهة رسمية، تطلب بشكل عاجل تحويل مبلغ أو شراء "
        "بطاقات هدايا أو إرسال كلمة مرور أو ملف حساس.",
        None,
        # Luxoft consent portal, Norton renewal, copyright-claim lure, university mail-admin suspension
        seed_ids=(58, 68, 71, 72),
    ),
    # ---- legitimate ----
    Category(
        "personal_chat", 0, "رسالة شخصية",
        "رسالة شخصية عادية بين أصدقاء أو أقارب: ترتيب موعد، سؤال عن الحال، مشاركة خبر، اعتذار، تهنئة.",
        r".",  # anything; explicit/adult messages are excluded in 08_select_seeds.py
    ),
    Category(
        "work_email", 0, "بريد عمل",
        "بريد بين زملاء أو مع عميل: متابعة مشروع، ترتيب اجتماع، إرسال تقرير، طلب مراجعة، ملخص اجتماع. "
        "لا يطلب كلمات مرور أو تحويل أموال بشكل مريب.",
        None,  # the legitimate class is translated SMS chat; no real work email exists -> zero-shot
    ),
    Category(
        "bank_notice", 0, "إشعار بنكي أو خدمي حقيقي",
        "إشعار حقيقي من بنك أو شركة خدمات: تأكيد عملية تمت، كشف حساب شهري، تغيير في الشروط، تذكير بموعد "
        "سداد. لا يطلب أبدًا كلمة المرور أو رمز التحقق، وغالبًا يذكّر العميل بعدم مشاركتها.",
        None,  # zero-shot (no real bank notice in the legitimate class)
    ),
    Category(
        "order_invoice", 0, "طلب شراء أو فاتورة",
        "تأكيد طلب من متجر إلكتروني، فاتورة، إيصال دفع، تحديث حالة شحنة لطلب قام به العميل فعلًا، أو سياسة "
        "الإرجاع.",
        None,  # zero-shot
    ),
    Category(
        "newsletter_event", 0, "نشرة أو دعوة لفعالية",
        "نشرة بريدية من جهة يعرفها المستلم، أو دعوة لفعالية أو ندوة، أو إعلان من جامعة أو نادٍ أو جمعية.",
        None,  # zero-shot
    ),
]
CATEGORY_BY_KEY = {c.key: c for c in CATEGORIES}

# Placeholders allowed in BOTH classes, so they can't become a phishing-only shortcut.
PLACEHOLDERS = ["[رابط]", "[رقم]", "[اسم]", "[اسم الشركة]", "[مبلغ]", "[تاريخ]", "[بريد]"]


def target_per_cell(label: int, total_per_class: int) -> int:
    """Messages per (category, length) cell so each class gets about `total_per_class` messages."""
    n_cells = sum(1 for c in CATEGORIES if c.label == label) * len(LENGTHS)
    return max(1, round(total_per_class / n_cells))
