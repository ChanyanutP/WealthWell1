"""User-facing fixed texts and the forbidden-word check (spec §5).

This file is the only place allowed to contain the forbidden words, because it
defines them. Tests scan every other source file for them.
"""
from __future__ import annotations

FORBIDDEN_WORDS = ["ซื้อ", "ขาย", "ควร", "แนะนำ", "เหมาะสม", "ปลอดภัย"]

# The disclaimer text is mandated verbatim by spec §5 and contains one forbidden
# word inside a negation. It is the only allow-listed phrase.
DISCLAIMER = (
    "ข้อมูลนี้เป็นการประมาณการความเสี่ยงจากข้อมูลย้อนหลัง "
    "ไม่ใช่คำแนะนำการลงทุน ผลในอดีตไม่รับประกันอนาคต"
)
ALLOWED_PHRASES = [DISCLAIMER, "ไม่ใช่คำแนะนำการลงทุน"]

SIM_NOTE = "ความสัมพันธ์ระหว่างหุ้นมักสูงขึ้นในช่วงตลาดตก ผลจริงอาจแตกต่างจากค่าประมาณ"
SYNTHETIC_BANNER = "ข้อมูลจำลองสำหรับเดโม"
CSV_BANNER = "ข้อมูลจริง: ใช้ภายในทีมเท่านั้น ห้ามเปิดให้คนนอกเข้าถึง"
SECTOR_TAG = "จัดกลุ่มโดยทีม"
INDEX_NAME = "ดัชนีจำลอง SET100 (ถ่วงน้ำหนักมูลค่าตลาด) ไม่ใช่ดัชนีทางการ"
STRESS_NOTE = "ผลย้อนหลังจากข้อมูลราว 2 ปี ไม่ใช่การพยากรณ์ ช่วงตลาดตกในอนาคตอาจรุนแรงกว่านี้"
CLUSTER_NOTE = (
    "กลุ่มมาจากข้อมูลช่วง window ที่ระบุ และอาจเปลี่ยนเมื่อช่วงเวลาเปลี่ยน "
    "ไม่ได้บ่งชี้ว่ากิจการเกี่ยวข้องกัน"
)
CLUSTER_FALLBACK_TAG = "ใช้กลุ่มตามทีม (ข้อมูลไม่พอจัดกลุ่ม)"
THEME_NOTE = "ทีมจัดธีมจากลักษณะธุรกิจ ไม่ได้ตรวจสัดส่วนรายได้จาก AI"
BACKTEST_NOTE = "ข้อมูลราว 2 ปี, รายชื่อ SET100 ชุดปัจจุบัน (survivorship bias) ผลอาจดูดีกว่าความจริง"
NOT_ASSESSABLE = "ประเมินไม่ได้"

CONFIDENCE_TH = {"high": "สูง", "medium": "กลาง", "low": "ต่ำ"}
IMPACT_TH = {"low": "ต่ำ", "medium": "กลาง", "high": "สูง"}
BUDGET_TH = {"within": "อยู่ในงบ", "near": "ใกล้เต็มงบ", "over": "เกินงบ"}
# Icons go together with text and colour (accessibility, spec §9)
BUDGET_ICON = {"within": "✅", "near": "⚠️", "over": "⛔"}
SECTOR_CONF_TH = {"H": "มั่นใจ", "M": "มั่นใจปานกลาง (ตรวจซ้ำ)", "L": "มั่นใจต่ำ"}


def find_forbidden(text: str) -> list[str]:
    """Return forbidden words found in text after removing allow-listed phrases."""
    cleaned = text
    for phrase in sorted(ALLOWED_PHRASES, key=len, reverse=True):
        cleaned = cleaned.replace(phrase, "")
    return [w for w in FORBIDDEN_WORDS if w in cleaned]


def assert_clean(text: str) -> str:
    bad = find_forbidden(text)
    if bad:
        raise ValueError(f"forbidden wording {bad} in: {text}")
    return text
