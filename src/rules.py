"""Rule engine R1-R5 (spec §4.7, §4.9). First matching rule wins."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .wording import BUDGET_ICON, BUDGET_TH, CONFIDENCE_TH, NOT_ASSESSABLE, assert_clean


@dataclass
class RuleOutcome:
    rule: str                      # R1..R5
    title: str
    message: str
    icon: str
    budget_status: str | None = None   # within | near | over
    headroom: float | None = None
    r3_triggered: bool = False
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def budget_status(sigma_after: float, budget: float, near: float = 0.80) -> str:
    ratio = sigma_after / budget
    if ratio < near:
        return "within"
    if ratio <= 1.0:
        return "near"
    return "over"


def evaluate_rules(sim: dict, budget: float, config: dict) -> RuleOutcome:
    """R1 data insufficient → R2 estimate over budget → R3 CI upper over budget (escalation)
    → R4 within budget but low confidence → R5 within budget."""
    if budget is None or budget <= 0:
        raise ValueError("risk budget ต้องมากกว่า 0")
    if sim.get("status") == "R1":
        texts = [r["text"] for r in sim.get("r1", [])]
        return RuleOutcome("R1", NOT_ASSESSABLE, assert_clean(" · ".join(texts)), "❔",
                           details={"r1": sim.get("r1", []), "can_exclude": sim.get("can_exclude", [])})

    s = sim["sigma_after"]
    near = config["labels"]["budget_near"]
    status = budget_status(s, budget, near)
    headroom = budget - s
    hi = sim.get("ci", {}).get("sigma_after", {}).get("hi")
    conf = sim.get("confidence")
    det = {"sigma_after": s, "ci_hi": hi, "confidence": conf, "budget": budget}

    if s > budget:
        return RuleOutcome("R2", "เกินงบความเสี่ยงที่คุณตั้งไว้",
                           f"ค่าประมาณ {s:.1%} สูงกว่างบ {budget:.1%} อยู่ {s - budget:.1%}",
                           BUDGET_ICON["over"], status, headroom, details=det)
    if hi is not None and hi > budget:
        return RuleOutcome("R3", "มีโอกาสเกินงบ",
                           f"เตือน: ค่าประมาณอยู่ในงบ ({s:.1%}) แต่ช่วงความไม่แน่นอนสูงสุดถึง {hi:.1%} "
                           f"ซึ่งเกินงบ {budget:.1%} (ความมั่นใจ: {CONFIDENCE_TH.get(conf, '-')})",
                           "⚠️", status, headroom, r3_triggered=True, details=det)
    if conf == "low":
        return RuleOutcome("R4", "อยู่ในงบ แต่ความไม่แน่นอนสูง",
                           "อยู่ในงบ แต่ความไม่แน่นอนสูง ข้อมูลย้อนหลังอาจไม่สะท้อนช่วงตลาดผันผวน",
                           "⚠️", status, headroom, details=det)
    title = BUDGET_TH[status]
    msg = f"{title}: ค่าประมาณ {s:.1%} จากงบ {budget:.1%} (เหลือ {headroom:.1%})"
    if conf is None:
        msg += " — ยังไม่ได้คำนวณช่วงความไม่แน่นอน"
    return RuleOutcome("R5", title, msg, BUDGET_ICON[status], status, headroom, details=det)
