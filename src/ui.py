"""Minimal look & feel for the Streamlit app.

White surfaces, slate text, one blue accent. Status is always shown with an icon
AND text, never colour alone (spec §9). Dynamic strings are HTML-escaped.
"""
from __future__ import annotations

from html import escape

import streamlit as st

ACCENT = "#257de0"
INK, MUTED, LINE, PAGE = "#0f172a", "#64748b", "#e2e8f0", "#f8fafc"

# status tints (background, border) — text stays in ink colours
KIND = {
    "good": ("#f0fdf4", "#16a34a"),
    "warn": ("#fffbeb", "#d97706"),
    "bad": ("#fef2f2", "#dc2626"),
    "info": ("#eff6ff", ACCENT),
    "neutral": ("#f8fafc", "#94a3b8"),
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Thai:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea, select, label {{
  font-family: 'IBM Plex Sans Thai', 'Sarabun', sans-serif !important;
}}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display: none; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1080px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}

/* top bar */
.ww-top {{ display: flex; justify-content: space-between; align-items: center; gap: 1rem;
  padding: 0.2rem 0 0.9rem 0; border-bottom: 1px solid {LINE}; margin-bottom: 0.4rem; flex-wrap: wrap; }}
.ww-brand {{ display: flex; align-items: center; gap: 0.7rem; }}
.ww-mark {{ width: 38px; height: 38px; border-radius: 10px; background: {INK}; color: #fff;
  display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 1.15rem; }}
.ww-name {{ font-weight: 700; font-size: 1.15rem; color: {INK}; line-height: 1.1; }}
.ww-tagline {{ font-size: 0.82rem; color: {MUTED}; }}
.ww-badge {{ font-size: 0.82rem; font-weight: 600; color: #92400e; background: #fffbeb;
  border: 1px solid #fcd34d; border-radius: 999px; padding: 0.25rem 0.75rem; }}
.ww-badge.real {{ color: #991b1b; background: #fef2f2; border-color: #fca5a5; }}

/* page navigation: horizontal radio styled as tabs */
div.st-key-nav [role="radiogroup"] {{ gap: 0.25rem; flex-wrap: wrap; }}
div.st-key-nav label[data-testid="stRadioOption"] {{ padding: 0.45rem 0.95rem; border-radius: 8px; margin: 0;
  border: 1px solid transparent; cursor: pointer; }}
div.st-key-nav label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
div.st-key-nav label[data-testid="stRadioOption"]:hover {{ background: #f1f5f9; }}
div.st-key-nav label[data-testid="stRadioOption"] p {{ color: {MUTED}; font-weight: 500; font-size: 0.95rem; }}
div.st-key-nav label[data-selected="true"] {{ background: #fff; border-color: {LINE};
  box-shadow: 0 1px 2px rgba(15,23,42,0.06); }}
div.st-key-nav label[data-selected="true"] p {{ color: {INK}; font-weight: 600; }}
[data-testid="stMainMenu"], [data-testid="stToolbar"] {{ display: none; }}

/* headings */
.ww-title {{ margin: 1.1rem 0 0.9rem 0; }}
.ww-title h2 {{ font-size: 1.45rem; margin: 0; padding: 0; }}
.ww-title p {{ color: {MUTED}; margin: 0.15rem 0 0 0; font-size: 0.95rem; }}
.ww-h {{ font-weight: 600; color: {INK}; margin: 1.2rem 0 0.4rem 0; font-size: 1.02rem; }}

/* cards */
.ww-card {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: 0.9rem 1rem; height: 100%; }}
.ww-kpi-label {{ color: {MUTED}; font-size: 0.82rem; }}
.ww-kpi-value {{ color: {INK}; font-size: 1.6rem; font-weight: 700; line-height: 1.25; }}
.ww-kpi-sub {{ color: {MUTED}; font-size: 0.8rem; }}
.ww-help {{ color: #94a3b8; cursor: help; font-size: 0.78rem; margin-left: 0.2rem; }}

.ww-status {{ border-radius: 12px; padding: 0.85rem 1rem; border: 1px solid; margin: 0.3rem 0 0.9rem 0; }}
.ww-status-title {{ font-size: 1.05rem; font-weight: 600; color: {INK}; }}
.ww-status-msg {{ color: #334155; margin-top: 0.15rem; font-size: 0.93rem; }}
.ww-rule {{ font-size: 0.72rem; font-weight: 600; color: {MUTED}; border: 1px solid {LINE}; background: #fff;
  border-radius: 999px; padding: 0.05rem 0.5rem; margin-left: 0.4rem; vertical-align: middle; }}

.ww-big {{ display: flex; align-items: baseline; gap: 0.8rem; flex-wrap: wrap; }}
.ww-big .n {{ font-size: 2.2rem; font-weight: 700; color: {INK}; }}
.ww-big .arrow {{ font-size: 1.4rem; color: #94a3b8; }}
.ww-big .d {{ font-size: 0.95rem; font-weight: 600; color: #334155; background: #f1f5f9;
  border-radius: 999px; padding: 0.15rem 0.6rem; }}

.ww-list {{ margin: 0.2rem 0 0 0; padding-left: 1.1rem; color: #334155; }}
.ww-list li {{ margin: 0.25rem 0; }}

.ww-foot {{ margin-top: 2.2rem; padding-top: 0.8rem; border-top: 1px solid {LINE}; color: {MUTED}; font-size: 0.82rem; }}

div[data-testid="stTabs"] button[role="tab"] p {{ font-size: 0.93rem; font-weight: 500; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 12px; background: #fff; }}
.stButton > button, .stFormSubmitButton > button {{ border-radius: 8px; font-weight: 600; }}
div[data-testid="stExpander"] details {{ border-radius: 12px; background: #fff; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def _e(x) -> str:
    return escape(str(x))


def topbar(tagline: str, badge: str, real_data: bool = False):
    cls = "ww-badge real" if real_data else "ww-badge"
    icon = "🔒" if real_data else "🧪"
    st.markdown(f'<div class="ww-top"><div class="ww-brand"><div class="ww-mark">W</div><div>'
                f'<div class="ww-name">WealthWell</div><div class="ww-tagline">{_e(tagline)}</div></div></div>'
                f'<span class="{cls}">{icon} {_e(badge)}</span></div>', unsafe_allow_html=True)


def title(text: str, sub: str = ""):
    s = f"<p>{_e(sub)}</p>" if sub else ""
    st.markdown(f'<div class="ww-title"><h2>{_e(text)}</h2>{s}</div>', unsafe_allow_html=True)


def heading(text: str):
    st.markdown(f'<div class="ww-h">{_e(text)}</div>', unsafe_allow_html=True)


def kpi(col, label: str, value: str, sub: str = "", help_text: str = ""):
    h = f'<span class="ww-help" title="{_e(help_text)}">ⓘ</span>' if help_text else ""
    s = f'<div class="ww-kpi-sub">{_e(sub)}</div>' if sub else ""
    col.markdown(f'<div class="ww-card"><div class="ww-kpi-label">{_e(label)}{h}</div>'
                 f'<div class="ww-kpi-value">{_e(value)}</div>{s}</div>', unsafe_allow_html=True)


def kpi_row(items: list[tuple]):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        kpi(c, *it)


def status_card(icon: str, title_: str, message: str, kind: str, rule: str = ""):
    bg, bd = KIND[kind]
    r = f'<span class="ww-rule">{_e(rule)}</span>' if rule else ""
    m = f'<div class="ww-status-msg">{_e(message)}</div>' if message else ""
    st.markdown(f'<div class="ww-status" style="background:{bg};border-color:{bd}">'
                f'<div class="ww-status-title">{_e(icon)} {_e(title_)}{r}</div>{m}</div>', unsafe_allow_html=True)


def before_after_big(before: str, after: str, delta: str, label: str):
    st.markdown(f'<div class="ww-card"><div class="ww-kpi-label">{_e(label)}</div><div class="ww-big">'
                f'<span class="n">{_e(before)}</span><span class="arrow">→</span><span class="n">{_e(after)}</span>'
                f'<span class="d">{_e(delta)}</span></div></div>', unsafe_allow_html=True)


def bullet_card(items: list[str], title_: str = ""):
    t = f'<div class="ww-kpi-label">{_e(title_)}</div>' if title_ else ""
    lis = "".join(f"<li>{_e(x)}</li>" for x in items)
    st.markdown(f'<div class="ww-card">{t}<ul class="ww-list">{lis}</ul></div>', unsafe_allow_html=True)


def footer(text: str):
    st.markdown(f'<div class="ww-foot">{_e(text)}</div>', unsafe_allow_html=True)


GLOSSARY = {
    "ความผันผวนต่อปี (σ)": "มูลค่าพอร์ตแกว่งขึ้นลงมากแค่ไหนในหนึ่งปี เช่น 15% คือแกว่งราว ±15% ต่อปี",
    "งบความเสี่ยง": "ความผันผวนต่อปีสูงสุดที่คุณรับได้ ตั้งเองได้ในหน้าพอร์ต",
    "กระจายเทียบเท่า": "พอร์ตนี้กระจายเท่ากับถือหุ้นน้ำหนักเท่ากันกี่ตัว (Effective N)",
    "สัดส่วนความเสี่ยง": "ความเสี่ยงของพอร์ตมาจากหุ้นแต่ละตัวกี่เปอร์เซ็นต์ (%CCR) เทียบกับเงินที่ใส่",
    "ขยับไปด้วยกัน": "Correlation (−1 ถึง 1) ยิ่งใกล้ 1 ยิ่งขึ้นลงพร้อมกัน ทำให้กระจายความเสี่ยงได้น้อย",
    "ช่วง 90%": "ช่วงที่ค่าประมาณน่าจะอยู่ จากการสุ่มข้อมูลย้อนหลังซ้ำ 1,000 รอบ",
    "ความมั่นใจ": "สูง/กลาง/ต่ำ ดูจากความกว้างของช่วง 90% ยิ่งช่วงแคบยิ่งมั่นใจ",
}


def glossary(keys: list[str] | None = None):
    with st.expander("คำศัพท์"):
        for k in keys or list(GLOSSARY):
            st.markdown(f"**{k}** — {GLOSSARY[k]}")
