"""WealthWell — Streamlit UI (spec §9).   Run:  streamlit run app.py

Portfolio inputs stay in st.session_state only (never written to disk).
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import charts, ui
from src.data import HISTORY_TH, DataSchemaError, DataSourceError
from src.engine import WealthWellEngine
from src.rules import budget_status
from src.wording import (BUDGET_ICON, BUDGET_TH, CLUSTER_NOTE, CONFIDENCE_TH, CSV_BANNER, DISCLAIMER,
                         IMPACT_TH, INDEX_NAME, SECTOR_TAG, SIM_NOTE, STRESS_NOTE, SYNTHETIC_BANNER,
                         THEME_NOTE)

st.set_page_config(page_title="WealthWell", page_icon="📊", layout="wide", initial_sidebar_state="collapsed")
ui.inject_css()

PAGES = ["1  พอร์ตของฉัน", "2  ความเสี่ยงของพอร์ต", "3  จำลองแผน", "เกี่ยวกับข้อมูล"]
RULE_KIND = {"R1": "neutral", "R2": "bad", "R3": "warn", "R4": "warn", "R5": "good"}
BUDGET_KIND = {"within": "good", "near": "warn", "over": "bad"}
PLOT = {"displayModeBar": False}
CONF_ICON = {"high": "🟢", "medium": "🟡", "low": "🔴"}


@st.cache_resource(show_spinner="กำลังเตรียมข้อมูล...")
def get_engine() -> WealthWellEngine:
    return WealthWellEngine()


def show(where, fig):
    where.plotly_chart(fig, use_container_width=True, config=PLOT)


def pct(x, d=1):
    return "–" if x is None else f"{x:.{d}%}"


def num(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def banner(eng):
    """Top bar with the data-mode badge — shown on every page (spec §3.8)."""
    synthetic = eng.config["data"]["mode"] == "synthetic"
    ui.topbar("รู้ความเสี่ยงของพอร์ตก่อนส่งคำสั่ง", SYNTHETIC_BANNER if synthetic else CSV_BANNER,
              real_data=not synthetic)


def footer():
    ui.footer(DISCLAIMER)


def go_to(page: str):
    st.session_state["nav"] = page


# ---------------------------------------------------------------------------
try:
    eng = get_engine()
except (DataSchemaError, DataSourceError, FileNotFoundError, ValueError) as e:
    st.error(f"โหลดข้อมูลไม่สำเร็จ: {e}")
    footer()
    st.stop()

cfg = eng.config
ss = st.session_state
ss.setdefault("holdings", {})
ss.setdefault("budget", float(cfg["app"]["default_budget"]))
ss.setdefault("exclude", [])
ss.setdefault("nav", PAGES[0])
ss.setdefault("editor_ver", 0)

banner(eng)
page = st.radio("เมนู", PAGES, key="nav", horizontal=True, label_visibility="collapsed")


def demo_portfolios() -> dict:
    sm = eng.sector_map[eng.sector_map["symbol"].isin(eng.symbols)]
    ok = set(eng.quality.index[eng.quality["status_key"] != "insufficient"])
    sm = sm[sm["symbol"].isin(ok)]
    out = {}
    banks = cfg["backtest"]["representative"]["banks_group"]
    mem = list(sm.loc[sm["sector_group"] == banks, "symbol"])[:4]
    if len(mem) >= 2:
        out["🏦 เน้นธนาคาร"] = {s: 100_000.0 for s in mem}
    elec = [s for s in cfg["backtest"]["representative"]["electronics"] if s in ok]
    if len(elec) < 2:
        elec = list(sm.loc[sm["sector_group"] == "Electronics", "symbol"])[:4]
    if len(elec) >= 2:
        out["💻 เน้นอิเล็กทรอนิกส์"] = {s: 100_000.0 for s in elec}
    firsts = sm.drop_duplicates("sector_group")["symbol"].tolist()[:8]
    if len(firsts) >= 2:
        out["🌐 กระจายหลายกลุ่ม"] = {s: 100_000.0 for s in firsts}
    return out


def set_holdings(h: dict):
    ss.holdings = dict(h)
    ss.exclude = []
    ss.pop("last_sim", None)
    ss.editor_ver += 1


def need_portfolio():
    ui.status_card("🧺", "ยังไม่มีพอร์ต", "เลือกพอร์ตตัวอย่างหรือกรอกหุ้นของคุณก่อน", "info")
    st.button("ไปหน้าพอร์ตของฉัน", on_click=go_to, args=(PAGES[0],), type="primary")
    footer()
    st.stop()


# ---------------------------------------------------------------------------
# 1 — portfolio
# ---------------------------------------------------------------------------
if page == PAGES[0]:
    ui.title("พอร์ตของฉัน", "เลือกพอร์ตตัวอย่าง หรือกรอกหุ้นและจำนวนเงินเอง แล้วตั้งงบความเสี่ยง")
    demos = demo_portfolios()
    cols = st.columns(len(demos) + 1)
    for c, (name, h) in zip(cols, demos.items()):
        c.button(name, on_click=set_holdings, args=(h,), use_container_width=True)
    cols[-1].button("ล้างพอร์ต", on_click=set_holdings, args=({},), use_container_width=True)

    left, right = st.columns([3, 2], gap="large")
    with left, st.container(border=True):
        st.markdown("**หุ้นในพอร์ต**")
        df = pd.DataFrame({"symbol": pd.Series(list(ss.holdings), dtype=object),
                           "amount_thb": pd.Series(list(ss.holdings.values()), dtype=float)})
        edited = st.data_editor(
            df, num_rows="dynamic", use_container_width=True, hide_index=True, key=f"editor_{ss.editor_ver}",
            column_config={
                "symbol": st.column_config.SelectboxColumn("หุ้น", options=eng.symbols, required=True),
                "amount_thb": st.column_config.NumberColumn("จำนวนเงิน (บาท)", min_value=0.0, step=1000.0,
                                                            format="localized", required=True),
            })
        e = edited.dropna()
        new = e[e["amount_thb"] > 0].groupby("symbol")["amount_thb"].sum().to_dict()
        if new != ss.holdings:
            ss.holdings = new
            ss.exclude = []
            ss.pop("last_sim", None)
        st.caption("กดแถวว่างด้านล่างตารางเพื่อเพิ่มหุ้น · พอร์ตอยู่ในหน้านี้เท่านั้น ไม่บันทึกลงเครื่อง")

    with right, st.container(border=True):
        st.markdown("**งบความเสี่ยง**")
        ss.budget = st.slider("ความผันผวนต่อปีที่รับได้", 0.05, 0.40, float(ss.budget), 0.01,
                              format="%.2f", label_visibility="collapsed")
        st.markdown(f"<div class='ww-kpi-value'>{ss.budget:.0%} <span class='ww-kpi-sub'>ต่อปี</span></div>",
                    unsafe_allow_html=True)
        st.caption(f"ยอมให้มูลค่าพอร์ตแกว่งได้ราว ±{ss.budget:.0%} ต่อปี")
        if ss.holdings:
            st.markdown(f"**{len(ss.holdings)} หุ้น** · {sum(ss.holdings.values()):,.0f} บาท")

    if ss.holdings:
        q = eng.quality.reindex(list(ss.holdings))
        for s, r in q[q["status_key"] != "full"].iterrows():
            icon = "❔" if r["status_key"] == "insufficient" else "🟡"
            n = r["returns_in_window"]
            st.caption(f"{icon} {s}: {r['status']} (มีข้อมูล {0 if pd.isna(n) else int(n)} วัน)")
        st.button("ดูความเสี่ยงของพอร์ต →", on_click=go_to, args=(PAGES[1],), type="primary")

# ---------------------------------------------------------------------------
# 2 — risk overview
# ---------------------------------------------------------------------------
elif page == PAGES[1]:
    ui.title("ความเสี่ยงของพอร์ต", "พอร์ตแกว่งแค่ไหน ความเสี่ยงมาจากหุ้นตัวไหน และถ้าตลาดตกแรงจะเป็นอย่างไร")
    if not ss.holdings:
        need_portfolio()
    a = eng.analyze(ss.holdings, exclude=ss.exclude)
    if a["status"] == "R1":
        ui.status_card("❔", "ประเมินไม่ได้", " · ".join(x["text"] for x in a["insufficient"]), "neutral", "R1")
        names = [x["symbol"] for x in a["insufficient"] if x["symbol"] in ss.holdings]
        if names and len(names) < len(ss.holdings):
            if st.button(f"ดูผลโดยไม่รวม {', '.join(names)}", type="primary"):
                ss.exclude = sorted(set(ss.exclude) | set(names)); st.rerun()
        footer(); st.stop()
    if a["excluded"]:
        st.caption(f"⚠️ ผลนี้ไม่รวม {', '.join(a['excluded'])} เพราะข้อมูลไม่พอ")

    conc = a["concentration"]
    sig = a["sigma_p"]
    bs = budget_status(sig, ss.budget, cfg["labels"]["budget_near"])
    gap = ss.budget - sig
    msg = (f"เหลืองบอีก {gap:.1%}" if gap >= 0 else f"เกินงบ {-gap:.1%}") + f" (งบที่ตั้งไว้ {ss.budget:.0%})"
    ui.status_card(BUDGET_ICON[bs], f"พอร์ตแกว่งราว {sig:.1%} ต่อปี — {BUDGET_TH[bs]}", msg, BUDGET_KIND[bs])

    rc = a["risk_contrib"]
    top = rc["pct_ccr"].idxmax()
    ui.kpi_row([
        ("ความผันผวนต่อปี", pct(sig), f"งบ {ss.budget:.0%}", ui.GLOSSARY["ความผันผวนต่อปี (σ)"]),
        ("กระจายเทียบเท่า", f"{conc['effective_n']:.1f} หุ้น", f"จากที่ถือ {len(conc['weights'])} หุ้น",
         ui.GLOSSARY["กระจายเทียบเท่า"]),
        ("ความเสี่ยงมาจากหุ้นนี้มากสุด", top,
         f"{rc.loc[top, 'pct_ccr']:.0%} ของความเสี่ยง (ใส่เงิน {rc.loc[top, 'weight']:.0%})",
         ui.GLOSSARY["สัดส่วนความเสี่ยง"]),
    ])

    facts = [f["text"] for f in conc["flags"]] + [h["text"] for h in a.get("hidden", [])]
    facts += [f["text"] for f in a.get("liquidity", [])]
    if a["theme"]["weight"] > 0:
        facts.append(f"ธีม AI/Data Center {a['theme']['weight']:.0%} ({', '.join(a['theme']['members'])}) — "
                     f"{THEME_NOTE}")
    if facts:
        st.write("")
        ui.bullet_card(facts, "ข้อเท็จจริงจากพอร์ต")

    st.write("")
    tabs = st.tabs(["ใครสร้างความเสี่ยง", "สัดส่วนรายกลุ่ม", "หุ้นที่ขยับไปด้วยกัน", "ถ้าตลาดตกแรง"])

    with tabs[0]:
        show(st, charts.risk_vs_weight(rc))
        st.caption("แท่งส้มยาวกว่าแท่งน้ำเงิน = หุ้นตัวนั้นสร้างความเสี่ยงมากกว่าสัดส่วนเงินที่ใส่")

    with tabs[1]:
        show(st, charts.weight_bar(conc["sector_weights"], f"สัดส่วนเงินรายกลุ่ม ({SECTOR_TAG})"))

    with tabs[2]:
        secs = a["sectors"]
        order = sorted(conc["weights"].index, key=lambda s: (secs[s], s))
        show(st, charts.corr_heatmap(a["corr"], order, secs.to_dict(),
                                            "ยิ่งแดงยิ่งขึ้นลงพร้อมกัน (กระจายความเสี่ยงได้น้อย)"))
        tbl = eng.cluster_info["table"]
        mine = tbl[tbl.index.isin(conc["weights"].index) & tbl["moves_like_other"]]
        for s, r in mine.iterrows():
            st.caption(f"🔁 {s} อยู่กลุ่ม {r['sector_group']} แต่ราคาขยับคล้ายกลุ่ม {r['cluster_sector']}")
        st.caption(CLUSTER_NOTE)

    with tabs[3]:
        stx = a["stress"]
        sc_a, sc_b = stx["scenarios"]["worst_window"], stx["scenarios"]["deepest_drawdown"]

        def d(x):
            return pd.Timestamp(x).date()

        ui.kpi_row([
            (f"{sc_a['days']} วันที่ตลาดตกแรงสุด", pct(sc_a["portfolio_return"]),
             f"ดัชนี {pct(sc_a['index_return'])} · {d(sc_a['start'])} ถึง {d(sc_a['end'])}"),
            ("ช่วงที่ตลาดลงลึกสุด", pct(sc_b["portfolio_return"]),
             f"ดัชนี {pct(sc_b['index_return'])} · {d(sc_b['start'])} ถึง {d(sc_b['end'])}"),
        ])
        for sc in (sc_a, sc_b):
            if sc["excluded"]:
                st.caption(f"ไม่รวม {', '.join(sc['excluded'])} (ยังไม่มีข้อมูลในช่วงนั้น)")
        show(st, charts.index_line(eng.market, INDEX_NAME,
                                          [(sc_a["start"], sc_a["end"], "ตกแรงสุด"),
                                           (sc_b["start"], sc_b["end"], "ลงลึกสุด")]))
        st.caption(STRESS_NOTE)

    with st.expander("รายละเอียดทางเทคนิค"):
        p0, p1 = a["period"]
        wc = a["within_cross"]
        dn = a.get("downside") or {}
        ph = a["stress"]["portfolio_history"]
        rows = {
            "ช่วงข้อมูลที่ใช้": f"{p0.date()} ถึง {p1.date()} ({a['n_aligned_days']} วัน) · covariance Ledoit-Wolf",
            "HHI / น้ำหนัก 3 หุ้นแรก": f"{conc['hhi']:.3f} / {conc['top3_weight']:.0%}",
            f"Correlation เฉลี่ย ในกลุ่ม / ข้ามกลุ่ม ({SECTOR_TAG})":
                f"{num(wc['within_mean'])} ({wc['within_n_pairs']} คู่) / "
                f"{num(wc['cross_mean'])} ({wc['cross_n_pairs']} คู่)",
            "Correlation เฉลี่ย วันตลาดตกแรง / ทุกวัน":
                f"{num(dn.get('avg_down'))} ({dn.get('n_days_down', 0)} วัน) / {num(dn.get('avg_all'))}",
            "Max drawdown / วันที่แย่ที่สุด": f"{pct(ph.get('max_drawdown'))} / {pct(ph.get('worst_day'))}",
        }
        st.dataframe(pd.DataFrame({"ค่า": rows}), use_container_width=True)
        st.dataframe(rc.rename(columns={"weight": "เงิน", "mcr": "MCR", "ccr": "CCR", "pct_ccr": "%CCR",
                                        "risk_minus_weight": "%CCR − เงิน"})
                     .style.format({"เงิน": "{:.1%}", "MCR": "{:.3f}", "CCR": "{:.3%}", "%CCR": "{:.1%}",
                                    "%CCR − เงิน": "{:+.1%}"}), use_container_width=True)
        if len(a["rolling_avg_corr"]):
            show(st, charts.rolling_line(a["rolling_avg_corr"],
                                                f"Correlation เฉลี่ย rolling {cfg['risk']['rolling_days']} วัน",
                                                a["avg_corr_window"]))
        sc = eng.sector_corr()
        show(st, charts.corr_heatmap(sc, list(sc.index), None, charts.sector_heat_title()))

    ui.glossary(["ความผันผวนต่อปี (σ)", "กระจายเทียบเท่า", "สัดส่วนความเสี่ยง", "ขยับไปด้วยกัน"])
    st.button("จำลองแผนเพิ่มหุ้น →", on_click=go_to, args=(PAGES[2],), type="primary")

# ---------------------------------------------------------------------------
# 3 — pre-trade simulation
# ---------------------------------------------------------------------------
elif page == PAGES[2]:
    ui.title("จำลองแผน", "ลองเพิ่มหุ้นหนึ่งตัว แล้วดูว่าความเสี่ยงทั้งพอร์ตเปลี่ยนไปอย่างไรเทียบกับงบ")
    if not ss.holdings:
        need_portfolio()
    with st.form("trade", border=True):
        c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
        sym = c1.selectbox("หุ้นที่จะเพิ่ม", eng.symbols)
        amt = c2.number_input("จำนวนเงิน (บาท)", min_value=1000.0, value=100_000.0, step=10_000.0, format="%.0f")
        submitted = c3.form_submit_button("จำลอง", type="primary", use_container_width=True)
        with st.expander("ตัวเลือกเพิ่มเติม"):
            o1, o2 = st.columns(2)
            funding = o1.radio("ที่มาของเงิน", ["เงินใหม่เพิ่มเข้าพอร์ต", "นำเงินจากหุ้นอื่นในพอร์ต"])
            src = o2.multiselect("หุ้นที่นำเงินมาใช้ (ถ้าเลือกข้อ 2)", list(ss.holdings))
            budget = o1.number_input("งบความเสี่ยง", min_value=0.01, max_value=1.0, value=float(ss.budget),
                                     step=0.01, format="%.2f")
            horizon = o2.number_input("ระยะเวลาที่สนใจ (วัน · ใช้แสดงผลเท่านั้น)", 1, 250,
                                      int(cfg["app"]["default_horizon_days"]))
    if submitted:
        trade = {"symbol": sym, "amount": amt, "funding": "new_money"}
        if funding.startswith("นำเงิน"):
            if not src:
                st.error("เลือกหุ้นที่นำเงินมาใช้อย่างน้อย 1 ตัว"); footer(); st.stop()
            tot = sum(ss.holdings[s] for s in src)
            if amt > tot:
                st.error(f"จำนวนเงินเกินมูลค่าของหุ้นที่เลือก ({tot:,.0f} บาท)"); footer(); st.stop()
            trade |= {"funding": "from_holdings", "fund_from": {s: amt * ss.holdings[s] / tot for s in src}}
        with st.spinner("กำลังจำลอง..."):
            try:
                sim, rule = eng.simulate(ss.holdings, trade, budget, exclude=ss.exclude)
            except ValueError as e:
                st.error(str(e)); footer(); st.stop()
        ss.last_sim = (sim, rule, horizon)

    if "last_sim" in ss:
        sim, rule, horizon = ss.last_sim
        kind = RULE_KIND[rule.rule]
        if rule.rule == "R5" and rule.budget_status == "near":
            kind = "warn"
        ui.status_card(rule.icon, rule.title, rule.message, kind, rule.rule)
        if rule.rule == "R1":
            ce = rule.details.get("can_exclude", [])
            if ce and st.button(f"ดูผลโดยไม่รวม {', '.join(ce)}", type="primary"):
                ss.exclude = sorted(set(ss.exclude) | set(ce))
                sim, rule = eng.simulate(ss.holdings, sim["trade"], sim["budget"], exclude=ss.exclude)
                ss.last_sim = (sim, rule, horizon); st.rerun()
        else:
            if sim["excluded"]:
                st.caption(f"⚠️ ผลนี้ไม่รวม {', '.join(sim['excluded'])} เพราะข้อมูลไม่พอ")
            ci = sim["ci"]
            sb, sa = ci["sigma_before"], ci["sigma_after"]
            conf = sim["confidence"]
            t = sim["trade"]
            ui.before_after_big(pct(sb["est"]), pct(sa["est"]), f"{sim['delta']:+.1%}",
                                f"ความผันผวนต่อปี ก่อน → หลัง เพิ่ม {t['symbol']} {t['amount']:,.0f} บาท")
            st.write("")
            ui.kpi_row([
                ("เทียบงบ", f"{BUDGET_ICON[rule.budget_status]} {BUDGET_TH[rule.budget_status]}",
                 (f"เหลือ {rule.headroom:.1%}" if rule.headroom >= 0 else f"เกิน {-rule.headroom:.1%}")
                 + f" (งบ {sim['budget']:.0%})"),
                ("ความมั่นใจ", f"{CONF_ICON[conf]} {CONFIDENCE_TH[conf]}",
                 f"ช่วง 90% {sa['lo']:.1%}–{sa['hi']:.1%}", ui.GLOSSARY["ความมั่นใจ"]),
                ("ขนาดการเปลี่ยนแปลง", IMPACT_TH[sim["impact"]], f"{sim['delta_pct']:+.0%} เทียบเดิม"),
            ])
            st.write("")
            ui.bullet_card(sim["explanations"], "ทำไมผลเป็นแบบนี้")
            st.caption(SIM_NOTE)
            with st.expander("รายละเอียดทางเทคนิค"):
                c1, c2 = st.columns(2)
                show(c1, charts.before_after(sb, sa))
                show(c2, charts.budget_gauge(sa["est"], sa["lo"], sa["hi"], sim["budget"],
                                                    rule.budget_status))
                if sim["confidence"] != sim["confidence_raw"]:
                    st.caption(f"ลดระดับความมั่นใจเพราะประวัติข้อมูลไม่ถึง {cfg['risk']['min_days_full']} วัน")
                st.caption(f"ข้อมูล {sim['n_aligned_days']} วัน ({sim['period'][0].date()} ถึง "
                           f"{sim['period'][1].date()}) · ความกว้างช่วงสัมพัทธ์ {sim['rel_width']:.2f} · "
                           f"ระยะเวลาที่สนใจ {horizon} วัน (ค่าทั้งหมดเป็นความผันผวนต่อปี)")
                w = pd.DataFrame({"เงิน ก่อน": sim["weights_before"], "เงิน หลัง": sim["weights_after"]}).fillna(0)
                w["%CCR หลัง"] = sim["risk_contrib_after"]["pct_ccr"]
                st.dataframe(w.style.format("{:.1%}"), use_container_width=True)
                st.caption("Audit record (ไม่มีข้อมูลส่วนบุคคล)")
                st.json(sim["audit"], expanded=False)
        ui.glossary(["ความผันผวนต่อปี (σ)", "งบความเสี่ยง", "ช่วง 90%", "ความมั่นใจ"])

# ---------------------------------------------------------------------------
# about
# ---------------------------------------------------------------------------
else:
    s = eng.summary
    ui.title("เกี่ยวกับข้อมูล", f"{s['first_date']} ถึง {s['last_date']} · {s['n_market_days']} วันทำการ · "
                                f"{s['n_symbols']} หุ้น")
    if cfg["data"]["mode"] == "synthetic":
        names = ("ชื่อหุ้นเป็นสัญลักษณ์สมมติ" if str(getattr(eng, "sector_map_source", "")).startswith("demo")
                 else "ชื่อหุ้นและกลุ่มเป็นของจริง")
        ui.status_card("🧪", "เว็บนี้ใช้ราคาจำลอง",
                       f"{names} แต่ราคาย้อนหลังสร้างขึ้นเพื่อสาธิต ตัวเลขจึงไม่ใช่ความเสี่ยงจริงของหุ้น "
                       "ส่วนวิธีคำนวณเป็นชุดเดียวกับที่ทีมใช้กับข้อมูลจริง", "warn")
    ui.bullet_card([
        "ราคา adjClose ไม่ปรับปันผลเงินสด วัน XD ราคาตกเท่าปันผล ความผันผวนจึงสูงเกินจริงเล็กน้อย",
        INDEX_NAME,
        f"กลุ่มอุตสาหกรรม{SECTOR_TAG} ตามปัจจัยความเสี่ยง ไม่ใช่หมวดทางการของ SET",
        "ใช้รายชื่อ SET100 ชุดปัจจุบันย้อนหลัง (survivorship bias)",
        f"ตัดวันที่ไม่มีการเทรด และผลตอบแทนวันแรกหลังหยุดเกิน {cfg['data']['max_gap_days']} วันทำการ",
        f"หุ้นที่มีข้อมูลน้อยกว่า {cfg['risk']['min_days_any']} วัน ประเมินไม่ได้ · "
        f"{cfg['risk']['min_days_any']}–{cfg['risk']['min_days_full'] - 1} วัน ความมั่นใจไม่เกินกลาง",
        "ไม่เก็บข้อมูลส่วนบุคคล พอร์ตอยู่ในหน้าเว็บนี้เท่านั้น",
        "แสดงความเสี่ยงของพอร์ต ไม่ใช่คำแนะนำการลงทุน",
    ], "ข้อจำกัดของข้อมูล")
    st.write("")
    with st.expander("คุณภาพข้อมูลรายหุ้น"):
        q = eng.quality.copy()
        q["status"] = q["status_key"].map(HISTORY_TH)
        for c in q.columns:
            if pd.api.types.is_datetime64_any_dtype(q[c]):
                q[c] = q[c].dt.strftime("%Y-%m-%d")
        labels = {"first_traded": "วันแรก", "last_traded": "วันสุดท้าย", "traded_days": "วันที่มีการเทรด",
                  "rows_not_traded": "วันไม่มีการเทรด", "returns_in_window": "วันใน window", "status": "สถานะ"}
        show = [c for c in labels if c in q.columns]
        st.dataframe(q[show].rename(columns=labels), use_container_width=True, height=380)
        cov = s["sector_coverage"]
        if not cov["ok"]:
            st.caption(f"ไม่มีใน sector_map: {cov['missing_in_sector_map']} · "
                       f"มีใน sector_map แต่ไม่มีราคา: {cov['missing_in_prices']}")
        if s["symbol_aliases"]:
            st.caption(f"สัญลักษณ์ที่เปลี่ยนชื่อ: {s['symbol_aliases']}")
        st.caption(f"sector_map: {s['sector_map']} · data.mode = {cfg['data']['mode']} · "
                   f"model {cfg.get('model_version')}")

footer()
