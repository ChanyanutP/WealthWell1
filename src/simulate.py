"""Portfolio snapshot and pre-trade before/after simulation (spec §3.7, §4.6, §4.7)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import risk
from .clustering import hidden_concentration, name_clusters
from .data import HISTORY_TH, history_level, window_slice
from .sector import sector_of, sector_weights, within_vs_cross_corr
from .wording import SECTOR_TAG
from .uncertainty import (block_bootstrap, cap_confidence, confidence_label, impact_label,
                          relative_width)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def history_check(returns_window: pd.DataFrame, symbols, config: dict) -> pd.DataFrame:
    """Days with a return inside the window, per symbol, and the §3.7 level."""
    rows = []
    for s in symbols:
        if s in returns_window.columns:
            n = int(returns_window[s].notna().sum())
            found = True
        else:
            n, found = 0, False
        lvl = history_level(n, config)
        rows.append({"symbol": s, "n_days": n, "level": lvl, "level_th": HISTORY_TH[lvl],
                     "in_data": found})
    return pd.DataFrame(rows).set_index("symbol")


def r1_text(symbol: str, n_days: int, config: dict, in_data: bool = True) -> str:
    need = config["risk"]["min_days_any"]
    if not in_data:
        return f"ประเมินไม่ได้: ไม่พบ {symbol} ในข้อมูลราคา"
    return f"ประเมินไม่ได้: {symbol} มีข้อมูลเพียง {n_days} วัน (ต้องการอย่างน้อย {need} วัน)"


def corr_level_th(rho: float, config: dict) -> str:
    lo, hi = config["labels"]["corr_levels"]
    return "สูง" if rho > hi else ("ปานกลาง" if rho >= lo else "ต่ำ")


def _port_returns(aligned: pd.DataFrame, w: pd.Series) -> pd.Series:
    w = w.reindex(aligned.columns).fillna(0.0)
    return pd.Series(np.log1p(np.expm1(aligned.values) @ w.values), index=aligned.index)


def _prepare(holdings: dict, returns: pd.DataFrame, config: dict, end=None, exclude=None,
             extra_symbols=()):
    exclude = set(exclude or [])
    window = config["risk"]["window_days"]
    rw = window_slice(returns, window, end)
    syms = [s for s in holdings if s not in exclude] + [s for s in extra_symbols if s not in holdings]
    hist = history_check(rw, syms, config)
    return rw, hist, window


# ---------------------------------------------------------------------------
# page 2: risk overview of the current portfolio
# ---------------------------------------------------------------------------
def analyze_portfolio(holdings: dict, returns: pd.DataFrame, config: dict, sector_map: pd.DataFrame,
                      market: pd.Series | None = None, cluster_info: dict | None = None,
                      end=None, exclude=None, clean: pd.DataFrame | None = None) -> dict:
    exclude = list(exclude or [])
    h = {s: float(a) for s, a in holdings.items() if s not in exclude and a > 0}
    rw, hist, window = _prepare(h, returns, config, end)
    w_all = risk.normalize_weights(h)
    sectors = sector_of(w_all.index, sector_map)
    conc = risk.concentration(w_all, sectors, config)
    out = {"window": window, "history": hist, "excluded": exclude, "concentration": conc,
           "weights": w_all, "sectors": sectors,
           "theme": risk.theme_exposure(w_all, config["themes"]["ai_datacenter"])}
    if clean is not None:
        out["liquidity"] = risk.liquidity_flags(pd.Series(h), clean, config, end)

    insuff = hist[hist["level"] == "insufficient"]
    out["insufficient"] = [{"symbol": s, "n_days": int(r.n_days), "text": r1_text(s, r.n_days, config, r.in_data)}
                           for s, r in insuff.iterrows()]
    if len(insuff):
        out["status"] = "R1"
        return out

    aligned = rw[list(w_all.index)].dropna()
    out["n_aligned_days"] = int(len(aligned))
    out["period"] = (aligned.index[0], aligned.index[-1]) if len(aligned) else (None, None)
    if len(aligned) < config["risk"]["min_days_any"]:
        out["status"] = "R1"
        out["insufficient"] = [{"symbol": "พอร์ต", "n_days": len(aligned),
                                "text": f"ประเมินไม่ได้: หุ้นในพอร์ตมีวันที่ข้อมูลตรงกันเพียง {len(aligned)} วัน "
                                        f"(ต้องการอย่างน้อย {config['risk']['min_days_any']} วัน)"}]
        return out

    cov = risk.cov_matrix(aligned, config["risk"]["cov_method"])
    rc = risk.risk_contributions(w_all, cov, config["risk"]["periods_per_year"])
    corr = risk.corr_matrix(rw[list(w_all.index)], config["sector"]["min_periods_corr"])
    out.update({
        "status": "ok",
        "sigma_p": rc.attrs["sigma_p"],
        "risk_contrib": rc,
        "corr": corr,
        "avg_corr_window": risk.avg_pairwise(corr),
        "rolling_avg_corr": risk.rolling_avg_corr(aligned, config["risk"]["rolling_days"]),
        "within_cross": within_vs_cross_corr(corr, list(w_all.index), sector_map,
                                             config["sector"]["min_pairs"]),
    })
    if market is not None:
        out["downside"] = risk.downside_correlation(aligned, market, config["risk"]["downside_quantile"],
                                                    config["risk"]["downside_small_sample"])
        full_hist = returns if end is None else returns[returns.index < pd.Timestamp(end)]
        out["stress"] = risk.stress_test(full_hist, market if end is None else market[market.index < pd.Timestamp(end)],
                                         w_all, config["stress"]["worst_window_days"])
    if cluster_info is not None:
        out["hidden"] = hidden_concentration(w_all, cluster_info["clusters"], sector_map,
                                             config["risk"]["flag_single_sector"])
        out["not_clustered"] = [s for s in w_all.index if s not in cluster_info["clusters"].index]
    return out


# ---------------------------------------------------------------------------
# page 3: pre-trade simulation
# ---------------------------------------------------------------------------
def apply_trade(holdings: dict, trade: dict) -> dict:
    """New money (default): V -> V + amount. 'from_holdings': amounts taken from named stocks."""
    after = {s: float(a) for s, a in holdings.items()}
    sym, amt = trade["symbol"], float(trade["amount"])
    if amt <= 0:
        raise ValueError("จำนวนเงินของแผนต้องมากกว่า 0")
    funding = trade.get("funding", "new_money")
    if funding == "from_holdings":
        src = trade.get("fund_from") or {}
        if not src:
            raise ValueError("ต้องระบุหุ้นในพอร์ตที่จะนำเงินมาใช้")
        if abs(sum(src.values()) - amt) > 1e-6 * max(amt, 1):
            raise ValueError("ผลรวมเงินที่นำมาจากหุ้นอื่นต้องเท่ากับจำนวนเงินของแผน")
        for s, a in src.items():
            if s not in after or after[s] + 1e-9 < a:
                raise ValueError(f"{s}: จำนวนเงินที่นำมาใช้เกินมูลค่าที่ถืออยู่")
            after[s] -= a
            if after[s] <= 1e-9:
                del after[s]
    elif funding != "new_money":
        raise ValueError(f"funding ไม่รู้จัก: {funding}")
    after[sym] = after.get(sym, 0.0) + amt
    return after


def simulate_trade(holdings: dict, trade: dict, returns: pd.DataFrame, config: dict,
                   sector_map: pd.DataFrame | None = None, cluster_info: dict | None = None,
                   end=None, exclude=None, bootstrap: bool = True) -> dict:
    """Before/after σp, weights, %CCR of the new stock, correlation, Δσ, CI, labels, explanations.

    Uses only returns strictly before `end` (if given). Returns a dict consumed by rules.evaluate_rules.
    """
    exclude = list(exclude or [])
    sym = trade["symbol"]
    before = {s: float(a) for s, a in holdings.items() if s not in exclude and a > 0}
    after_all = apply_trade(holdings, trade)
    after = {s: a for s, a in after_all.items() if s not in exclude}
    rw, hist, window = _prepare(after, returns, config, end, extra_symbols=list(before))
    res = {"trade": dict(trade), "window": window, "history": hist, "excluded": exclude,
           "budget": None, "status": "ok"}

    insuff = hist[hist["level"] == "insufficient"]
    if len(insuff):
        res["status"] = "R1"
        res["r1"] = [{"symbol": s, "n_days": int(r.n_days), "is_new": s == sym,
                      "text": r1_text(s, int(r.n_days), config, bool(r.in_data))}
                     for s, r in insuff.iterrows()]
        res["can_exclude"] = [s for s in insuff.index if s != sym]
        return res

    union = sorted(set(before) | set(after))
    aligned = rw[union].dropna()
    res["n_aligned_days"] = int(len(aligned))
    if len(aligned) < config["risk"]["min_days_any"]:
        res["status"] = "R1"
        res["r1"] = [{"symbol": "พอร์ต", "n_days": len(aligned), "is_new": False,
                      "text": f"ประเมินไม่ได้: หุ้นในพอร์ตและหุ้นใหม่มีวันที่ข้อมูลตรงกันเพียง {len(aligned)} วัน "
                              f"(ต้องการอย่างน้อย {config['risk']['min_days_any']} วัน)"}]
        res["can_exclude"] = []
        return res
    res["period"] = (aligned.index[0], aligned.index[-1])

    ppy = config["risk"]["periods_per_year"]
    wb = risk.normalize_weights(before) if before else pd.Series(dtype=float)
    wa = risk.normalize_weights(after)
    cov = risk.cov_matrix(aligned, config["risk"]["cov_method"])
    sig_b = risk.portfolio_vol(wb, cov, ppy) if len(wb) else 0.0
    sig_a = risk.portfolio_vol(wa, cov, ppy)
    rc_a = risk.risk_contributions(wa, cov, ppy)
    d = sig_a - sig_b
    dpct = d / sig_b if sig_b > 0 else float("inf")
    res.update(sigma_before=sig_b, sigma_after=sig_a, delta=d, delta_pct=dpct,
               weights_before=wb, weights_after=wa, risk_contrib_after=rc_a,
               new_pct_ccr=float(rc_a.loc[sym, "pct_ccr"]), new_weight=float(wa[sym]))
    if len(wb):
        others = [s for s in wb.index if s != sym]
        if others:
            pb = _port_returns(aligned, wb[others] / wb[others].sum())
            res["corr_new_vs_portfolio"] = float(aligned[sym].corr(pb))
        else:
            res["corr_new_vs_portfolio"] = None
    else:
        res["corr_new_vs_portfolio"] = None

    # history level of the whole calculation (worst stock, and the aligned dates)
    levels = list(hist.loc[union, "level"])
    if len(aligned) < config["risk"]["min_days_full"]:
        levels.append("limited")
    hist_level = "limited" if "limited" in levels else "full"
    res["history_level"] = hist_level

    if bootstrap and len(wb):
        u = config["uncertainty"]
        bb = block_bootstrap(aligned, wb, wa, B=u["B"], block_len=u["block_len"], seed=u["seed"],
                             ci=u["ci"], periods=ppy)
        # point estimate shown = the same Ledoit-Wolf estimate
        res["ci"] = bb
        rel = relative_width(bb["sigma_after"])
        raw_conf = confidence_label(rel, config["labels"]["confidence_rel_width"])
        res.update(rel_width=rel, confidence_raw=raw_conf,
                   confidence=cap_confidence(raw_conf, hist_level))
    res["impact"] = impact_label(dpct, config["labels"]["impact_dsigma_pct"]) if np.isfinite(dpct) else "high"

    if sector_map is not None:
        swb = sector_weights(wb, sector_map) if len(wb) else pd.Series(dtype=float)
        swa = sector_weights(wa, sector_map)
        res["sector_weights_before"], res["sector_weights_after"] = swb, swa
        res["concentration_after"] = risk.concentration(wa, sector_of(wa.index, sector_map), config)
    res["explanations"] = _explain(res, sym, sector_map, cluster_info, config)
    return res


def _explain(res: dict, sym: str, sector_map, cluster_info, config) -> list[str]:
    ex = [f"แผนนี้เปลี่ยนความผันผวนของพอร์ต (ต่อปี) จาก {res['sigma_before']:.1%} เป็น "
          f"{res['sigma_after']:.1%} ({res['delta']:+.1%} หรือ {res['delta_pct']:+.0%} เทียบกับเดิม)"
          if res["sigma_before"] > 0 else f"ความผันผวนของพอร์ตหลังแผน {res['sigma_after']:.1%}"]
    rho = res.get("corr_new_vs_portfolio")
    if rho is not None:
        ex.append(f"{sym} มี correlation กับพอร์ตเดิม {rho:.2f} (ระดับ{corr_level_th(rho, config)}) "
                  f"จาก {res['n_aligned_days']} วัน")
    ex.append(f"{sym} มีสัดส่วนเงิน {res['new_weight']:.0%} ของพอร์ตหลังแผน และคิดเป็น "
              f"{res['new_pct_ccr']:.0%} ของความเสี่ยงรวม")
    if sector_map is not None:
        g = sector_of([sym], sector_map)[sym]
        b = float(res["sector_weights_before"].get(g, 0.0))
        a = float(res["sector_weights_after"].get(g, 0.0))
        ex.append(f"น้ำหนักกลุ่ม {g} ({SECTOR_TAG}) เปลี่ยนจาก {b:.0%} เป็น {a:.0%}")
        for f in res["concentration_after"]["flags"]:
            ex.append("หลังแผน: " + f["text"])
    if cluster_info is not None and sector_map is not None:
        cl = cluster_info["clusters"]
        if sym in cl.index:
            names = name_clusters(cl, sector_map)
            secs = sector_of(list(res["weights_after"].index), sector_map)
            mates = [s for s in res["weights_before"].index
                     if s != sym and s in cl.index and cl[s] == cl[sym] and secs[s] != secs[sym]]
            if mates:
                ex.append(f"{sym} อยู่ใน{names[int(cl[sym])]['name']} เดียวกับ {', '.join(mates)} "
                          f"ในพอร์ต แม้จะอยู่ต่างกลุ่มอุตสาหกรรม ({SECTOR_TAG})")
        else:
            ex.append(f"{sym}: ข้อมูลไม่พอสำหรับจัดกลุ่มตามการเคลื่อนไหวของราคา")
    return ex
