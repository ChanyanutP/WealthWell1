import numpy as np
import pandas as pd
import pytest
from sklearn.covariance import ledoit_wolf

from src import risk
from src.data import window_slice
from src.rules import budget_status, evaluate_rules
from src.simulate import analyze_portfolio, apply_trade, simulate_trade
from src.uncertainty import (block_bootstrap, block_bootstrap_indices, cap_confidence,
                             confidence_label, impact_label)


def full_syms(returns, cfg, n=5, skip=()):
    w = window_slice(returns, cfg["risk"]["window_days"])
    ok = [s for s in w.columns if w[s].notna().sum() >= 250 and s not in skip]
    return ok[:n]


def test_weights_sum_to_one():
    w = risk.normalize_weights({"A": 100, "B": 300})
    assert np.isclose(w.sum(), 1.0) and np.isclose(w["B"], 0.75)
    with pytest.raises(ValueError):
        risk.normalize_weights({"A": 0})


def test_ccr_sums_to_sigma(returns, cfg):
    syms = full_syms(returns, cfg, 6)
    R = window_slice(returns, 250)[syms].dropna()
    cov = risk.cov_matrix(R)
    w = risk.normalize_weights(dict(zip(syms, [1, 2, 3, 1, 2, 1])))
    rc = risk.risk_contributions(w, cov)
    assert np.isclose(rc["ccr"].sum(), rc.attrs["sigma_p"])
    assert np.isclose(rc["pct_ccr"].sum(), 1.0)
    assert np.isclose(rc.attrs["sigma_p"], risk.portfolio_vol(w, cov))


def test_single_stock_sigma_equals_stock(returns, cfg):
    s = full_syms(returns, cfg, 1)[0]
    R = window_slice(returns, 250)[[s]].dropna()
    cov = risk.cov_matrix(R)
    assert np.isclose(risk.portfolio_vol(pd.Series({s: 1.0}), cov), R[s].std(ddof=0) * np.sqrt(252))


def test_ledoit_wolf_batch_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3, 120, 7)) @ rng.standard_normal((7, 7)) * 0.01
    batch = risk.ledoit_wolf_batch(X)
    for b in range(3):
        assert np.allclose(batch[b], ledoit_wolf(X[b])[0], rtol=1e-10, atol=1e-14)


def test_concentration_flags(cfg):
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    sec = pd.Series({"A": "Banks", "B": "Banks", "C": "Energy_Petrochem"})
    c = risk.concentration(w, sec, cfg)
    assert np.isclose(c["hhi"], 0.38) and np.isclose(c["effective_n"], 1 / 0.38)
    assert np.isclose(c["top3_weight"], 1.0)
    texts = [f["text"] for f in c["flags"]]
    assert any("A" in t for t in texts) and any("Banks" in t and "จัดกลุ่มโดยทีม" in t for t in texts)


def test_downside_correlation_reports_days(returns, market, cfg):
    R = window_slice(returns, 250)[full_syms(returns, cfg, 4)].dropna()
    d = risk.downside_correlation(R, market, 0.10)
    assert d["n_days_down"] == pytest.approx(0.10 * d["n_days_all"], abs=2)
    assert d["small_sample"] is True


def test_rolling_avg_corr(returns, cfg):
    R = window_slice(returns, 250)[full_syms(returns, cfg, 3)].dropna()
    s = risk.rolling_avg_corr(R, 60)
    assert len(s) == len(R) - 59 and s.between(-1, 1).all()


def test_stress_test(returns, market, cfg, info):
    syms = full_syms(returns, cfg, 3) + [info["short_history"]]
    w = risk.normalize_weights({s: 1 for s in syms})
    st = risk.stress_test(returns, market, w, 5)
    a = st["scenarios"]["worst_window"]
    assert a["index_return"] < 0 and len(market.loc[a["start"]:a["end"]]) == 5
    assert info["short_history"] in a["excluded"]
    assert st["scenarios"]["deepest_drawdown"]["index_return"] <= a["index_return"] + 1e-12
    assert st["portfolio_history"]["max_drawdown"] < 0


def test_bootstrap_seed_reproducible(returns, cfg):
    syms = full_syms(returns, cfg, 4)
    R = window_slice(returns, 250)[syms].dropna()
    wb = pd.Series({s: 0.25 for s in syms[:4]})
    wa = wb.copy() * 0.8
    wa[syms[0]] += 0.2
    a = block_bootstrap(R, wb, wa, B=100, seed=1)
    b = block_bootstrap(R, wb, wa, B=100, seed=1)
    c = block_bootstrap(R, wb, wa, B=100, seed=2)
    assert a == b and a["sigma_after"]["lo"] != c["sigma_after"]["lo"]
    assert a["sigma_after"]["lo"] <= a["sigma_after"]["est"] <= a["sigma_after"]["hi"]


def test_block_indices_shape_and_blocks():
    idx = block_bootstrap_indices(23, 10, 5, 0)
    assert idx.shape == (10, 23) and idx.max() < 23
    assert (np.diff(idx[0][:5]) == 1).all()


def test_labels(cfg):
    assert confidence_label(0.1) == "high" and confidence_label(0.3) == "medium" and confidence_label(0.5) == "low"
    assert cap_confidence("high", "limited") == "medium" and cap_confidence("low", "limited") == "low"
    assert cap_confidence("high", "full") == "high"
    assert impact_label(0.02) == "low" and impact_label(-0.07) == "medium" and impact_label(0.2) == "high"
    assert budget_status(0.10, 0.15) == "within" and budget_status(0.13, 0.15) == "near"
    assert budget_status(0.16, 0.15) == "over"


def test_apply_trade_funding():
    h = {"A": 100.0, "B": 100.0}
    assert apply_trade(h, {"symbol": "C", "amount": 50}) == {"A": 100, "B": 100, "C": 50}
    out = apply_trade(h, {"symbol": "C", "amount": 50, "funding": "from_holdings", "fund_from": {"A": 50}})
    assert out == {"A": 50, "B": 100, "C": 50}
    with pytest.raises(ValueError):
        apply_trade(h, {"symbol": "C", "amount": 50, "funding": "from_holdings", "fund_from": {"A": 150}})


def test_simulate_trade_full(returns, cfg, smap):
    syms = full_syms(returns, cfg, 5)
    h = {s: 100_000 for s in syms[:4]}
    sim = simulate_trade(h, {"symbol": syms[4], "amount": 100_000}, returns, cfg, smap)
    assert sim["status"] == "ok"
    assert np.isclose(sim["weights_after"].sum(), 1) and np.isclose(sim["new_weight"], 0.2)
    assert np.isclose(sim["delta"], sim["sigma_after"] - sim["sigma_before"])
    assert sim["ci"]["sigma_after"]["est"] == pytest.approx(sim["sigma_after"])
    assert sim["confidence"] in {"high", "medium", "low"}
    assert sim["corr_new_vs_portfolio"] is not None
    rule = evaluate_rules(sim, 0.15, cfg)
    assert rule.rule in {"R2", "R3", "R4", "R5"}


def test_short_history_new_stock_is_r1(returns, cfg, smap, info):
    syms = full_syms(returns, cfg, 3)
    s = info["short_history"]
    n = int(window_slice(returns, 250)[s].notna().sum())
    sim = simulate_trade({x: 1 for x in syms}, {"symbol": s, "amount": 1}, returns, cfg, smap)
    rule = evaluate_rules(sim, 0.15, cfg)
    assert rule.rule == "R1" and f"{n} วัน" in rule.message and s in rule.message
    assert sim["can_exclude"] == []


def test_short_history_holding_can_be_excluded(returns, cfg, smap, info):
    syms = full_syms(returns, cfg, 4)
    s = info["short_history"]
    h = {**{x: 1 for x in syms[:3]}, s: 1}
    sim = simulate_trade(h, {"symbol": syms[3], "amount": 1}, returns, cfg, smap)
    assert sim["status"] == "R1" and sim["can_exclude"] == [s]
    sim2 = simulate_trade(h, {"symbol": syms[3], "amount": 1}, returns, cfg, smap, exclude=[s])
    assert sim2["status"] == "ok" and sim2["excluded"] == [s]
    assert s not in sim2["weights_after"].index


def test_analyze_portfolio(returns, cfg, smap, market):
    syms = full_syms(returns, cfg, 5)
    a = analyze_portfolio({s: 1 for s in syms}, returns, cfg, smap, market)
    assert a["status"] == "ok" and a["n_aligned_days"] >= 120
    assert np.isclose(a["risk_contrib"]["pct_ccr"].sum(), 1)


def _sim(s, hi, conf):
    return {"status": "ok", "sigma_after": s, "ci": {"sigma_after": {"est": s, "lo": s * 0.9, "hi": hi}},
            "confidence": conf}


def test_rule_order(cfg):
    assert evaluate_rules(_sim(0.16, 0.18, "high"), 0.15, cfg).rule == "R2"
    r3 = evaluate_rules(_sim(0.148, 0.169, "high"), 0.15, cfg)
    assert r3.rule == "R3" and r3.r3_triggered and "16.9%" in r3.message
    assert evaluate_rules(_sim(0.148, 0.169, "low"), 0.15, cfg).rule == "R3"  # R3 shown at every confidence
    assert evaluate_rules(_sim(0.10, 0.14, "low"), 0.15, cfg).rule == "R4"
    r5 = evaluate_rules(_sim(0.10, 0.12, "medium"), 0.15, cfg)
    assert r5.rule == "R5" and r5.budget_status == "within" and np.isclose(r5.headroom, 0.05)
    assert evaluate_rules(_sim(0.13, 0.14, "high"), 0.15, cfg).budget_status == "near"
    assert evaluate_rules({"status": "R1", "r1": [{"text": "x"}]}, 0.15, cfg).rule == "R1"
