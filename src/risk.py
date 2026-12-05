"""Portfolio risk: concentration, covariance, risk contribution, correlation, stress (spec §4.1-4.5)."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from .wording import SECTOR_TAG

# ---------------------------------------------------------------------------
# 4.1 concentration
# ---------------------------------------------------------------------------


def normalize_weights(amounts: pd.Series | dict) -> pd.Series:
    a = pd.Series(amounts, dtype=float)
    if (a < 0).any():
        raise ValueError("amount ต้องไม่ติดลบ")
    total = a.sum()
    if total <= 0:
        raise ValueError("มูลค่าพอร์ตรวมต้องมากกว่า 0")
    return a / total


def concentration(w: pd.Series, sectors: pd.Series, config: dict) -> dict:
    """Stock/sector weights, top-3, HHI, effective N and factual flags."""
    w = w[w > 0].sort_values(ascending=False)
    sec = sectors.reindex(w.index).fillna("Unmapped")
    sw = w.groupby(sec).sum().sort_values(ascending=False)
    hhi = float((w ** 2).sum())
    flags = []
    for s, v in w.items():
        if v > config["risk"]["flag_single_stock"]:
            flags.append({"type": "stock", "name": s, "weight": float(v),
                          "text": f"{v:.0%} ของพอร์ตอยู่ในหุ้น {s}"})
    for g, v in sw.items():
        if v > config["risk"]["flag_single_sector"]:
            flags.append({"type": "sector", "name": g, "weight": float(v),
                          "text": f"{v:.0%} ของพอร์ตอยู่ในกลุ่ม {g} ({SECTOR_TAG})"})
    return {
        "weights": w,
        "sector_weights": sw,
        "top3_weight": float(w.iloc[:3].sum()),
        "hhi": hhi,
        "effective_n": 1.0 / hhi if hhi > 0 else None,
        "flags": flags,
    }


def liquidity_flags(amounts: pd.Series, clean: pd.DataFrame, config: dict, end=None) -> list[dict]:
    """Fact only: amount above X% of the 20-day average traded value (totalValue)."""
    if clean["totalValue"].isna().all():
        return []
    days = config["risk"]["liquidity_adv_days"]
    pct = config["risk"]["liquidity_flag_pct_adv"]
    c = clean if end is None else clean[clean["date"] < pd.Timestamp(end)]
    out = []
    for s, amt in amounts.items():
        tv = c.loc[c["symbol"] == s, "totalValue"].dropna().tail(days)
        if len(tv) == 0:
            continue
        adv = float(tv.mean())
        if adv > 0 and amt > pct * adv:
            out.append({"symbol": s, "amount": float(amt), "adv": adv, "n_days": len(tv),
                        "text": f"จำนวนเงินใน {s} เท่ากับ {amt / adv:.0%} ของมูลค่าการเทรดเฉลี่ย "
                                f"{len(tv)} วันล่าสุด"})
    return out


def theme_exposure(w: pd.Series, theme: list[str]) -> dict:
    members = [s for s in w.index if s in set(theme)]
    return {"weight": float(w[members].sum()) if members else 0.0, "members": members}


# ---------------------------------------------------------------------------
# covariance (Ledoit-Wolf) and 4.4 risk contribution
# ---------------------------------------------------------------------------


def ledoit_wolf_batch(X: np.ndarray) -> np.ndarray:
    """Vectorised Ledoit-Wolf covariance for a batch: X shape (B, T, N) -> (B, N, N).

    Same formula as sklearn.covariance.ledoit_wolf (assume_centered=False); used by
    the bootstrap for speed and tested against sklearn.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 2:
        return ledoit_wolf_batch(X[None])[0]
    B, T, N = X.shape
    Xc = X - X.mean(axis=1, keepdims=True)
    emp = np.einsum("bti,btj->bij", Xc, Xc) / T
    if N == 1:
        return emp
    X2 = Xc ** 2
    emp_trace = X2.sum(axis=1) / T                     # (B, N)
    mu = emp_trace.sum(axis=1) / N                     # (B,)
    beta_ = (X2.sum(axis=2) ** 2).sum(axis=1)           # sum(X2.T @ X2)
    delta_ = (emp ** 2).sum(axis=(1, 2))                # sum((X.T @ X)**2) / T**2
    beta = (beta_ / T - delta_) / (N * T)
    delta = (delta_ - 2.0 * mu * emp_trace.sum(axis=1) + N * mu ** 2) / N
    beta = np.minimum(beta, delta)
    shrink = np.where(beta == 0, 0.0, beta / np.where(delta == 0, 1.0, delta))
    eye = np.eye(N)[None]
    return (1 - shrink)[:, None, None] * emp + (shrink * mu)[:, None, None] * eye


def cov_matrix(returns: pd.DataFrame, method: str = "ledoit_wolf") -> pd.DataFrame:
    """Daily covariance of individual stocks (aligned returns, no NaN allowed)."""
    if returns.isna().any().any():
        raise ValueError("cov_matrix ต้องการผลตอบแทนที่จัดวันที่ร่วมกันแล้ว (ไม่มีค่าว่าง)")
    if method == "ledoit_wolf":
        if returns.shape[1] == 1:
            c = np.atleast_2d(returns.var(ddof=0).values)
        else:
            c = LedoitWolf().fit(returns.values).covariance_
    elif method == "sample":
        c = returns.cov().values
    else:
        raise ValueError(f"unknown cov method {method}")
    return pd.DataFrame(c, index=returns.columns, columns=returns.columns)


def portfolio_vol(w: pd.Series, cov: pd.DataFrame, periods: int = 252) -> float:
    w = w.reindex(cov.index).fillna(0.0).values
    return float(np.sqrt(w @ cov.values @ w * periods))


def risk_contributions(w: pd.Series, cov: pd.DataFrame, periods: int = 252) -> pd.DataFrame:
    """MCR_i = (Σw)_i/σp, CCR_i = w_i·MCR_i, %CCR_i = CCR_i/σp (annualised Σ)."""
    wv = w.reindex(cov.index).fillna(0.0)
    S = cov.values * periods
    sig = float(np.sqrt(wv.values @ S @ wv.values))
    mcr = S @ wv.values / sig
    ccr = wv.values * mcr
    df = pd.DataFrame({"weight": wv.values, "mcr": mcr, "ccr": ccr, "pct_ccr": ccr / sig},
                      index=cov.index)
    df["risk_minus_weight"] = df["pct_ccr"] - df["weight"]
    df.attrs["sigma_p"] = sig
    return df.sort_values("pct_ccr", ascending=False)


# ---------------------------------------------------------------------------
# 4.2 correlation
# ---------------------------------------------------------------------------


def corr_matrix(returns: pd.DataFrame, min_periods: int = 60) -> pd.DataFrame:
    """Pairwise Pearson on log returns, each pair uses dates where both have data."""
    return returns.corr(min_periods=min_periods)


def avg_pairwise(corr: pd.DataFrame) -> float | None:
    a = corr.values
    iu = np.triu_indices_from(a, k=1)
    v = a[iu]
    v = v[~np.isnan(v)]
    return float(v.mean()) if len(v) else None


def rolling_avg_corr(returns: pd.DataFrame, window: int = 60) -> pd.Series:
    """Mean pairwise rolling correlation of the given (aligned) stocks."""
    cols = list(returns.columns)
    if len(cols) < 2:
        return pd.Series(dtype=float)
    parts = [returns[a].rolling(window).corr(returns[b]) for a, b in combinations(cols, 2)]
    return pd.concat(parts, axis=1).mean(axis=1).dropna().rename("avg_corr")


def downside_correlation(returns: pd.DataFrame, market: pd.Series, quantile: float = 0.10,
                         small_sample: int = 30) -> dict:
    """Correlation on the days the synthetic index is in its bottom quantile vs all days."""
    m = market.reindex(returns.index).dropna()
    r = returns.loc[m.index]
    cut = m.quantile(quantile)
    down_days = m.index[m <= cut]
    c_all = r.corr()
    c_down = r.loc[down_days].corr() if len(down_days) > 2 else None
    return {
        "corr_all": c_all,
        "corr_down": c_down,
        "avg_all": avg_pairwise(c_all),
        "avg_down": avg_pairwise(c_down) if c_down is not None else None,
        "n_days_all": int(len(m)),
        "n_days_down": int(len(down_days)),
        "small_sample": len(down_days) < small_sample,
        "threshold": float(cut),
    }


# ---------------------------------------------------------------------------
# 4.5 historical adverse movement (simple stress test)
# ---------------------------------------------------------------------------


def _max_drawdown(log_ret: pd.Series) -> dict:
    lvl = np.exp(log_ret.fillna(0).cumsum())
    peak = lvl.cummax().clip(lower=1.0)  # starting level = 1
    dd = lvl / peak - 1
    trough = dd.idxmin()
    peak_date = lvl.loc[:trough].idxmax()
    return {"max_drawdown": float(dd.min()), "peak": peak_date, "trough": trough}


def worst_window(log_ret: pd.Series, days: int) -> dict:
    roll = log_ret.rolling(days).sum().dropna()
    end = roll.idxmin()
    idx = log_ret.index.get_loc(end)
    start = log_ret.index[idx - days + 1]
    return {"start": start, "end": end, "return": float(np.expm1(roll.min()))}


def _scenario_portfolio(returns: pd.DataFrame, weights: pd.Series, dates) -> dict:
    """Cumulative return per stock over `dates`; stocks lacking any day are excluded."""
    sub = returns.reindex(index=dates, columns=weights.index)
    has_all = sub.notna().all()
    included = [s for s in weights.index if has_all[s]]
    excluded = [s for s in weights.index if not has_all[s]]
    stock_ret = np.expm1(sub[included].sum())
    w_inc = weights[included]
    port = float((w_inc / w_inc.sum() * stock_ret).sum()) if len(included) else None
    return {"portfolio_return": port, "stock_returns": stock_ret.to_dict(),
            "included": included, "excluded": excluded,
            "excluded_weight": float(weights[excluded].sum())}


def stress_test(returns: pd.DataFrame, market: pd.Series, weights: pd.Series,
                worst_days: int = 5) -> dict:
    """Scenarios from the data: (a) worst N-day index fall, (b) deepest index drawdown.

    Also portfolio max drawdown, worst day, worst N-day using current weights on
    history (dates where all holdings have returns).
    """
    m = market.dropna()
    a = worst_window(m, worst_days)
    a_dates = m.loc[a["start"]:a["end"]].index
    dd = _max_drawdown(m)
    b_dates = m.loc[dd["peak"]:dd["trough"]].index[1:]  # returns after the peak close
    if len(b_dates) == 0:
        b_dates = m.loc[dd["peak"]:dd["trough"]].index
    scen = {
        "worst_window": {**a, "days": worst_days, "index_return": a["return"],
                         **_scenario_portfolio(returns, weights, a_dates)},
        "deepest_drawdown": {"start": dd["peak"], "end": dd["trough"],
                             "index_return": dd["max_drawdown"],
                             **_scenario_portfolio(returns, weights, b_dates)},
    }
    aligned = returns[weights.index].dropna()
    hist = {}
    if len(aligned) > worst_days:
        simple = np.expm1(aligned)
        port = np.log1p(simple @ weights.values)
        port = pd.Series(port, index=aligned.index)
        pdd = _max_drawdown(port)
        hist = {
            "n_days": int(len(aligned)),
            "first_date": aligned.index[0], "last_date": aligned.index[-1],
            "max_drawdown": pdd["max_drawdown"], "mdd_peak": pdd["peak"], "mdd_trough": pdd["trough"],
            "worst_day": float(np.expm1(port.min())), "worst_day_date": port.idxmin(),
            "worst_window": worst_window(port, worst_days),
        }
    return {"scenarios": scen, "portfolio_history": hist}
