"""Team sector map and sector-level correlation (spec §3.6, §4.2 c-d).

Sectors are labels for summarising/explaining; they never enter the
covariance used for portfolio volatility.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .data import cap_weighted_returns, log_returns_long

UNMAPPED = "Unmapped"
REQUIRED = ["symbol", "sector_group", "sector_th"]
OPTIONAL = ["confidence", "note"]


def load_sector_map(path, config: dict | None = None) -> pd.DataFrame:
    """Read sector_map.csv. Required: symbol, sector_group, sector_th.

    Optional: confidence (H/M/L), note — filled with NA and reported in attrs if absent.
    """
    df = pd.read_csv(Path(path), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"sector_map ขาดคอลัมน์: {missing} (คอลัมน์ที่พบ: {list(df.columns)})")
    missing_opt = [c for c in OPTIONAL if c not in df.columns]
    for c in missing_opt:
        df[c] = ""
    df = df[REQUIRED + OPTIONAL].copy()
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()
    df["symbol"] = df["symbol"].str.upper()
    df["confidence"] = df["confidence"].str.upper()
    df = df[df["symbol"] != ""]
    dups = df.loc[df["symbol"].duplicated(), "symbol"].tolist()
    if dups:
        raise ValueError(f"sector_map มี symbol ซ้ำ: {dups}")
    df = df.reset_index(drop=True)
    df.attrs["missing_optional"] = missing_opt
    df.attrs["path"] = str(path)
    if config is not None:
        known = set(config["sector"]["groups"])
        df.attrs["unknown_groups"] = sorted(set(df["sector_group"]) - known)
    return df


def check_coverage(price_symbols, sector_map: pd.DataFrame) -> dict:
    """Symbols in prices but not in the map (shown as Unmapped) and vice versa. Never guesses."""
    ps, ms = set(price_symbols), set(sector_map["symbol"])
    return {
        "missing_in_sector_map": sorted(ps - ms),
        "missing_in_prices": sorted(ms - ps),
        "ok": ps == ms,
    }


def sector_of(symbols, sector_map: pd.DataFrame) -> pd.Series:
    m = sector_map.set_index("symbol")["sector_group"]
    return pd.Series({s: m.get(s, UNMAPPED) for s in symbols}, name="sector_group")


def sector_th_of(sector_map: pd.DataFrame) -> dict:
    d = sector_map.drop_duplicates("sector_group").set_index("sector_group")["sector_th"].to_dict()
    d[UNMAPPED] = "ไม่มีในตารางกลุ่ม"
    return d


def sector_returns(clean: pd.DataFrame, sector_map: pd.DataFrame, exclude=None,
                   config: dict | None = None, min_stocks: int | None = None) -> pd.DataFrame:
    """Cap-weighted sector returns (weights = previous-day marketCap), date x sector_group.

    exclude: symbol(s) left out (leave-one-out when comparing a stock with its own sector).
    Days where a sector has fewer than min_stocks stocks with a return -> NaN.
    """
    min_stocks = min_stocks or (config["sector"]["min_stocks_per_day"] if config else 2)
    lr = log_returns_long(clean, config)
    if exclude is not None:
        ex = [exclude] if isinstance(exclude, str) else list(exclude)
        lr = lr[~lr["symbol"].isin(ex)]
    sec = sector_map.set_index("symbol")["sector_group"]
    lr = lr.assign(sector_group=lr["symbol"].map(sec).fillna(UNMAPPED))
    frames = {}
    for g, part in lr.groupby("sector_group"):
        frames[g] = cap_weighted_returns(part, min_stocks=min_stocks)["ret"]
    out = pd.DataFrame(frames).sort_index()
    md = clean.attrs.get("market_dates")
    if md is not None and len(md) > 1:
        out = out.reindex(md[1:])
    return out


def sector_corr_matrix(sector_ret: pd.DataFrame, min_periods: int = 60) -> pd.DataFrame:
    """Pairwise Pearson correlation between sector returns (15x15)."""
    return sector_ret.corr(min_periods=min_periods)


def stock_vs_own_sector_corr(clean, returns_wide, sector_map, symbol, config,
                             dates=None) -> dict:
    """Correlation of a stock with its own sector with the stock removed (leave-one-out)."""
    sec = sector_of([symbol], sector_map)[symbol]
    if sec == UNMAPPED:
        return {"symbol": symbol, "sector_group": sec, "corr": None, "n_days": 0}
    members = sector_map.loc[sector_map["sector_group"] == sec, "symbol"]
    sr = sector_returns(clean, sector_map[sector_map["symbol"].isin(members)],
                        exclude=symbol, config=config)
    if sec not in sr:
        return {"symbol": symbol, "sector_group": sec, "corr": None, "n_days": 0}
    pair = pd.concat([returns_wide[symbol], sr[sec]], axis=1).dropna()
    if dates is not None:
        pair = pair.loc[pair.index.isin(dates)]
    n = len(pair)
    corr = float(pair.iloc[:, 0].corr(pair.iloc[:, 1])) if n > 2 else None
    return {"symbol": symbol, "sector_group": sec, "corr": corr, "n_days": n}


def within_vs_cross_corr(corr: pd.DataFrame, symbols, sector_map: pd.DataFrame,
                         min_pairs: int = 3) -> dict:
    """Average pairwise correlation of portfolio stocks: same sector vs different sector.

    Always reports the number of pairs; flags groups with fewer than min_pairs pairs.
    """
    symbols = [s for s in symbols if s in corr.index]
    sec = sector_of(symbols, sector_map)
    within, cross, by_group = [], [], {}
    for a, b in combinations(symbols, 2):
        v = corr.loc[a, b]
        if pd.isna(v):
            continue
        if sec[a] == sec[b] and sec[a] != UNMAPPED:
            within.append(v)
            by_group.setdefault(sec[a], []).append(v)
        else:
            cross.append(v)
    groups = {
        g: {"mean": float(np.mean(v)), "n_pairs": len(v), "few_pairs": len(v) < min_pairs}
        for g, v in by_group.items()
    }
    return {
        "within_mean": float(np.mean(within)) if within else None,
        "within_n_pairs": len(within),
        "within_few_pairs": len(within) < min_pairs,
        "cross_mean": float(np.mean(cross)) if cross else None,
        "cross_n_pairs": len(cross),
        "by_group": groups,
    }


def sector_weights(weights: pd.Series, sector_map: pd.DataFrame) -> pd.Series:
    sec = sector_of(weights.index, sector_map)
    return weights.groupby(sec).sum().sort_values(ascending=False)
