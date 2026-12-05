"""Synthetic prices for demos and tests (spec §3.9).

Factor model: r = beta * market + loading * sector + idiosyncratic.
All parameters come from config.synthetic — none are estimated from the real file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config

# Abbreviations only for the demo sector map (used when no sector_map file exists)
_DEMO_GROUPS = {
    "Tourism_Aviation_Hotels": ("TRV", "ท่องเที่ยว การบิน โรงแรม"),
    "Telecom_Media": ("TEL", "สื่อสารและสื่อ"),
    "NonBank_Finance_Insurance": ("FIN", "การเงินนอกธนาคารและประกัน"),
    "Property_Commercial_Industrial": ("PCI", "อสังหาฯ พาณิชย์และนิคม"),
    "Property_Residential": ("PRS", "อสังหาฯ ที่อยู่อาศัย"),
    "Consumer_FB": ("CFB", "อาหารและเครื่องดื่ม"),
    "Energy_Petrochem": ("ENG", "พลังงานและปิโตรเคมี"),
    "Banks": ("BNK", "ธนาคาร"),
    "Healthcare": ("HLT", "การแพทย์"),
    "Power_Utilities": ("PWR", "โรงไฟฟ้าและสาธารณูปโภค"),
    "Transport_Logistics": ("TRN", "ขนส่งและโลจิสติกส์"),
    "Retail_Commerce": ("RTL", "ค้าปลีก"),
    "Agro_Food_Rubber": ("AGR", "เกษตรและยาง"),
    "Electronics": ("ELC", "อิเล็กทรอนิกส์"),
    "Construction_Materials": ("CON", "วัสดุก่อสร้าง"),
}


def demo_sector_map(config: dict | None = None) -> pd.DataFrame:
    """Fake symbols (e.g. BNK1) per group. Only for demos/tests without a sector_map file."""
    config = config or load_config()
    k = config["synthetic"]["demo_map_stocks_per_sector"]
    rows = []
    for g in config["sector"]["groups"]:
        abbr, th = _DEMO_GROUPS.get(g, (g[:3].upper(), g))
        for i in range(1, k + 1):
            rows.append({"symbol": f"{abbr}{i}", "sector_group": g, "sector_th": th,
                         "confidence": "H", "note": "สัญลักษณ์สมมติสำหรับเดโม"})
    df = pd.DataFrame(rows)
    df.attrs.update(missing_optional=[], path="demo", unknown_groups=[])
    return df


def generate_synthetic_prices(symbols, start, n_days, seed, sector_map=None,
                              config: dict | None = None) -> pd.DataFrame:
    """Same columns as load_prices: date, symbol, adjClose, totalVolume, marketCap, totalValue.

    Includes: one simulated market fall, one suspended stock (zero rows like the API),
    one stock with a single zero row, one late-listed stock (short history).
    Same seed -> identical output.
    """
    config = config or load_config()
    p = config["synthetic"]
    rng = np.random.default_rng(seed)
    symbols = list(dict.fromkeys(symbols))
    n = len(symbols)
    dates = pd.bdate_range(start=pd.Timestamp(start), periods=n_days)
    T = len(dates)

    if sector_map is not None:
        sec_lookup = sector_map.set_index("symbol")["sector_group"]
        sectors = [sec_lookup.get(s, "Unmapped") for s in symbols]
    else:
        sectors = ["All"] * n
    uniq = sorted(set(sectors))
    sec_idx = np.array([uniq.index(s) for s in sectors])

    # factors
    mkt_vol = np.full(T, p["market_vol_daily"])
    mkt_drift = np.full(T, p["drift_daily"])
    cr = p["crash"]
    c0 = min(cr["start_day"], max(T - cr["length"], 0))   # keep the fall inside short samples
    c1 = min(c0 + cr["length"], T)
    mkt_vol[c0:c1] *= cr["vol_mult"]
    mkt_drift[c0:c1] = cr["market_drift_daily"]
    market = mkt_drift + mkt_vol * rng.standard_normal(T)
    sector_f = p["sector_vol_daily"] * rng.standard_normal((T, len(uniq)))
    sector_f[c0:c1] *= cr["vol_mult"] ** 0.5

    # a few stocks follow another sector's factor -> "moves like another group" demo (§4.3)
    order = list(rng.permutation(n))
    factor_idx = sec_idx.copy()
    moves_like = {}
    if len(uniq) > 1:
        for i in order[3:3 + int(p.get("cross_sector_stocks", 0))]:
            choices = [k for k in range(len(uniq)) if k != sec_idx[i]]
            factor_idx[i] = choices[int(rng.integers(len(choices)))]
            moves_like[symbols[i]] = uniq[factor_idx[i]]

    beta = rng.uniform(*p["beta_range"], size=n)
    load = rng.uniform(*p["sector_loading_range"], size=n)
    idio_scale = p["idio_vol_daily"] * rng.uniform(0.7, 1.3, size=n)
    idio = rng.standard_normal((T, n)) * idio_scale
    rets = market[:, None] * beta + sector_f[:, factor_idx] * load + idio  # log returns

    p0 = np.exp(rng.uniform(np.log(p["price_range"][0]), np.log(p["price_range"][1]), size=n))
    shares = np.exp(rng.uniform(np.log(p["shares_range"][0]), np.log(p["shares_range"][1]), size=n))
    price = p0 * np.exp(np.cumsum(rets, axis=0))
    price = np.round(price, 2)
    turnover = rng.uniform(*p["turnover_range"], size=n) * np.exp(0.4 * rng.standard_normal((T, n)))
    volume = np.round(shares * turnover / 100) * 100
    mcap = price * shares
    value = volume * price

    traded = np.ones((T, n), dtype=bool)
    listed = np.ones((T, n), dtype=bool)
    special = {"moves_like": moves_like}
    if n >= 3:
        i_halt, i_zero, i_short = order[0], order[1], order[2]
        h = p["halted_stock"]
        h0 = min(h["start_day"], max(T - h["length"] - 1, 0))
        traded[h0:h0 + min(h["length"], T // 2), i_halt] = False
        traded[min(p["single_zero_day_stock"]["day"], T - 2), i_zero] = False
        listing = max(T - p["short_history_stock"]["listing_day_from_end"], 0)
        listed[:listing, i_short] = False
        special |= {"halted": symbols[i_halt], "single_zero_day": symbols[i_zero],
                   "short_history": symbols[i_short], "crash_days": [str(dates[c0].date()),
                                                                     str(dates[c1 - 1].date())]}

    rows = {
        "date": np.repeat(dates.values, n),
        "symbol": np.tile(np.array(symbols, dtype=object), T),
        "adjClose": price.ravel(),
        "totalVolume": volume.ravel(),
        "marketCap": mcap.ravel(),
        "totalValue": value.ravel(),
    }
    df = pd.DataFrame(rows)
    tr = traded.ravel()
    # non-trading rows look like the API: prices/volume 0, marketCap empty
    df.loc[~tr, ["adjClose", "totalVolume", "totalValue"]] = 0.0
    df.loc[~tr, "marketCap"] = np.nan
    df = df[listed.ravel()].sort_values(["symbol", "date"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    df.attrs["synthetic_info"] = special
    return df
