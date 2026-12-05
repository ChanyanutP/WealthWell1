"""Data loader — the ONLY module that touches the data source (spec §3.2).

Internal standard column names (what every other module sees):
    date, symbol, adjClose, totalVolume, marketCap, totalValue
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config, resolve_path

STD_NAMES = {
    "date": "date",
    "symbol": "symbol",
    "adj_close": "adjClose",
    "volume": "totalVolume",
    "market_cap": "marketCap",
    "value": "totalValue",
}
STD_COLUMNS = ["date", "symbol", "adjClose", "totalVolume", "marketCap", "totalValue"]
NUMERIC_COLUMNS = ["adjClose", "totalVolume", "marketCap", "totalValue"]
NULL_TOKENS = {"", "-", "null", "none", "nan", "n/a", "na", "#n/a"}


class DataSchemaError(ValueError):
    """Raised when the price file does not have the required columns."""


class DataSourceError(FileNotFoundError):
    """Raised when the price file cannot be found / read."""


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def _read_file(path: Path, sheet: str | None) -> pd.DataFrame:
    if not path.exists():
        hint = ""
        alt = [path.with_suffix(s) for s in (".csv", ".xlsx") if path.with_suffix(s) != path]
        found = [str(a) for a in alt if a.exists()]
        if found:
            hint = f" (พบไฟล์ชื่อใกล้เคียง: {found} — แก้ data.prices_path ใน config.yaml)"
        if str(path).startswith("/content/drive"):
            hint += " (ถ้าใช้ Colab ให้ mount Google Drive ก่อน: from google.colab import drive; drive.mount('/content/drive'))"
        raise DataSourceError(f"ไม่พบไฟล์ราคา: {path}{hint}")
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        xls = pd.ExcelFile(path)
        if sheet not in xls.sheet_names:
            raise DataSourceError(
                f"ไม่พบชีต {sheet!r} ในไฟล์ {path.name}; ชีตที่มี: {xls.sheet_names} "
                "(แก้ data.prices_sheet ใน config.yaml)"
            )
        return pd.read_excel(xls, sheet_name=sheet)
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def validate_columns(df: pd.DataFrame, config: dict) -> dict:
    """Check required columns exist. Returns {internal_key: file_column} for those present.

    Never guesses a column name: missing required columns -> DataSchemaError.
    """
    mapping = config["data"]["columns"]
    required = config["data"]["required_columns"]
    cols = [str(c).strip() for c in df.columns]
    missing = [f"{mapping[k]} (สำหรับ {k})" for k in required if mapping[k] not in cols]
    if missing:
        raise DataSchemaError(
            "ไฟล์ราคาขาดคอลัมน์ที่จำเป็น: " + ", ".join(missing)
            + f" | คอลัมน์ที่พบในไฟล์: {cols} | ถ้าชื่อจริงต่างไป ให้แก้ data.columns ใน config.yaml"
        )
    return {k: v for k, v in mapping.items() if v in cols}


def _to_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(str).str.strip().str.replace(",", "", regex=False)
    t = t.where(~t.str.lower().isin(NULL_TOKENS), None)
    return pd.to_numeric(t, errors="coerce").astype(float)


def standardize(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Rename to standard names, coerce types, apply symbol aliases. Reports in .attrs."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    present = validate_columns(df, config)
    out = pd.DataFrame({STD_NAMES[k]: df[col] for k, col in present.items()})
    for c in STD_COLUMNS:
        if c not in out:
            out[c] = np.nan  # optional column absent -> reported via attrs
    missing_optional = [STD_NAMES[k] for k in STD_NAMES if k not in present]

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    n_bad_dates = int(out["date"].isna().sum())
    out = out[out["date"].notna()]
    out["symbol"] = out["symbol"].astype(str).str.strip().str.upper()
    out = out[out["symbol"].ne("") & out["symbol"].ne("NAN")]
    for c in NUMERIC_COLUMNS:
        out[c] = _to_numeric(out[c])

    out, alias_report = apply_aliases(out, config["data"].get("symbol_aliases") or {})
    out = out[STD_COLUMNS].sort_values(["symbol", "date"]).reset_index(drop=True)
    out.attrs.update(
        n_bad_dates=n_bad_dates, alias_report=alias_report, missing_optional=missing_optional
    )
    return out


def apply_aliases(df: pd.DataFrame, aliases: dict) -> tuple[pd.DataFrame, dict]:
    """Rename old symbols to new (e.g. THCOM -> GST) and report what was found."""
    report = {}
    df = df.copy()
    df["_orig"] = df["symbol"]
    for old, new in aliases.items():
        old, new = str(old).upper(), str(new).upper()
        n_old = int((df["symbol"] == old).sum())
        n_new = int((df["symbol"] == new).sum())
        report[old] = {"new": new, "found_old": n_old > 0, "found_new": n_new > 0,
                       "rows_renamed": n_old, "duplicates_dropped": 0}
        if n_old:
            df.loc[df["symbol"] == old, "symbol"] = new
    if aliases:
        # rows already under the new name win over renamed rows on the same date
        df["_is_renamed"] = df["_orig"] != df["symbol"]
        df = df.sort_values(["symbol", "date", "_is_renamed"])
        dup = df.duplicated(["symbol", "date"], keep="first")
        for old, info in report.items():
            info["duplicates_dropped"] = int((dup & (df["_orig"] == old)).sum())
        df = df[~dup].drop(columns="_is_renamed")
    n_dup = int(df.duplicated(["symbol", "date"]).sum())
    if n_dup:
        report["_other_duplicates_dropped"] = n_dup
        df = df.drop_duplicates(["symbol", "date"], keep="first")
    return df.drop(columns="_orig"), report


def find_sector_map_path(config: dict) -> Path | None:
    for p in config["data"]["sector_map_paths"]:
        rp = resolve_path(p)
        if rp.exists():
            return rp
    return None


def load_prices(symbols=None, start=None, end=None, source=None, config: dict | None = None) -> pd.DataFrame:
    """Return a long DataFrame: date, symbol, adjClose, totalVolume, marketCap, totalValue.

    source comes from config.data.mode: "csv" (real file) | "synthetic" (generated).
    An "api" source can later be added here and only here.
    """
    config = config or load_config()
    source = source or config["data"]["mode"]
    if source == "csv":
        path = resolve_path(config["data"]["prices_path"])
        raw = _read_file(path, config["data"].get("prices_sheet"))
        df = standardize(raw, config)
        df.attrs["source"] = f"csv:{path}"
    elif source == "synthetic":
        from .sector import load_sector_map
        from .synthetic import demo_sector_map, generate_synthetic_prices

        sm_path = find_sector_map_path(config)
        smap = load_sector_map(sm_path, config) if sm_path else demo_sector_map(config)
        syn = config["synthetic"]
        df = generate_synthetic_prices(
            list(smap["symbol"]), syn["start"], syn["n_days"], syn["seed"],
            sector_map=smap, config=config,
        )
        df.attrs.update(source="synthetic", alias_report={}, n_bad_dates=0, missing_optional=[])
    else:
        raise ValueError(f"unknown source {source!r} (csv | synthetic)")

    attrs = dict(df.attrs)
    if symbols is not None:
        df = df[df["symbol"].isin([s.upper() for s in symbols])]
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["date"] <= pd.Timestamp(end)]
    df = df.reset_index(drop=True)
    df.attrs.update(attrs)
    return df


# ---------------------------------------------------------------------------
# cleaning (spec §3.4)
# ---------------------------------------------------------------------------
def is_traded(raw: pd.DataFrame, config: dict) -> pd.Series:
    mv = config["data"]["min_volume"]
    return (raw["totalVolume"] > mv) & (raw["adjClose"] > 0)


def clean_prices(raw: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Keep traded rows only (totalVolume > min_volume and adjClose > 0).

    Adds:
      marketCap   forward-filled per symbol (last available value)
      mcap_prev   marketCap of the previous traded row (t-1 weight, no look-ahead)
      day_idx     position of the date in the market calendar
      gap_days    market days skipped since the previous traded row of that symbol
    """
    config = config or load_config()
    raw = raw.sort_values(["symbol", "date"]).reset_index(drop=True)
    traded = is_traded(raw, config)
    clean = raw[traded].copy()
    market_dates = pd.DatetimeIndex(sorted(clean["date"].unique()))
    pos = pd.Series(np.arange(len(market_dates)), index=market_dates)

    clean["marketCap"] = clean["marketCap"].where(clean["marketCap"] > 0)
    clean["mcap_missing_raw"] = clean["marketCap"].isna()
    clean["marketCap"] = clean.groupby("symbol")["marketCap"].ffill()
    clean["mcap_prev"] = clean.groupby("symbol")["marketCap"].shift(1)
    clean["day_idx"] = clean["date"].map(pos).astype(int)
    clean["gap_days"] = clean["day_idx"] - clean.groupby("symbol")["day_idx"].shift(1) - 1
    clean = clean.reset_index(drop=True)
    clean.attrs.update(raw.attrs)
    clean.attrs["market_dates"] = market_dates
    clean.attrs["n_rows_raw"] = int(len(raw))
    clean.attrs["n_rows_not_traded"] = int((~traded).sum())
    clean.attrs["n_rows_volume_but_no_price"] = int(
        ((raw["totalVolume"] > config["data"]["min_volume"]) & ~(raw["adjClose"] > 0)).sum()
    )
    return clean


def to_wide(clean: pd.DataFrame, field: str = "adjClose") -> pd.DataFrame:
    """index=date, columns=symbol."""
    return clean.pivot(index="date", columns="symbol", values=field).sort_index()


def log_returns_long(clean: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Daily log returns per symbol on traded rows only.

    The first return after a pause longer than data.max_gap_days is removed
    (it accumulates several days of movement).
    """
    config = config or load_config()
    c = clean.sort_values(["symbol", "date"]).copy()
    prev = c.groupby("symbol")["adjClose"].shift(1)
    c["ret"] = np.log(c["adjClose"] / prev)
    c["gap_cut"] = c["gap_days"] > config["data"]["max_gap_days"]
    c.loc[c["gap_cut"], "ret"] = np.nan
    return c[["date", "symbol", "ret", "mcap_prev", "gap_days", "gap_cut"]].reset_index(drop=True)


def log_returns(clean: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Wide log returns: index=date, columns=symbol, NaN where no valid return."""
    lr = log_returns_long(clean, config).dropna(subset=["ret"])
    wide = lr.pivot(index="date", columns="symbol", values="ret").sort_index()
    md = clean.attrs.get("market_dates")
    if md is not None and len(md) > 1:
        wide = wide.reindex(md[1:])
    wide.columns.name = "symbol"
    return wide


def cap_weighted_returns(lr_long: pd.DataFrame, min_stocks: int = 1) -> pd.DataFrame:
    """Σ w_{i,t-1} r_{i,t}, weights = previous-day marketCap of stocks with a return on t.

    Log returns are converted to simple returns for aggregation, and the result is
    returned as a log return. Returns DataFrame [ret, n_stocks] indexed by date.
    """
    d = lr_long.dropna(subset=["ret", "mcap_prev"])
    d = d[d["mcap_prev"] > 0]
    simple = np.expm1(d["ret"])
    g = pd.DataFrame({"date": d["date"], "wr": simple * d["mcap_prev"], "w": d["mcap_prev"]})
    agg = g.groupby("date").agg(wr=("wr", "sum"), w=("w", "sum"), n=("w", "size"))
    out = pd.DataFrame({"ret": np.log1p(agg["wr"] / agg["w"]), "n_stocks": agg["n"]})
    out.loc[out["n_stocks"] < min_stocks, "ret"] = np.nan
    return out.sort_index()


def build_market_index(clean: pd.DataFrame, config: dict | None = None) -> pd.Series:
    """Synthetic cap-weighted SET100 index daily log return (spec §3.5)."""
    config = config or load_config()
    out = cap_weighted_returns(log_returns_long(clean, config))
    s = out["ret"].rename("market")
    s.attrs["n_stocks"] = out["n_stocks"]
    return s


def window_slice(returns: pd.DataFrame, window: int, end=None) -> pd.DataFrame:
    """Last `window` market dates strictly before `end` (or the last `window` rows)."""
    r = returns if end is None else returns[returns.index < pd.Timestamp(end)]
    return r.iloc[-window:]


def history_level(n_days: int, config: dict) -> str:
    """full (>= min_days_full) | limited (>= min_days_any) | insufficient (spec §3.7)."""
    if n_days >= config["risk"]["min_days_full"]:
        return "full"
    if n_days >= config["risk"]["min_days_any"]:
        return "limited"
    return "insufficient"


HISTORY_TH = {
    "full": "ประเมินได้เต็มรูปแบบ",
    "limited": "ประเมินได้ (ความมั่นใจไม่เกินกลาง)",
    "insufficient": "ประเมินไม่ได้",
}


def quality_report(clean: pd.DataFrame, raw: pd.DataFrame | None = None,
                   config: dict | None = None, window: int | None = None) -> pd.DataFrame:
    """Per-symbol real counts: rows, zero rows, traded days, first/last date, returns, status.

    Nothing here is hard-coded: all counts come from the data.
    """
    config = config or load_config()
    window = window or config["risk"]["window_days"]
    lr = log_returns_long(clean, config)
    rets = lr.dropna(subset=["ret"])
    md = clean.attrs.get("market_dates", pd.DatetimeIndex(sorted(clean["date"].unique())))
    win_dates = md[1:][-window:] if len(md) > 1 else md
    win_start = win_dates[0] if len(win_dates) else None

    g = clean.groupby("symbol")
    rep = pd.DataFrame({
        "traded_days": g.size(),
        "first_traded": g["date"].min(),
        "last_traded": g["date"].max(),
        "longest_gap_days": g["gap_days"].max().fillna(0).astype(int),
        "mcap_missing_rows": g["mcap_missing_raw"].sum().astype(int),
    })
    rep["n_returns"] = rets.groupby("symbol").size()
    rep["n_gap_cut"] = lr.groupby("symbol")["gap_cut"].sum().astype(int)
    rep[f"returns_in_window"] = (
        rets[rets["date"] >= win_start].groupby("symbol").size() if win_start is not None else 0
    )
    if raw is not None:
        traded = is_traded(raw, config)
        rg = raw.groupby("symbol")
        rep = rep.reindex(sorted(set(rep.index) | set(raw["symbol"].unique())))
        rep["rows_raw"] = rg.size()
        rep["rows_not_traded"] = (~traded).groupby(raw["symbol"]).sum()
        rep["first_row"] = rg["date"].min()
        nt = raw[~traded]
        rep["not_traded_first"] = nt.groupby("symbol")["date"].min()
        rep["not_traded_last"] = nt.groupby("symbol")["date"].max()
    for c in ["n_returns", "returns_in_window", "traded_days", "n_gap_cut"]:
        rep[c] = rep[c].fillna(0).astype(int)
    rep["status_key"] = [history_level(n, config) for n in rep["returns_in_window"]]
    rep["status"] = rep["status_key"].map(HISTORY_TH)
    rep.index.name = "symbol"
    rep.attrs["window"] = window
    rep.attrs["window_start"] = win_start
    return rep.sort_index()


def dataset_summary(raw: pd.DataFrame, clean: pd.DataFrame, config: dict) -> dict:
    md = clean.attrs["market_dates"]
    return {
        "source": raw.attrs.get("source"),
        "mode": config["data"]["mode"],
        "n_symbols": int(raw["symbol"].nunique()),
        "first_date": str(md[0].date()) if len(md) else None,
        "last_date": str(md[-1].date()) if len(md) else None,
        "n_market_days": int(len(md)),
        "n_rows_raw": int(len(raw)),
        "n_rows_not_traded": clean.attrs.get("n_rows_not_traded"),
        "n_rows_volume_but_no_price": clean.attrs.get("n_rows_volume_but_no_price"),
        "n_bad_dates_dropped": raw.attrs.get("n_bad_dates", 0),
        "missing_optional_columns": raw.attrs.get("missing_optional", []),
        "symbol_aliases": raw.attrs.get("alias_report", {}),
    }
