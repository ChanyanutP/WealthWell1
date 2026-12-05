import numpy as np
import pandas as pd
import pytest
from conftest import api_like_csv

from src import data as D
from src.config import load_config


def csv_cfg(path, **data):
    return load_config(overrides={"data": {"mode": "csv", "prices_path": str(path), **data}})


def test_missing_columns_stop_with_names(tmp_path):
    p = api_like_csv(tmp_path, cols=["date", "symbol", "adj_close_x", "totalVolume", "marketCap", "totalValue"])
    with pytest.raises(D.DataSchemaError) as e:
        D.load_prices(config=csv_cfg(p))
    assert "adjClose" in str(e.value)


def test_missing_optional_column_is_reported(tmp_path):
    p = api_like_csv(tmp_path)
    df = pd.read_csv(p).drop(columns="totalValue")
    df.to_csv(p, index=False)
    out = D.load_prices(config=csv_cfg(p))
    assert "totalValue" in out.attrs["missing_optional"]
    assert out["totalValue"].isna().all()


def test_csv_parsing_nulls_commas_and_alias(tmp_path):
    p = api_like_csv(tmp_path)
    raw = D.load_prices(config=csv_cfg(p))
    assert list(raw.columns) == D.STD_COLUMNS
    assert raw.loc[(raw.symbol == "AAA") & (raw.date == "2025-01-02"), "totalVolume"].item() == 1000
    assert np.isnan(raw.loc[raw.symbol == "BBB", "marketCap"].item())
    # THCOM renamed to GST and reported
    assert "THCOM" not in set(raw.symbol)
    assert raw.attrs["alias_report"]["THCOM"]["rows_renamed"] == 1
    assert (raw.symbol == "GST").sum() == 4


def test_alias_duplicate_date_prefers_new_symbol(tmp_path):
    p = api_like_csv(tmp_path)
    df = pd.read_csv(p, dtype=str)
    extra = df[df.symbol == "GST"].iloc[[0]].copy()
    extra["symbol"] = "THCOM"
    extra["adjClose"] = "99"
    pd.concat([df, extra]).to_csv(p, index=False)
    raw = D.load_prices(config=csv_cfg(p))
    row = raw[(raw.symbol == "GST") & (raw.date == "2025-01-03")]
    assert len(row) == 1 and row.adjClose.item() == 5.1
    assert raw.attrs["alias_report"]["THCOM"]["duplicates_dropped"] == 1


def test_xlsx_sheet(tmp_path):
    p = api_like_csv(tmp_path)
    x = tmp_path / "SET100.xlsx"
    with pd.ExcelWriter(x) as w:
        pd.DataFrame({"a": [1]}).to_excel(w, sheet_name="README", index=False)
        pd.read_csv(p).to_excel(w, sheet_name="EOD", index=False)
    raw = D.load_prices(config=csv_cfg(x, prices_sheet="EOD"))
    assert raw.symbol.nunique() == 3
    with pytest.raises(D.DataSourceError):
        D.load_prices(config=csv_cfg(x, prices_sheet="NOPE"))


def test_missing_file_message(tmp_path):
    with pytest.raises(D.DataSourceError) as e:
        D.load_prices(config=csv_cfg(tmp_path / "nope.csv"))
    assert "ไม่พบไฟล์ราคา" in str(e.value)


def test_zero_volume_days_not_used_for_returns(tmp_path):
    cfg = csv_cfg(api_like_csv(tmp_path))
    raw = D.load_prices(config=cfg)
    clean = D.clean_prices(raw, cfg)
    assert not ((clean.symbol == "AAA") & (clean.date == "2025-01-06")).any()
    r = D.log_returns(clean, cfg)
    # return on 01-07 is computed vs 01-03 (gap of 1 market day <= max_gap_days), never vs a 0 price
    assert np.isclose(r.loc["2025-01-07", "AAA"], np.log(11.0 / 10.5))
    assert not np.isinf(r.to_numpy()).any()


def test_zero_rows_synthetic_excluded(raw, clean, returns, info):
    halted = info["halted"]
    zero_dates = raw[(raw.symbol == halted) & (raw.totalVolume == 0)].date
    assert len(zero_dates) > 0
    assert not clean[(clean.symbol == halted) & clean.date.isin(zero_dates)].shape[0]
    assert returns[halted].reindex(zero_dates).isna().all()
    assert not np.isinf(returns.to_numpy()).any()


def test_long_gap_return_cut(clean, returns, cfg, info):
    halted = info["halted"]
    c = clean[clean.symbol == halted]
    first_after = c[c.gap_days > cfg["data"]["max_gap_days"]].date
    assert len(first_after) == 1
    assert np.isnan(returns.loc[first_after.iloc[0], halted])


def test_short_gap_return_kept(clean, returns, info):
    s = info["single_zero_day"]
    c = clean[clean.symbol == s]
    d = c[c.gap_days == 1].date.iloc[0]
    assert np.isfinite(returns.loc[d, s])


def test_market_index_uses_previous_day_mcap(cfg):
    dates = pd.bdate_range("2025-01-01", periods=3)
    raw = pd.DataFrame({
        "date": list(dates) * 2, "symbol": ["A"] * 3 + ["B"] * 3,
        "adjClose": [10, 11, 11, 10, 10, 12], "totalVolume": [1] * 6,
        "marketCap": [100, 300, 300, 100, 100, 900], "totalValue": [1] * 6,
    })
    clean = D.clean_prices(raw, cfg)
    m = D.build_market_index(clean, cfg)
    # day 2: weights from day 1 mcap (100/100) -> 0.5*10% + 0.5*0%
    assert np.isclose(np.expm1(m.iloc[0]), 0.05)
    # day 3: weights from day 2 mcap (300/100), not day 3 (300/900)
    assert np.isclose(np.expm1(m.iloc[1]), 0.25 * 0.2)


def test_marketcap_ffill(cfg):
    dates = pd.bdate_range("2025-01-01", periods=3)
    raw = pd.DataFrame({"date": dates, "symbol": "A", "adjClose": [1.0, 1.1, 1.2],
                        "totalVolume": 1.0, "marketCap": [10.0, np.nan, 12.0], "totalValue": 1.0})
    clean = D.clean_prices(raw, cfg)
    assert clean.marketCap.tolist() == [10.0, 10.0, 12.0]
    assert clean.mcap_prev.tolist()[1:] == [10.0, 10.0]


def test_quality_report_counts_from_data(raw, clean, cfg, info):
    q = D.quality_report(clean, raw, cfg)
    s = info["short_history"]
    n_rows = int((raw.symbol == s).sum())
    assert q.loc[s, "traded_days"] == n_rows
    assert q.loc[s, "n_returns"] == n_rows - 1
    assert q.loc[s, "status_key"] == "insufficient"
    h = info["halted"]
    assert q.loc[h, "rows_not_traded"] == cfg["synthetic"]["halted_stock"]["length"]
    assert (q["traded_days"] > 0).all()


def test_history_level(cfg):
    assert D.history_level(250, cfg) == "full"
    assert D.history_level(249, cfg) == "limited"
    assert D.history_level(120, cfg) == "limited"
    assert D.history_level(119, cfg) == "insufficient"


def test_window_slice_excludes_end(returns):
    end = returns.index[300]
    w = D.window_slice(returns, 120, end)
    assert len(w) == 120 and w.index[-1] < end


def test_to_wide(clean):
    w = D.to_wide(clean, "adjClose")
    assert w.index.is_monotonic_increasing and w.shape[1] == clean.symbol.nunique()
