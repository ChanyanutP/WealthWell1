import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import data as D  # noqa: E402
from src.config import load_config  # noqa: E402
from src.synthetic import demo_sector_map, generate_synthetic_prices  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    # never touches real files: synthetic mode, demo sector map
    return load_config(overrides={
        "data": {"mode": "synthetic", "sector_map_paths": ["__no_such_file__.csv"]},
        "synthetic": {"demo_map_stocks_per_sector": 4},
        "uncertainty": {"B": 200},
    })


@pytest.fixture(scope="session")
def smap(cfg):
    return demo_sector_map(cfg)


@pytest.fixture(scope="session")
def raw(cfg, smap):
    s = cfg["synthetic"]
    return generate_synthetic_prices(list(smap["symbol"]), s["start"], s["n_days"], s["seed"], smap, cfg)


@pytest.fixture(scope="session")
def clean(raw, cfg):
    return D.clean_prices(raw, cfg)


@pytest.fixture(scope="session")
def returns(clean, cfg):
    return D.log_returns(clean, cfg)


@pytest.fixture(scope="session")
def market(clean, cfg):
    return D.build_market_index(clean, cfg)


@pytest.fixture(scope="session")
def info(raw):
    return raw.attrs["synthetic_info"]


def api_like_csv(tmp_path, cols=None):
    """Small file shaped like the real export: zero rows, empty strings, commas in numbers."""
    rows = [
        # date, symbol, adjClose, totalVolume, marketCap, totalValue
        ("2025-01-02", "AAA", "10.0", "1,000", "1,000,000", "10,000"),
        ("2025-01-03", "AAA", "10.5", "1,200", "1,050,000", "12,600"),
        ("2025-01-06", "AAA", "0", "0", "", "0"),          # no trading (API row of zeros)
        ("2025-01-07", "AAA", "11.0", "900", "1,100,000", "9,900"),
        ("2025-01-02", "THCOM", "5.0", "500", "500,000", "2,500"),
        ("2025-01-03", "GST", "5.1", "600", "510,000", "3,060"),
        ("2025-01-06", "GST", "5.2", "700", "520,000", "3,640"),
        ("2025-01-07", "GST", "5.0", "650", "500,000", "3,250"),
        ("2025-01-07", "BBB", "20", "100", "-", "2,000"),
    ]
    header = cols or ["date", "symbol", "adjClose", "totalVolume", "marketCap", "totalValue"]
    df = pd.DataFrame(rows, columns=["date", "symbol", "adjClose", "totalVolume", "marketCap", "totalValue"])
    df.columns = header
    df.insert(2, "close", df.iloc[:, 2])  # extra unused column like the real file
    p = tmp_path / "SET100.csv"
    df.to_csv(p, index=False)
    return p
