import json
import re
from pathlib import Path

import numpy as np

from src import backtest as BT
from src.audit import audit_record
from src.config import load_config
from src.wording import find_forbidden

ROOT = Path(__file__).resolve().parent.parent


def test_backtest_estimate_uses_no_data_from_t_onward(returns, cfg):
    syms = [s for s in returns.columns if returns[s].notna().sum() > 400][:5]
    t = 300
    wb = np.array([0.25, 0.25, 0.25, 0.25, 0.0])
    wa = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    a = BT.estimate_at(returns, t, 120, syms, wb, wa, cfg, B=50, seed=3)
    poisoned = returns.copy()
    poisoned.iloc[t:] = poisoned.iloc[t:] * 50 + 1.0
    b = BT.estimate_at(poisoned, t, 120, syms, wb, wa, cfg, B=50, seed=3)
    for k in ("est_after", "lo", "hi", "base_last20", "base_ewma", "base_no_corr"):
        assert a[k] == b[k]
    assert a["est_end"] < returns.index[t]
    r1 = BT.realized_at(returns, t, 20, syms, wb, wa, cfg)
    r2 = BT.realized_at(poisoned, t, 20, syms, wb, wa, cfg)
    assert r1["real_after"] != r2["real_after"]


def test_split_by_time_is_chronological():
    import pandas as pd
    df = pd.DataFrame({"date": pd.bdate_range("2025-01-01", periods=10).repeat(2), "x": range(20)})
    tune, test = BT.split_by_time(df, 0.4)
    assert tune.date.max() < test.date.min() and tune.date.nunique() == 4


def test_quick_backtest_end_to_end(tmp_path, cfg):
    c = load_config(overrides={**{k: cfg[k] for k in ("data",)},
                               "synthetic": {"demo_map_stocks_per_sector": 3},
                               "backtest": {"n_portfolios": 3, "bootstrap_B": 50, "metric_ci_B": 50,
                                            "event_every_days": 20}})
    s = BT.run_backtest(c, out_dir=tmp_path, progress=False)
    for f in ("backtest_summary.json", "summary_table.csv", "coverage.png", "calibration.png"):
        assert (tmp_path / f).exists()
    j = json.loads((tmp_path / "backtest_summary.json").read_text(encoding="utf-8"))
    assert "survivorship" in j["note"]
    assert (tmp_path / "summary_table.csv").read_text(encoding="utf-8").startswith("# ")
    for w in ("120", "250"):
        t = j["results"][w]["test"]
        assert t["n"] > 0 and "n_independent_approx" in t and "coverage" in t
        assert set(t["calibration"]) == {"high", "medium", "low"}
        assert j["results"][w]["tuning_dates"][1] < j["results"][w]["test_dates"][0]


def _code_files():
    return [ROOT / "app.py", *sorted((ROOT / "src").glob("*.py"))]


def test_no_yfinance_anywhere():
    for f in _code_files() + [ROOT / "requirements.txt"]:
        txt = f.read_text(encoding="utf-8").lower()
        assert not re.search(r"\byfinance\b|yahoo", txt), f


def test_no_forbidden_words_in_user_facing_code():
    for f in _code_files():
        if f.name == "wording.py":
            continue
        assert find_forbidden(f.read_text(encoding="utf-8")) == [], f


def test_gitignore_excludes_raw_data_and_results():
    gi = (ROOT / ".gitignore").read_text().split()
    assert "data/raw/" in gi and "results/" in gi


def test_app_shows_banner_and_disclaimer_on_every_page():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "banner(eng)" in src and src.rstrip().endswith("footer()")
    assert "SYNTHETIC_BANNER" in src and "DISCLAIMER" in src


def test_audit_record_hashes_inputs_only(cfg):
    rec = audit_record(cfg, ("2025-01-01", "2025-12-31"), {"holdings": {"SECRET": 123456}}, {"sigma": 0.1}, "R5")
    assert "SECRET" not in json.dumps(rec) and len(rec["input_hash"]) == 64
    assert rec["data_mode"] == "synthetic" and rec["rule"] == "R5"


def test_engine_json_roundtrip(cfg):
    from src.engine import WealthWellEngine
    eng = WealthWellEngine(cfg)
    syms = [s for s in eng.symbols if eng.quality.loc[s, "status_key"] == "full"][:5]
    sim, rule = eng.simulate({s: 1e5 for s in syms[:4]}, {"symbol": syms[4], "amount": 5e4}, 0.15)
    json.dumps(eng.to_json(sim), ensure_ascii=False)
    json.dumps(eng.to_json(eng.analyze({s: 1e5 for s in syms})), ensure_ascii=False, default=str)
