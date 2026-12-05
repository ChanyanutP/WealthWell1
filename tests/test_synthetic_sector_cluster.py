import numpy as np
import pandas as pd
import pytest

from src import data as D
from src.clustering import (cluster_from_returns, cluster_stability, cluster_stocks,
                            compare_with_sector, hidden_concentration, name_clusters)
from src.sector import (UNMAPPED, check_coverage, load_sector_map, sector_corr_matrix, sector_of,
                        sector_returns, within_vs_cross_corr)
from src.synthetic import demo_sector_map, generate_synthetic_prices


def test_synthetic_columns_match_load_prices(raw, cfg):
    assert list(raw.columns) == D.STD_COLUMNS
    lp = D.load_prices(config=cfg)
    assert list(lp.columns) == list(raw.columns)


def test_synthetic_seed_reproducible(cfg, smap):
    s = cfg["synthetic"]
    a = generate_synthetic_prices(list(smap.symbol), s["start"], 300, 5, smap, cfg)
    b = generate_synthetic_prices(list(smap.symbol), s["start"], 300, 5, smap, cfg)
    c = generate_synthetic_prices(list(smap.symbol), s["start"], 300, 6, smap, cfg)
    pd.testing.assert_frame_equal(a, b)
    assert not a["adjClose"].equals(c["adjClose"])


def test_synthetic_has_special_cases(raw, info, cfg):
    assert (raw[raw.symbol == info["halted"]].totalVolume == 0).sum() > 0
    assert raw[raw.symbol == info["short_history"]].shape[0] == cfg["synthetic"]["short_history_stock"]["listing_day_from_end"]
    assert raw.loc[raw.totalVolume == 0, "marketCap"].isna().all()


def test_synthetic_has_crash(market, info):
    a, b = info["crash_days"]
    crash = market.loc[a:b].sum()
    assert crash < -0.05


def test_sector_map_load_and_coverage(tmp_path, cfg):
    p = tmp_path / "sm.csv"
    pd.DataFrame({"symbol": ["aaa", "BBB"], "sector_group": ["Banks", "Odd"], "sector_th": ["ธนาคาร", "x"]}).to_csv(p, index=False)
    sm = load_sector_map(p, cfg)
    assert sm.symbol.tolist() == ["AAA", "BBB"]
    assert sm.attrs["missing_optional"] == ["confidence", "note"]
    assert sm.attrs["unknown_groups"] == ["Odd"]
    cov = check_coverage(["AAA", "CCC"], sm)
    assert cov["missing_in_sector_map"] == ["CCC"] and cov["missing_in_prices"] == ["BBB"]
    assert sector_of(["CCC"], sm)["CCC"] == UNMAPPED


def test_sector_map_missing_required(tmp_path):
    p = tmp_path / "sm.csv"
    pd.DataFrame({"symbol": ["A"], "sector": ["Banks"]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="sector_group"):
        load_sector_map(p)


def test_sector_map_covers_all_synthetic_symbols(raw, smap):
    assert check_coverage(raw.symbol.unique(), smap)["ok"]


def test_sector_returns_leave_one_out(clean, smap, cfg, returns):
    g = "Banks"
    members = smap[smap.sector_group == g].symbol.tolist()
    full = sector_returns(clean, smap, config=cfg)[g]
    loo = sector_returns(clean, smap, exclude=members[0], config=cfg)[g]
    assert not np.allclose(full.dropna(), loo.reindex(full.dropna().index), equal_nan=True)
    # manual leave-one-out on one day equals cap-weighted average of the others
    lr = D.log_returns_long(clean, cfg)
    d = lr.date.unique()[50]
    day = lr[(lr.date == d) & lr.symbol.isin(members[1:])].dropna(subset=["ret", "mcap_prev"])
    exp = np.log1p((np.expm1(day.ret) * day.mcap_prev).sum() / day.mcap_prev.sum())
    assert np.isclose(loo.loc[d], exp)


def test_sector_returns_min_stocks(clean, smap, cfg):
    g = "Banks"
    two = smap[smap.sector_group == g].symbol.tolist()[:1]
    sr = sector_returns(clean, smap[smap.symbol.isin(two)], config=cfg)
    assert sr[g].isna().all()  # fewer than 2 stocks -> empty


def test_sector_corr_matrix_shape(clean, smap, cfg):
    sc = sector_corr_matrix(sector_returns(clean, smap, config=cfg))
    assert sc.shape == (15, 15)


def test_within_vs_cross_pair_counts():
    syms = ["A1", "A2", "A3", "B1", "C1"]
    sm = pd.DataFrame({"symbol": syms, "sector_group": ["A", "A", "A", "B", "C"], "sector_th": ""})
    corr = pd.DataFrame(0.1, index=syms, columns=syms)
    for a in ["A1", "A2", "A3"]:
        for b in ["A1", "A2", "A3"]:
            corr.loc[a, b] = 0.7
    r = within_vs_cross_corr(corr, syms, sm, min_pairs=3)
    assert r["within_n_pairs"] == 3 and np.isclose(r["within_mean"], 0.7)
    assert r["cross_n_pairs"] == 7 and np.isclose(r["cross_mean"], 0.1)
    assert r["within_few_pairs"] is False
    r2 = within_vs_cross_corr(corr, ["A1", "A2", "B1"], sm, min_pairs=3)
    assert r2["within_n_pairs"] == 1 and r2["within_few_pairs"] is True


def test_clustering_recovers_synthetic_sectors(returns, smap, cfg):
    ci = cluster_from_returns(returns, smap, cfg)
    assert ci["ari_vs_sector"] > 0.8


def test_clustering_flags_planted_cross_sector_stocks(returns, smap, cfg, info):
    ci = cluster_from_returns(returns, smap, cfg)
    t = ci["table"]
    for s, g in info["moves_like"].items():
        if s in t.index:
            assert t.loc[s, "moves_like_other"] and t.loc[s, "cluster_sector"] == g


def test_short_history_not_clustered(returns, smap, cfg, info):
    ci = cluster_from_returns(returns, smap, cfg)
    assert info["short_history"] not in ci["clusters"].index
    assert info["short_history"] in ci["excluded"]
    assert info["short_history"] in ci["fallback"].index


def test_cluster_names_not_numbers():
    corr = pd.DataFrame(np.eye(4) * 0.8 + 0.2, index=list("abcd"), columns=list("abcd"))
    cl = cluster_stocks(corr, 2)
    sm = pd.DataFrame({"symbol": list("abcd"), "sector_group": ["Banks"] * 4, "sector_th": ""})
    names = name_clusters(cl, sm)
    assert all(v["name"].startswith("กลุ่มที่ขยับคล้าย Banks") for v in names.values())


def test_hidden_concentration():
    cl = pd.Series({"A": 1, "B": 1, "C": 2})
    sm = pd.DataFrame({"symbol": ["A", "B", "C"], "sector_group": ["Banks", "Energy_Petrochem", "Banks"],
                       "sector_th": ""})
    out = hidden_concentration(pd.Series({"A": 0.3, "B": 0.3, "C": 0.4}), cl, sm, 0.40)
    assert len(out) == 1 and np.isclose(out[0]["weight"], 0.6)
    assert hidden_concentration(pd.Series({"A": 0.2, "B": 0.1, "C": 0.7}), cl, sm, 0.40) == []


def test_cluster_stability_runs(returns, smap, cfg):
    s = cluster_stability(returns, smap, cfg)
    assert set(s["ari_vs_sector"]) == {120, 250} and s["ari_between_windows"] is not None
