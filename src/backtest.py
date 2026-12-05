"""Walk-forward backtest (spec §7). Run with data.mode = csv on the team machine only.

    python -m src.backtest                # full protocol from config.yaml
    python -m src.backtest --quick        # small run to check the pipeline
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from .clustering import cluster_stability
from .config import load_config, resolve_path
from .risk import ledoit_wolf_batch
from .sector import load_sector_map
from .synthetic import demo_sector_map
from .uncertainty import block_bootstrap_indices, cap_confidence, confidence_label
from .wording import BACKTEST_NOTE

LEVELS = ["high", "medium", "low"]


# ---------------------------------------------------------------------------
# one event: estimate strictly before t, realised on [t, t+H)
# ---------------------------------------------------------------------------
def _port(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.log1p(np.expm1(x) @ w)


def estimate_at(R: pd.DataFrame, t: int, window: int, symbols: list[str], wb: np.ndarray,
                wa: np.ndarray, config: dict, B: int, seed: int) -> dict | None:
    """Estimate using ONLY rows t-window .. t-1 of R (day t excluded)."""
    est = R.iloc[max(0, t - window):t][symbols]
    counts = est.notna().sum()
    aligned = est.dropna()
    if len(aligned) < config["risk"]["min_days_any"]:
        return None
    ppy = config["risk"]["periods_per_year"]
    X = aligned.values
    full = ledoit_wolf_batch(X)
    est_b = float(np.sqrt(wb @ full @ wb * ppy))
    est_a = float(np.sqrt(wa @ full @ wa * ppy))
    u = config["uncertainty"]
    idx = block_bootstrap_indices(len(X), B, u["block_len"], seed)
    sb, sa = np.empty(B), np.empty(B)
    for i in range(0, B, 250):
        covs = ledoit_wolf_batch(X[idx[i:i + 250]])
        sb[i:i + 250] = np.sqrt(np.einsum("i,bij,j->b", wb, covs, wb) * ppy)
        sa[i:i + 250] = np.sqrt(np.einsum("i,bij,j->b", wa, covs, wa) * ppy)
    q = (1 - u["ci"]) / 2
    lo, hi = np.quantile(sa, [q, 1 - q])
    # diagnostic only (not in the spec): add the sampling noise of a realised H-day
    # volatility, sigma * sqrt(chi2(H-1)/(H-1)), to get a predictive interval
    H = config["backtest"]["horizon_days"]
    noise = np.sqrt(np.random.default_rng(seed + 1).chisquare(H - 1, size=B) / (H - 1))
    plo, phi = np.quantile(sa * noise, [q, 1 - q])
    pa = _port(X, wa)
    lam = config["backtest"]["ewma_lambda"]
    var = pa[:20].var() if len(pa) >= 20 else pa.var()
    for r in pa:
        var = lam * var + (1 - lam) * r * r
    min_full = config["risk"]["min_days_full"]
    limited = (counts < min_full).any() or len(aligned) < min_full
    return {
        "est_before": est_b, "est_after": est_a, "lo": float(lo), "hi": float(hi),
        "est_delta": est_a - est_b, "rel_width": float((hi - lo) / est_a),
        "pred_lo": float(plo), "pred_hi": float(phi),
        "hist_level": "limited" if limited else "full", "n_est_days": int(len(aligned)),
        "base_last20": float(pa[-20:].std(ddof=1) * np.sqrt(ppy)),
        "base_ewma": float(np.sqrt(var * ppy)),
        "base_no_corr": float(wa @ (X.std(axis=0, ddof=1) * np.sqrt(ppy))),
        "est_start": aligned.index[0], "est_end": aligned.index[-1],
    }


def realized_at(R: pd.DataFrame, t: int, horizon: int, symbols, wb, wa, config) -> dict | None:
    fut = R.iloc[t:t + horizon][symbols].dropna()
    if len(fut) < config["backtest"]["min_realized_days"]:
        return None
    ppy = config["risk"]["periods_per_year"]
    X = fut.values
    return {"real_before": float(_port(X, wb).std(ddof=1) * np.sqrt(ppy)),
            "real_after": float(_port(X, wa).std(ddof=1) * np.sqrt(ppy)),
            "n_real_days": int(len(fut))}


# ---------------------------------------------------------------------------
# portfolios at date t (eligibility uses data before t only)
# ---------------------------------------------------------------------------
def _representative(elig: list[str], sector_map: pd.DataFrame, mcap_prev: pd.Series, cfg: dict) -> dict:
    bt = cfg["backtest"]["representative"]
    sec = sector_map.set_index("symbol")["sector_group"]
    es = pd.Series({s: sec.get(s, "Unmapped") for s in elig})
    out = {}
    banks = list(es.index[es == bt["banks_group"]])
    energy = list(es.index[es == bt["energy_group"]])
    elec = [s for s in bt["electronics"] if s in elig]
    for name, mem in [("rep_banks", banks), ("rep_energy", energy), ("rep_electronics", elec)]:
        if len(mem) >= 2:
            out[name] = pd.Series(1.0 / len(mem), index=mem)
    groups = es[es != "Unmapped"]
    if groups.nunique() >= 2:
        mc = mcap_prev.reindex(groups.index).fillna(0)
        top = [mc[groups == g].idxmax() for g in sorted(groups.unique())]
        out["rep_diversified"] = pd.Series(1.0 / len(top), index=top)
        n_g = groups.value_counts()
        w = pd.Series({s: 1.0 / (len(n_g) * n_g[groups[s]]) for s in groups.index})
        out["rep_equal_sector"] = w
    return out


def run_window(R, market, mcap, sector_map, config, window, B, progress=True) -> pd.DataFrame:
    bt = config["backtest"]
    H, step = bt["horizon_days"], bt["event_every_days"]
    T = len(R)
    recs, skipped = [], {"no_estimate": 0, "no_realized": 0, "too_few_eligible": 0}
    t_list = list(range(window, T - H + 1, step))
    t0 = time.time()
    for k, t in enumerate(t_list):
        rng = np.random.default_rng([bt["seed"], window, t])
        est_win = R.iloc[t - window:t]
        counts = est_win.notna().sum()
        elig = sorted(counts.index[counts >= config["risk"]["min_days_any"]])
        mcap_prev = mcap.iloc[:t].ffill().iloc[-1] if t > 0 else pd.Series(dtype=float)
        ports = []
        for p in range(bt["n_portfolios"]):
            kk = int(rng.integers(bt["min_stocks"], bt["max_stocks"] + 1))
            if len(elig) < kk + 1:
                skipped["too_few_eligible"] += 1
                continue
            stocks = list(rng.choice(elig, kk, replace=False))
            ports.append((f"random_{p:03d}", pd.Series(rng.dirichlet(np.ones(kk)), index=stocks)))
        ports += list(_representative(elig, sector_map, mcap_prev, config).items())
        mkt_fut = market.iloc[t:t + H].dropna()
        mkt_vol = float(mkt_fut.std(ddof=1) * np.sqrt(config["risk"]["periods_per_year"]))
        for name, w0 in ports:
            cand = [s for s in elig if s not in w0.index]
            if not cand:
                continue
            new = str(rng.choice(cand))
            frac = float(rng.uniform(*bt["trade_frac_range"]))
            budget = float(rng.choice(bt["budget_choices"]))
            syms = list(w0.index) + [new]
            wb = np.append(w0.values / w0.sum(), 0.0)
            wa = np.append(w0.values / w0.sum(), frac) / (1 + frac)
            seed = int(rng.integers(0, 2**31 - 1))
            e = estimate_at(R, t, window, syms, wb, wa, config, B, seed)
            if e is None:
                skipped["no_estimate"] += 1
                continue
            r = realized_at(R, t, H, syms, wb, wa, config)
            if r is None:
                skipped["no_realized"] += 1
                continue
            recs.append({"date": R.index[t], "t": t, "window": window, "portfolio": name,
                         "n_stocks": len(w0), "new_symbol": new, "trade_frac": frac,
                         "budget": budget, "market_vol_future": mkt_vol, **e, **r})
        if progress and (k % 10 == 0 or k == len(t_list) - 1):
            print(f"  window {window}: date {k + 1}/{len(t_list)} ({R.index[t].date()}) "
                  f"events={len(recs)} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(recs)
    df.attrs["skipped"] = skipped
    return df


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def apply_confidence(df: pd.DataFrame, thresholds) -> pd.Series:
    return pd.Series([cap_confidence(confidence_label(w, thresholds), h)
                      for w, h in zip(df["rel_width"], df["hist_level"])], index=df.index)


def _block_ci(df: pd.DataFrame, num: pd.Series, den: pd.Series, B: int, block: int, seed: int,
              ci: float = 0.90):
    """Time block bootstrap over event dates for a ratio metric sum(num)/sum(den)."""
    g = pd.DataFrame({"date": df["date"], "num": num, "den": den}).groupby("date").sum().sort_index()
    n = len(g)
    if n < 2 or g["den"].sum() == 0:
        return None
    idx = block_bootstrap_indices(n, B, min(block, n), seed)
    nums, dens = g["num"].values[idx].sum(axis=1), g["den"].values[idx].sum(axis=1)
    vals = nums[dens > 0] / dens[dens > 0]
    q = (1 - ci) / 2
    return [float(np.quantile(vals, q)), float(np.quantile(vals, 1 - q))]


def _n_info(df: pd.DataFrame) -> dict:
    n = int(len(df))
    return {"n": n, "n_dates": int(df["date"].nunique()) if n else 0, "n_independent_approx": n / 4}


def coverage_table(df: pd.DataFrame, by: pd.Series) -> dict:
    inside = (df["real_after"] >= df["lo"]) & (df["real_after"] <= df["hi"])
    out = {}
    for k, part in inside.groupby(by, observed=True):
        out[str(k)] = {"coverage": float(part.mean()), "n": int(len(part))}
    return out


def evaluate(df: pd.DataFrame, thresholds, config: dict) -> dict:
    bt = config["backtest"]
    Bci, blk, seed = bt["metric_ci_B"], bt["metric_ci_block_events"], bt["seed"]
    min_n = bt["min_n_per_group"]
    if len(df) == 0:
        return {"n": 0, "note": "ไม่มีเหตุการณ์ในช่วงนี้"}
    inside = ((df["real_after"] >= df["lo"]) & (df["real_after"] <= df["hi"])).astype(float)
    one = pd.Series(1.0, index=df.index)
    res = {**_n_info(df)}
    cov = float(inside.mean())
    res["coverage"] = {"value": cov, "ci90": _block_ci(df, inside, one, Bci, blk, seed)}
    pin = ((df["real_after"] >= df["pred_lo"]) & (df["real_after"] <= df["pred_hi"])).astype(float)
    res["coverage_predictive_diagnostic"] = {
        "value": float(pin.mean()), "ci90": _block_ci(df, pin, one, Bci, blk, seed),
        "note": "ไม่ใช่ตัวชี้วัดตามสเปก: ช่วงที่รวมความแกว่งของความผันผวนจริง 20 วันไว้ด้วย ใช้อธิบายว่าทำไม Coverage ตามสเปกต่ำ"}
    lo_ok, hi_ok = bt["coverage_ok_range"]
    res["coverage"]["outside_target"] = not (lo_ok <= cov <= hi_ok)

    # regime: terciles of realised index volatility over the horizon (by event date)
    dv = df.groupby("date")["market_vol_future"].first()
    try:
        terc = pd.qcut(dv, 3, labels=["low_vol", "mid_vol", "high_vol"])
        regime = df["date"].map(terc)
        res["coverage_by_regime"] = coverage_table(df, regime)
        for v in res["coverage_by_regime"].values():
            v["small_n"] = v["n"] < min_n
    except ValueError:
        res["coverage_by_regime"] = {}

    # sigma error vs baselines
    err = {}
    for name, col in [("model", "est_after"), ("last20", "base_last20"), ("ewma", "base_ewma"),
                      ("no_corr", "base_no_corr")]:
        ae = (df[col] - df["real_after"]).abs()
        ape = ae / df["real_after"]
        err[name] = {"MAE": float(ae.mean()), "MAPE": float(ape.mean()),
                     "MAE_ci90": _block_ci(df, ae, one, Bci, blk, seed)}
    err["model_better_than"] = {b: err["model"]["MAE"] < err[b]["MAE"] for b in ("last20", "ewma", "no_corr")}
    res["sigma_error"] = err

    nz = (np.sign(df["est_delta"]) != 0) & (np.sign(df["real_after"] - df["real_before"]) != 0)
    hit = (np.sign(df["est_delta"]) == np.sign(df["real_after"] - df["real_before"])) & nz
    res["delta_direction"] = {"accuracy": float(hit[nz].mean()) if nz.any() else None, "n": int(nz.sum()),
                              "ci90": _block_ci(df[nz], hit[nz].astype(float), one[nz], Bci, blk, seed)
                              if nz.sum() > 1 else None}

    in_budget = df["est_after"] <= df["budget"]
    r3 = in_budget & (df["hi"] > df["budget"])
    exceed = df["real_after"] > df["budget"]
    res["r3"] = {
        "n_r3": int(r3.sum()),
        "precision": float(exceed[r3].mean()) if r3.any() else None,
        "recall_within_estimate": float(r3[exceed & in_budget].mean()) if (exceed & in_budget).any() else None,
        "n_exceed_with_estimate_in_budget": int((exceed & in_budget).sum()),
        "alert_recall_all": float((df["hi"] > df["budget"])[exceed].mean()) if exceed.any() else None,
        "n_exceed": int(exceed.sum()),
    }

    conf = apply_confidence(df, thresholds)
    cal = coverage_table(df, conf)
    for v in cal.values():
        v["small_n"] = v["n"] < min_n
    res["calibration"] = {lvl: cal.get(lvl, {"coverage": None, "n": 0}) for lvl in LEVELS}
    res["calibration_ordered"] = _ordered(res["calibration"], min_n)
    return res


def _ordered(cal: dict, min_n: int) -> bool:
    vals = [cal[l]["coverage"] for l in LEVELS if cal[l]["n"] >= min_n and cal[l]["coverage"] is not None]
    return all(a >= b for a, b in zip(vals, vals[1:]))


def tune_confidence(df_tune: pd.DataFrame, config: dict) -> dict:
    default = tuple(config["labels"]["confidence_rel_width"])
    min_n = config["backtest"]["min_n_per_group"]

    def cal_for(th):
        conf = apply_confidence(df_tune, th)
        c = coverage_table(df_tune, conf)
        return {l: c.get(l, {"coverage": None, "n": 0}) for l in LEVELS}

    base = cal_for(default)
    if _ordered(base, min_n):
        return {"thresholds": list(default), "changed": False, "tuning_calibration": base,
                "note": "เกณฑ์เริ่มต้นเรียงลำดับได้ในช่วง tuning จึงคงค่าเดิม"}
    g = config["backtest"]["confidence_grid"]
    cands = []
    for lo in g["low_cut"]:
        for hi in g["high_cut"]:
            if lo < hi:
                cal = cal_for((lo, hi))
                if _ordered(cal, min_n) and sum(cal[l]["n"] >= min_n for l in LEVELS) >= 2:
                    cands.append((abs(lo - default[0]) + abs(hi - default[1]), (lo, hi), cal))
    if not cands:
        return {"thresholds": list(default), "changed": False, "tuning_calibration": base,
                "note": "ไม่พบเกณฑ์ในกริดที่ทำให้ Coverage เรียงตามระดับ จึงคงค่าเดิม (รายงานตามจริง)"}
    _, th, cal = sorted(cands, key=lambda x: x[0])[0]
    return {"thresholds": list(th), "changed": True, "tuning_calibration": cal,
            "note": "ปรับเกณฑ์จากช่วง tuning เท่านั้น"}


def split_by_time(df: pd.DataFrame, frac: float):
    dates = np.sort(df["date"].unique())
    cut = int(np.floor(len(dates) * frac))
    tune_dates, test_dates = dates[:cut], dates[cut:]
    return df[df["date"].isin(tune_dates)], df[df["date"].isin(test_dates)]


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------
def _plots(summary: dict, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wins = [w for w in summary["windows"] if summary["results"][str(w)]["test"].get("n", 0)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels, vals, errs, ns = [], [], [], []
    for w in wins:
        t = summary["results"][str(w)]["test"]
        labels.append(f"window {w}\nall")
        vals.append(t["coverage"]["value"]); ns.append(t["n"])
        errs.append(t["coverage"]["ci90"])
        for k, v in t["coverage_by_regime"].items():
            labels.append(f"window {w}\n{k}"); vals.append(v["coverage"]); ns.append(v["n"]); errs.append(None)
    x = np.arange(len(vals))
    ax.bar(x, vals, color="#4C78A8")
    for i, (v, e, n) in enumerate(zip(vals, errs, ns)):
        if e:
            ax.errorbar(i, v, yerr=[[v - e[0]], [e[1] - v]], color="black", capsize=4)
        ax.text(i, 0.02, f"n={n}", ha="center", color="white", fontsize=8)
    ax.axhline(0.90, ls="--", color="#333333", lw=1)
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Coverage of 90% interval")
    ax.set_title("Coverage (test split)")
    fig.text(0.01, 0.01, "Note: ~2 years of data, current SET100 list (survivorship bias) - results may look better than reality",
             fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / "coverage.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.8 / max(len(wins), 1)
    for j, w in enumerate(wins):
        cal = summary["results"][str(w)]["test"]["calibration"]
        v = [cal[l]["coverage"] or 0 for l in LEVELS]
        n = [cal[l]["n"] for l in LEVELS]
        xs = np.arange(3) + j * width
        ax.bar(xs, v, width, label=f"window {w}")
        for xx, vv, nn in zip(xs, v, n):
            ax.text(xx, vv + 0.01, f"n={nn}", ha="center", fontsize=7)
    ax.axhline(0.90, ls="--", color="#333333", lw=1)
    ax.set_xticks(np.arange(3) + width * (len(wins) - 1) / 2, ["high", "medium", "low"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Coverage")
    ax.set_title("Calibration of confidence label (test split)")
    ax.legend()
    fig.text(0.01, 0.01, "Note: ~2 years of data, current SET100 list (survivorship bias) - results may look better than reality",
             fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / "calibration.png", dpi=150)
    plt.close(fig)


def _table(summary: dict) -> pd.DataFrame:
    rows = []
    for w in summary["windows"]:
        for split in ("tuning", "test"):
            r = summary["results"][str(w)][split]
            if not r.get("n"):
                continue
            rows.append({
                "window": w, "split": split, "n": r["n"], "n_dates": r["n_dates"],
                "n_independent_approx": round(r["n_independent_approx"], 1),
                "coverage": round(r["coverage"]["value"], 3),
                "coverage_predictive_diag": round(r["coverage_predictive_diagnostic"]["value"], 3),
                "MAE_model": round(r["sigma_error"]["model"]["MAE"], 4),
                "MAE_last20": round(r["sigma_error"]["last20"]["MAE"], 4),
                "MAE_ewma": round(r["sigma_error"]["ewma"]["MAE"], 4),
                "MAE_no_corr": round(r["sigma_error"]["no_corr"]["MAE"], 4),
                "delta_direction_acc": r["delta_direction"]["accuracy"],
                "r3_n": r["r3"]["n_r3"], "r3_precision": r["r3"]["precision"],
                "r3_recall": r["r3"]["recall_within_estimate"],
                **{f"cov_{l}": r["calibration"][l]["coverage"] for l in LEVELS},
                **{f"n_{l}": r["calibration"][l]["n"] for l in LEVELS},
            })
    return pd.DataFrame(rows)


def run_backtest(config: dict | None = None, quick: bool = False, out_dir=None,
                 progress: bool = True) -> dict:
    config = config or load_config()
    if quick:
        config = {**config, "backtest": {**config["backtest"], "n_portfolios": 10, "bootstrap_B": 200,
                                         "metric_ci_B": 200}}
    bt = config["backtest"]
    B = bt.get("bootstrap_B") or config["uncertainty"]["B"]
    raw = D.load_prices(config=config)
    clean = D.clean_prices(raw, config)
    R = D.log_returns(clean, config)
    market = D.build_market_index(clean, config).reindex(R.index)
    mcap = D.to_wide(clean, "marketCap").reindex(R.index)
    sm_path = D.find_sector_map_path(config)
    smap = load_sector_map(sm_path, config) if sm_path else demo_sector_map(config)

    summary = {
        "note": BACKTEST_NOTE,
        "model_version": config.get("model_version"),
        "data_mode": config["data"]["mode"],
        "data_range": [str(R.index[0].date()), str(R.index[-1].date())],
        "n_return_days": int(len(R)),
        "windows": bt["windows"],
        "protocol": {k: bt[k] for k in ("n_portfolios", "event_every_days", "horizon_days",
                                          "tuning_frac", "seed", "trade_frac_range", "budget_choices")}
                    | {"bootstrap_B": B, "block_len": config["uncertainty"]["block_len"],
                       "n_independent_rule": "n / 4 (horizon 20 / spacing 5)",
                       "quick_mode": quick},
        "results": {},
    }
    out_dir = Path(out_dir) if out_dir else resolve_path(bt["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    events = {}
    for w in bt["windows"]:
        if progress:
            print(f"[backtest] window {w}")
        df = run_window(R, market, mcap, smap, config, w, B, progress)
        events[w] = df
        if len(df) == 0:
            summary["results"][str(w)] = {"tuning": {"n": 0}, "test": {"n": 0}, "skipped": df.attrs["skipped"],
                                          "note": "ข้อมูลไม่พอสำหรับ window นี้"}
            continue
        tune, test = split_by_time(df, bt["tuning_frac"])
        tuned = tune_confidence(tune, config)
        th = tuned["thresholds"]
        summary["results"][str(w)] = {
            "tuning_dates": [str(tune["date"].min().date()), str(tune["date"].max().date())] if len(tune) else None,
            "test_dates": [str(test["date"].min().date()), str(test["date"].max().date())] if len(test) else None,
            "confidence_tuning": tuned,
            "tuning": evaluate(tune, th, config),
            "test": evaluate(test, th, config),
            "skipped": df.attrs["skipped"],
        }
        df.to_csv(out_dir / f"backtest_events_w{w}.csv", index=False)

    # window choice on tuning split only
    choice = {}
    for w in bt["windows"]:
        t = summary["results"][str(w)]["tuning"]
        if t.get("n"):
            choice[w] = (abs(t["coverage"]["value"] - 0.90), t["sigma_error"]["model"]["MAE"])
    if choice:
        best = sorted(choice, key=lambda k: choice[k])[0]
        summary["window_selected_on_tuning"] = {
            "window": best, "criterion": "|coverage-0.90| on tuning split, then MAE",
            "caveat": "ช่วง tuning ของแต่ละ window ต่างกัน (window 250 เริ่มช้ากว่า)"}

    # report misses honestly
    warn = []
    for w in bt["windows"]:
        t = summary["results"][str(w)]["test"]
        if not t.get("n"):
            continue
        if t["coverage"]["outside_target"]:
            warn.append(f"window {w}: Coverage {t['coverage']['value']:.1%} อยู่นอกช่วง 85-95% (n={t['n']})")
        for b, better in t["sigma_error"]["model_better_than"].items():
            if not better:
                warn.append(f"window {w}: โมเดลไม่ได้ดีกว่า baseline {b} ในด้าน MAE")
        if not t["calibration_ordered"]:
            warn.append(f"window {w}: Coverage ตามระดับความมั่นใจไม่เรียงจากมากไปน้อยในช่วงทดสอบ")
    summary["warnings"] = warn
    try:
        summary["cluster_stability"] = cluster_stability(R, smap, config)
    except Exception as e:  # report instead of failing the whole run
        summary["cluster_stability"] = {"error": str(e)}

    with open(out_dir / "backtest_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    table = _table(summary)
    with open(out_dir / "summary_table.csv", "w", encoding="utf-8") as f:
        f.write(f"# {BACKTEST_NOTE}\n")
        table.to_csv(f, index=False)
    _plots(summary, out_dir)
    summary["_events"] = events
    return summary


def main():
    ap = argparse.ArgumentParser(description="WealthWell walk-forward backtest")
    ap.add_argument("--config", default=None)
    ap.add_argument("--quick", action="store_true", help="small run (10 portfolios, B=200)")
    ap.add_argument("--mode", choices=["csv", "synthetic"], default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, {"data": {"mode": a.mode}} if a.mode else None)
    s = run_backtest(cfg, quick=a.quick)
    s.pop("_events", None)
    print(json.dumps({k: s[k] for k in ("data_mode", "data_range", "windows", "warnings")},
                     ensure_ascii=False, indent=2))
    print("ผลลัพธ์อยู่ที่โฟลเดอร์ results/  —", BACKTEST_NOTE)


if __name__ == "__main__":
    main()
