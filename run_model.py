"""Run the WealthWell model from the command line or Google Colab.

Colab (data in Google Drive at /content/drive/MyDrive/Trinity/):
    from google.colab import drive; drive.mount('/content/drive')
    !python run_model.py --mode csv
    !python run_model.py --mode csv --backtest          # full backtest (slow, results/ folder)

Local / demo:
    python run_model.py                                  # synthetic data
    python run_model.py --mode csv --prices data/raw/SET100.csv --sector-map data/sector_map.csv
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.config import load_config
from src.engine import WealthWellEngine
from src.wording import BACKTEST_NOTE, DISCLAIMER, INDEX_NAME


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", choices=["csv", "synthetic"])
    ap.add_argument("--prices", help="path of SET100 .csv/.xlsx (overrides config)")
    ap.add_argument("--sheet", help="sheet name for .xlsx (default EOD)")
    ap.add_argument("--sector-map", help="path of sector_map.csv (overrides config)")
    ap.add_argument("--window", type=int, choices=[120, 250])
    ap.add_argument("--portfolio", help='JSON, e.g. \'{"PTT": 200000, "KBANK": 100000}\'')
    ap.add_argument("--trade", help='JSON, e.g. \'{"symbol": "DELTA", "amount": 50000}\'')
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--quick", action="store_true", help="small backtest for a pipeline check")
    a = ap.parse_args()

    ov = {"data": {}}
    if a.mode:
        ov["data"]["mode"] = a.mode
    if a.prices:
        ov["data"]["prices_path"] = a.prices
    if a.sheet:
        ov["data"]["prices_sheet"] = a.sheet
    if a.sector_map:
        ov["data"]["sector_map_paths"] = [a.sector_map]
    if a.window:
        ov["risk"] = {"window_days": a.window}
    cfg = load_config(a.config, ov)

    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_columns", 30)
    eng = WealthWellEngine(cfg)
    print("=" * 80)
    print("DATA SUMMARY")
    print(json.dumps(eng.summary, ensure_ascii=False, indent=2, default=str))
    q = eng.quality
    print("\nQUALITY REPORT (window", q.attrs["window"], "days, from", q.attrs["window_start"], ")")
    print(q["status"].value_counts().to_string())
    cols = [c for c in ["rows_raw", "rows_not_traded", "traded_days", "first_traded", "last_traded",
                        "n_returns", "n_gap_cut", "returns_in_window", "status"] if c in q]
    special = q[(q["status_key"] != "full") | (q.get("rows_not_traded", 0) > 0) | (q["n_gap_cut"] > 0)]
    print("\nสัญลักษณ์ที่ต้องดู (ข้อมูลไม่ครบ / มีวันไม่มีการเทรด):")
    print(special[cols].to_string() if len(special) else "ไม่มี")
    cov = eng.coverage
    if not cov["ok"]:
        print("\nsector_map ไม่ครบ:", cov)

    m = eng.market
    print(f"\n{INDEX_NAME}: {m.index[0].date()} - {m.index[-1].date()}, "
          f"ผลตอบแทนสะสม {float(pd.Series(m).sum()):+.2%} (log), ความผันผวนต่อปี {m.std() * 252 ** 0.5:.1%}")
    ci = eng.cluster_info
    print(f"\nClustering window {ci['window']} ({ci['start'].date()} - {ci['end'].date()}): "
          f"{len(ci['clusters'])} หุ้น, ARI เทียบกลุ่มทีม = {ci['ari_vs_sector']:.2f}, "
          f"ไม่เข้า clustering (ข้อมูลไม่พอ): {ci['excluded']}")
    for t in eng.moves_like_other():
        print("  -", t)

    if a.portfolio:
        h = json.loads(a.portfolio)
        res = eng.analyze(h)
        print("\nPORTFOLIO:", res["status"])
        if res["status"] == "ok":
            print(f"  σp = {res['sigma_p']:.2%} ({res['n_aligned_days']} วัน)")
            print(res["risk_contrib"][["weight", "pct_ccr"]].to_string())
            for f in res["concentration"]["flags"]:
                print("  ⚠", f["text"])
            for f in res.get("hidden", []):
                print("  🔎", f["text"])
        else:
            for x in res["insufficient"]:
                print("  ", x["text"])
        if a.trade:
            sim, rule = eng.simulate(h, json.loads(a.trade), a.budget or cfg["app"]["default_budget"])
            print(f"\nSIMULATION → {rule.rule}: {rule.title} — {rule.message}")
            if sim["status"] == "ok":
                c = sim["ci"]["sigma_after"]
                print(f"  σ after {c['est']:.2%} (ช่วง {c['lo']:.2%}-{c['hi']:.2%}), "
                      f"ความมั่นใจ {sim['confidence']}, impact {sim['impact']}")
                for x in sim["explanations"]:
                    print("  •", x)

    if a.backtest or a.quick:
        from src.backtest import run_backtest
        s = run_backtest(cfg, quick=a.quick)
        s.pop("_events", None)
        print("\nBACKTEST warnings:", json.dumps(s["warnings"], ensure_ascii=False, indent=2))
        print("ไฟล์ผลลัพธ์: results/backtest_summary.json, summary_table.csv, coverage.png, calibration.png")
        print(BACKTEST_NOTE)
    print("\n" + DISCLAIMER)


if __name__ == "__main__":
    main()
