"""One object that loads data once and exposes the model to a UI / web API.

    from src.engine import WealthWellEngine
    eng = WealthWellEngine()                      # uses config.yaml
    snap = eng.analyze({"AAA": 100000, "BBB": 50000})
    sim, rule = eng.simulate({"AAA": 100000}, {"symbol": "CCC", "amount": 30000}, budget=0.15)
    eng.to_json(sim)                              # JSON-safe dict for a web frontend
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import data as D
from .audit import audit_record
from .clustering import cluster_from_returns, moves_like_other_texts
from .config import load_config
from .rules import evaluate_rules
from .sector import (check_coverage, load_sector_map, sector_corr_matrix, sector_returns,
                     sector_th_of)
from .simulate import analyze_portfolio, simulate_trade
from .synthetic import demo_sector_map


class WealthWellEngine:
    def __init__(self, config: dict | None = None):
        self.config = config or load_config()
        cfg = self.config
        self.raw = D.load_prices(config=cfg)
        self.clean = D.clean_prices(self.raw, cfg)
        self.returns = D.log_returns(self.clean, cfg)
        self.market = D.build_market_index(self.clean, cfg)
        sm_path = D.find_sector_map_path(cfg)
        if sm_path is not None:
            self.sector_map = load_sector_map(sm_path, cfg)
            self.sector_map_source = str(sm_path)
        elif cfg["data"]["mode"] == "synthetic":
            self.sector_map = demo_sector_map(cfg)
            self.sector_map_source = "demo (สัญลักษณ์สมมติ)"
        else:
            raise FileNotFoundError(
                f"ไม่พบ sector_map ที่ {cfg['data']['sector_map_paths']} (โหมด csv ต้องมีไฟล์นี้)")
        self.coverage = check_coverage(self.raw["symbol"].unique(), self.sector_map)
        self.quality = D.quality_report(self.clean, self.raw, cfg)
        self.summary = D.dataset_summary(self.raw, self.clean, cfg)
        self.summary["sector_map"] = self.sector_map_source
        self.summary["sector_map_missing_optional"] = self.sector_map.attrs.get("missing_optional", [])
        self.summary["sector_unknown_groups"] = self.sector_map.attrs.get("unknown_groups", [])
        self.summary["sector_coverage"] = self.coverage
        self.sector_th = sector_th_of(self.sector_map)
        self._cluster = None
        self._sector_ret = None

    # -- cached heavier pieces ------------------------------------------------
    @property
    def symbols(self) -> list[str]:
        return sorted(self.raw["symbol"].unique())

    @property
    def cluster_info(self) -> dict:
        if self._cluster is None:
            self._cluster = cluster_from_returns(self.returns, self.sector_map, self.config)
        return self._cluster

    @property
    def sector_ret(self) -> pd.DataFrame:
        if self._sector_ret is None:
            self._sector_ret = sector_returns(self.clean, self.sector_map, config=self.config)
        return self._sector_ret

    def sector_corr(self) -> pd.DataFrame:
        sr = D.window_slice(self.sector_ret, self.config["risk"]["window_days"])
        return sector_corr_matrix(sr, self.config["sector"]["min_periods_corr"])

    def moves_like_other(self) -> list[str]:
        ci = self.cluster_info
        return moves_like_other_texts(ci["table"], self.sector_map, ci["start"], ci["end"])

    def data_range(self) -> tuple:
        md = self.clean.attrs["market_dates"]
        return (md[0].date(), md[-1].date())

    # -- main calls -----------------------------------------------------------
    def analyze(self, holdings: dict, exclude=None) -> dict:
        return analyze_portfolio(holdings, self.returns, self.config, self.sector_map,
                                 market=self.market, cluster_info=self.cluster_info,
                                 exclude=exclude, clean=self.clean)

    def simulate(self, holdings: dict, trade: dict, budget: float, exclude=None):
        sim = simulate_trade(holdings, trade, self.returns, self.config, self.sector_map,
                             self.cluster_info, exclude=exclude)
        sim["budget"] = budget
        rule = evaluate_rules(sim, budget, self.config)
        outputs = {k: sim.get(k) for k in ("sigma_before", "sigma_after", "delta", "confidence", "impact")}
        sim["audit"] = audit_record(self.config, self.data_range(),
                                    {"holdings": holdings, "trade": trade, "budget": budget,
                                     "exclude": exclude}, outputs, rule.rule)
        return sim, rule

    # -- serialisation for a web frontend -------------------------------------
    @staticmethod
    def to_json(obj):
        if isinstance(obj, dict):
            return {str(k): WealthWellEngine.to_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [WealthWellEngine.to_json(v) for v in obj]
        if isinstance(obj, pd.DataFrame):
            return WealthWellEngine.to_json(obj.reset_index().to_dict(orient="records"))
        if isinstance(obj, pd.Series):
            return WealthWellEngine.to_json(obj.to_dict())
        if isinstance(obj, (pd.Timestamp,)):
            return str(obj.date())
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating, float)):
            return None if (math.isnan(obj) or math.isinf(obj)) else float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if hasattr(obj, "to_dict"):
            return WealthWellEngine.to_json(obj.to_dict())
        return obj
