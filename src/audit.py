"""Audit record without personal data (spec §5): model version, mode, data range, input hash, result, rule."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from .config import resolve_path


def input_hash(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def audit_record(config: dict, data_range: tuple, inputs: dict, outputs: dict, rule: str) -> dict:
    rec = {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": config.get("model_version"),
        "data_mode": config["data"]["mode"],
        "data_range": [str(d) for d in data_range],
        "input_hash": input_hash(inputs),   # inputs themselves are NOT stored
        "outputs": outputs,
        "rule": rule,
    }
    if config.get("audit", {}).get("write_to_disk"):
        path = resolve_path(config["audit"]["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rec
