"""Hidden concentration: correlation clustering vs team sectors (spec §4.3).

Used to explain and warn only; never replaces the covariance in σp.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from .data import window_slice
from .sector import UNMAPPED, sector_of
from .wording import CLUSTER_FALLBACK_TAG, SECTOR_TAG


def eligible_for_clustering(returns_window: pd.DataFrame, min_days: int) -> list[str]:
    counts = returns_window.notna().sum()
    return sorted(counts.index[counts >= min_days])


def cluster_stocks(corr: pd.DataFrame, n_clusters: int = 15, method: str = "average") -> pd.Series:
    """Hierarchical clustering on d = sqrt(2(1-ρ)). Returns symbol -> cluster id (1..k)."""
    c = corr.copy()
    if c.isna().any().any():
        raise ValueError("correlation matrix มีค่าว่าง: เลือกเฉพาะหุ้นที่มีข้อมูลพอก่อน")
    if len(c) < 2:
        return pd.Series(1, index=c.index, name="cluster")
    d = np.sqrt(np.clip(2.0 * (1.0 - c.values), 0.0, None))
    np.fill_diagonal(d, 0.0)
    d = (d + d.T) / 2
    Z = linkage(squareform(d, checks=False), method=method)
    k = min(n_clusters, len(c))
    labels = fcluster(Z, t=k, criterion="maxclust")
    return pd.Series(labels, index=c.index, name="cluster")


def name_clusters(clusters: pd.Series, sector_map: pd.DataFrame) -> dict:
    """Name each cluster after its most common sector, e.g. 'กลุ่มที่ขยับคล้าย Banks'."""
    sec = sector_of(clusters.index, sector_map)
    names, used = {}, {}
    sizes = clusters.value_counts()
    for cid in sizes.index:  # larger clusters get the plain name first
        members = clusters.index[clusters == cid]
        counts = sec[members].value_counts()
        top = sorted(counts.index[counts == counts.max()])[0]
        used[top] = used.get(top, 0) + 1
        suffix = "" if used[top] == 1 else f" (ชุดที่ {used[top]})"
        names[int(cid)] = {"name": f"กลุ่มที่ขยับคล้าย {top}{suffix}", "dominant_sector": top,
                           "size": int(len(members))}
    return names


def compare_with_sector(clusters: pd.Series, sector_map: pd.DataFrame) -> pd.DataFrame:
    """Per stock: team sector, cluster, cluster name, and whether they differ."""
    names = name_clusters(clusters, sector_map)
    sec = sector_of(clusters.index, sector_map)
    df = pd.DataFrame({
        "sector_group": sec,
        "cluster": clusters,
        "cluster_name": [names[int(c)]["name"] for c in clusters],
        "cluster_sector": [names[int(c)]["dominant_sector"] for c in clusters],
    })
    df["moves_like_other"] = (df["sector_group"] != df["cluster_sector"]) & (df["sector_group"] != UNMAPPED)
    df.attrs["ari_vs_sector"] = float(adjusted_rand_score(sec.values, clusters.values)) if len(df) > 1 else None
    return df


def fallback_labels(symbols, sector_map: pd.DataFrame) -> pd.DataFrame:
    """For stocks without enough data: team sector, tagged as such."""
    sec = sector_of(symbols, sector_map)
    return pd.DataFrame({"sector_group": sec, "cluster": np.nan,
                         "cluster_name": [f"{s} — {CLUSTER_FALLBACK_TAG}" for s in sec],
                         "cluster_sector": sec, "moves_like_other": False}, index=list(symbols))


def cluster_from_returns(returns: pd.DataFrame, sector_map: pd.DataFrame, config: dict,
                         window: int | None = None, end=None) -> dict:
    """Run the full clustering step on the last `window` dates (before `end`)."""
    window = window or config["risk"]["window_days"]
    rw = window_slice(returns, window, end)
    min_days = min(config["risk"]["min_days_full"], window)  # >=250, or >=120 with window 120
    elig = eligible_for_clustering(rw, min_days)
    excluded = sorted(set(returns.columns) - set(elig))
    corr = rw[elig].corr()
    clusters = cluster_stocks(corr, config["clustering"]["n_clusters"], config["clustering"]["linkage"])
    table = compare_with_sector(clusters, sector_map)
    fb = fallback_labels(excluded, sector_map)
    return {
        "table": table, "fallback": fb, "clusters": clusters,
        "names": name_clusters(clusters, sector_map),
        "ari_vs_sector": table.attrs["ari_vs_sector"],
        "window": window, "min_days": min_days,
        "start": rw.index[0] if len(rw) else None, "end": rw.index[-1] if len(rw) else None,
        "excluded": excluded,
    }


def moves_like_other_texts(table: pd.DataFrame, sector_map: pd.DataFrame, start, end) -> list[str]:
    th = sector_map.drop_duplicates("sector_group").set_index("sector_group")["sector_th"].to_dict()
    out = []
    period = f"{pd.Timestamp(start).date()} ถึง {pd.Timestamp(end).date()}"
    for s, r in table[table["moves_like_other"]].iterrows():
        sname = th.get(r["sector_group"], r["sector_group"])
        out.append(f"{s} อยู่กลุ่ม{sname} ({SECTOR_TAG}) แต่ราคาเคลื่อนไหวคล้ายกลุ่ม "
                   f"{r['cluster_sector']} ในช่วง {period}")
    return out


def hidden_concentration(w: pd.Series, clusters: pd.Series, sector_map: pd.DataFrame,
                         threshold: float = 0.40) -> list[dict]:
    """Clusters holding > threshold of the portfolio while spanning >= 2 team sectors."""
    held = [s for s in w.index if s in clusters.index and w[s] > 0]
    if not held:
        return []
    names = name_clusters(clusters, sector_map)
    sec = sector_of(held, sector_map)
    out = []
    for cid, members in pd.Series(held, index=held).groupby(clusters[held]):
        tot = float(w[members.index].sum())
        sectors = sorted(set(sec[members.index]))
        if tot > threshold and len(sectors) >= 2:
            out.append({
                "cluster": int(cid), "cluster_name": names[int(cid)]["name"], "weight": tot,
                "members": list(members.index), "sectors": sectors,
                "text": f"พอร์ต {tot:.0%} อยู่ในหุ้นที่ราคาขยับคล้ายกัน แม้จะอยู่ต่างกลุ่มอุตสาหกรรม "
                        f"({', '.join(members.index)})",
            })
    return out


def cluster_stability(returns: pd.DataFrame, sector_map: pd.DataFrame, config: dict) -> dict:
    """ARI between clusterings at the configured windows, and each vs the team sectors."""
    wins = config["clustering"]["stability_windows"]
    res = {w: cluster_from_returns(returns, sector_map, config, window=w) for w in wins}
    out = {"windows": wins, "ari_vs_sector": {w: res[w]["ari_vs_sector"] for w in wins},
           "n_stocks": {w: int(len(res[w]["clusters"])) for w in wins}}
    if len(wins) == 2:
        a, b = res[wins[0]]["clusters"], res[wins[1]]["clusters"]
        common = sorted(set(a.index) & set(b.index))
        out["ari_between_windows"] = float(adjusted_rand_score(a[common], b[common])) if len(common) > 1 else None
        out["n_common"] = len(common)
    return out
