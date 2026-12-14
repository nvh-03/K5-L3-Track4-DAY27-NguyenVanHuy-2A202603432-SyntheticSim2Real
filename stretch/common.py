"""Phần dùng chung của ST1 và ST2: nạp dữ liệu, dựng kho tổng hợp sạch, quét alpha như CP5 của run.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB))

from lib.io import load_pack  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from run import ALPHAS, MAX_DAY_DROP  # noqa: E402
from starter import audit, curation, mixing, sim_adapt  # noqa: E402

OUT = LAB / "stretch" / "results"
PACKS = {
    "MSHV": LAB / "data" / "my_data",
    "P1": LAB / "tests" / "fixtures" / "P1",
    "P2": LAB / "tests" / "fixtures" / "P2",
}


def load(name: str) -> dict:
    """Gói dữ liệu đã chia train/val theo cảnh, kèm sim đã làm sạch và Targeted DR (seed như run.py)."""
    if not (PACKS[name] / "meta.json").is_file():
        raise SystemExit(f"Chưa có dữ liệu {name} tại {PACKS[name]}: chạy python run.py gen-data")
    pack = load_pack(PACKS[name])
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"])
    gap = sim_adapt.estimate_real_gap(sim_X, R["unlabeled_night_rain_emb"])
    return {
        "X_tr": R["emb"][~hv], "y_tr": R["label"][~hv],
        "X_va": R["emb"][hv], "y_va": R["label"][hv], "sl_va": R["slice_id"][hv],
        "gen": G, "sim_X": sim_adapt.apply_targeted_dr(sim_X, gap, seed=12), "sim_y": sim_y,
    }


def clean_pool(d: dict, trust_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mẫu AI sinh qua cổng nhãn và khử rò rỉ/trùng lặp, ghép với sim đã Targeted DR."""
    G = d["gen"]
    keep, _ = curation.dedup_and_decontaminate(G["emb"], trust_mask, d["X_va"])
    return np.vstack([G["emb"][keep], d["sim_X"]]), np.concatenate([G["label"][keep], d["sim_y"]])


def sweep(d: dict, X: np.ndarray, y: np.ndarray) -> list[dict]:
    """Quét ALPHAS ở cùng tổng trọng số len(y_tr), đo trên tập kiểm định thật tại ngưỡng 0,5."""
    rows = []
    for a in ALPHAS:
        head = train_detector_head(*mixing.make_same_budget_mix(d["X_tr"], d["y_tr"], X, y, a))
        s = audit.slice_metrics(d["y_va"], head.predict_proba(d["X_va"]), d["sl_va"])["per_slice"]
        rows.append({
            "alpha": a,
            "night_rain_recall": s["night_rain"]["recall"],
            "night_rain_f1": s["night_rain"]["f1"],
            "day_clear_recall": s["day_clear"]["recall"],
            "day_clear_f1": s["day_clear"]["f1"],
        })
    return rows


def select(rows: list[dict]) -> dict:
    """Áp đúng luật chọn alpha của CP5 và trả về dòng được chọn."""
    best = mixing.select_mix_ratio(rows, max_day_drop=MAX_DAY_DROP)["selected_alpha"]
    return next(r for r in rows if r["alpha"] == best)
