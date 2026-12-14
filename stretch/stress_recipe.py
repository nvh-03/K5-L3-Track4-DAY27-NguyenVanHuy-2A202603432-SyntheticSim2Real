"""Thử build_v2_recipe trên các kịch bản khó TỰ DỰNG, mỗi gói có tập test riêng mà recipe không thấy.

Chạy: python stretch/stress_recipe.py [số_seed]  ->  stretch/results/recipe_stress.json
KHÔNG phải gói Release Pack E1–E5. Kịch bản dựng từ data/generate.py theo mô tả trong docstring của
build_v2_recipe; công thức điểm lấy theo eval_open_challenge trong evaluate.py.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from common import OUT, train_detector_head
from data import generate as gen
from lib.io import load_pack, write_json
from lib.model import DetectorHead
from starter import mixing

FIRST_SEED = 2001  # khác các seed đã dùng để tinh chỉnh (1–12) và kiểm tra lần đầu (101–112)
BASE = dict(dropout_p=0.22, rain_shift=0.75, sim_exaggerate=3.8, sim_offset=1.4,
            halluc_rate=0.32, dup_rate=0.20, leak_count=22)
# "variant" đi vào bộ sinh; các khoá còn lại được áp sau khi sinh.
SCENARIOS = {
    "chuẩn": {},
    "ảo giác 55 %": {"variant": {"halluc_rate": 0.55}},
    "lật 20 % nhãn qua cổng": {"flip": 0.20},
    "sim hỏng 20 %, lệch mạnh": {"glitch": 0.20, "variant": {"sim_exaggerate": 6.0, "sim_offset": 2.4}},
    "chỉ còn 12 % mẫu dương": {"keep_pos": 0.12},
    "chỉ còn 4 % mẫu dương": {"keep_pos": 0.04},
    "chỉ còn 10 % mẫu âm": {"keep_neg": 0.10},
    "rớt tín hiệu 42 %": {"variant": {"dropout_p": 0.42, "rain_shift": 1.2}},
    "gộp nhiều lỗi": {"flip": 0.10, "glitch": 0.15, "keep_pos": 0.20,
                      "variant": {"halluc_rate": 0.50, "dropout_p": 0.34, "sim_exaggerate": 5.5}},
}


def build(spec: dict, seed: int):
    variant = {**BASE, **spec.get("variant", {})}
    rng = np.random.default_rng(seed + 999)
    with tempfile.TemporaryDirectory() as tmp:
        gen.generate(Path(tmp), variant, seed)
        pack = load_pack(Path(tmp))
    R, G, S = pack.real, pack.gen, pack.sim
    if "flip" in spec:
        flip = rng.random(len(G["label"])) < spec["flip"]
        G["label"] = np.where(flip, 1 - G["label"], G["label"])
    for label, key in ((1, "keep_pos"), (0, "keep_neg")):
        if key in spec:
            mask = (G["label"] != label) | (rng.random(len(G["label"])) < spec[key])
            G["audit_is_clean"] = G["audit_is_clean"][mask[G["audit_mask"]]]
            G = {k: (v if k == "audit_is_clean" else v[mask]) for k, v in G.items()}
            mask = (S["label"] != label) | (rng.random(len(S["label"])) < spec[key])
            S = {k: v[mask] for k, v in S.items()}
    if "glitch" in spec:
        rows = np.flatnonzero(rng.random(len(S["label"])) < spec["glitch"])
        S["emb"][rows, rng.integers(0, gen.DIM, len(rows))] = rng.choice([np.nan, np.inf, 48, -48, 17, -17], len(rows))
    test_rng = np.random.default_rng(seed + 5555)
    parts = [gen._sample_real_scenes(test_rng, n, 6, s, variant, 0) for s, n in ((0, 120), (1, 24), (2, 20), (3, 60))]
    return R, G, S, [np.concatenate([p[i] for p in parts]) for i in range(3)]


def score(R, G, S, test) -> dict:
    hv = R["honest_val_mask"].astype(bool)
    X, y, s = test
    out = mixing.build_v2_recipe(
        R["emb"][~hv], R["label"][~hv], R["slice_id"][~hv], R["emb"][hv], R["label"][hv], R["slice_id"][hv],
        R["unlabeled_night_rain_emb"], G, S["emb"], S["label"])
    p = DetectorHead(out["w"], out["b"]).predict_proba(X)
    p0 = train_detector_head(R["emb"][~hv], R["label"][~hv]).predict_proba(X)
    night, day = s == 3, s == 0
    f1 = mixing._f1_at
    night_f1, day_f1 = f1(y[night], p[night], out["threshold"]), f1(y[day], p[day], out["threshold"])
    day_drop = f1(y[day], p0[day], 0.5) - day_f1
    ece = mixing.expected_calibration_error(y, p)
    raw = np.clip((night_f1 - 0.55) / 0.38, 0, 1) - 12 * max(0.0, day_drop - 0.025) - 5 * max(0.0, ece - 0.06)
    return {"score": float(np.clip(raw, 0, 1)), "night_f1": night_f1, "v1_night_f1": f1(y[night], p0[night], 0.5),
            "day_f1_drop": day_drop, "ece": ece}


def main() -> None:
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    result, every = {}, []
    for name, spec in SCENARIOS.items():
        runs = [score(*build(spec, FIRST_SEED + i)) for i in range(n_seeds)]
        every += [r["score"] for r in runs]
        result[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        result[name]["score_min"] = min(r["score"] for r in runs)
        m = result[name]
        print(f"{name:26s} điểm {m['score']:.3f} (thấp nhất {m['score_min']:.2f})  F1 đêm mưa {m['v1_night_f1']:.3f} -> "
              f"{m['night_f1']:.3f}  F1 ban ngày giảm {100 * m['day_f1_drop']:.1f} điểm %  ECE {m['ece']:.3f}")
    # Điểm thật là trung bình 5 gói, nên ước lượng độ dao động bằng cách bốc ngẫu nhiên 5 gói.
    draws = np.random.default_rng(0).choice(every, size=(20000, 5)).mean(axis=1) * 15
    summary = {"mean_points_of_15": 15 * float(np.mean(every)), "n_packs": len(every),
               "five_pack_p5": float(np.quantile(draws, 0.05)), "five_pack_p95": float(np.quantile(draws, 0.95))}
    print(f"\nTrung bình {summary['mean_points_of_15']:.1f}/15 trên {len(every)} gói tự dựng; "
          f"nếu bốc 5 gói: 90 % trường hợp nằm trong {summary['five_pack_p5']:.1f}–{summary['five_pack_p95']:.1f}")
    write_json(OUT / "recipe_stress.json", {"first_seed": FIRST_SEED, "seeds_per_scenario": n_seeds,
                                            "scenarios": result, "summary": summary})


if __name__ == "__main__":
    main()
