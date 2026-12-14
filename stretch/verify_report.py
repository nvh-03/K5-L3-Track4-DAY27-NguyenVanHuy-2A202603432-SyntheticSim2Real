"""Đo lại các số trong submission/REPORT.md không có sẵn trong results/.

Chạy: python stretch/verify_report.py  ->  stretch/results/report_checks.json
  - Mục 5: hậu quả nếu không sửa B2, B3, B4 (tạm cài lại lỗi gốc trong bộ nhớ, không đổi starter/).
  - Mục 6, dự đoán 2: trộn riêng gen_pool chưa lọc, tách theo từng loại lỗi nhãn.
  - Mục 3 và 4: độ nhạy ngưỡng khử trùng, ảnh hưởng của mẫu rò rỉ, độ ổn định của DR qua 20 seed.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from common import OUT, PACKS, audit, curation, load, mixing, sim_adapt, sweep, train_detector_head
from lib.io import load_pack, write_json
from starter import label_trust

ALPHA = 0.30
RAIN_CHANNELS = slice(16, 22)  # kênh mang tín hiệu đêm mưa (W_RAIN trong data/generate.py)


# --- Bản lỗi gốc của starter/ trước khi sửa ---
def buggy_box_area(boxes):
    b = np.asarray(boxes, dtype=float)
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])


def buggy_channel_mean_std(X):
    X = np.asarray(X, dtype=float)
    return np.full(X.shape[1], X.mean()), np.full(X.shape[1], max(float(X.std()), 1e-6))


def buggy_ece(y, p, n_bins=10):
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(np.mean([abs(y[bins == b].mean() - p[bins == b].mean()) for b in np.unique(bins)]))


@contextmanager
def patched(module, name, replacement):
    original = getattr(module, name)
    setattr(module, name, replacement)
    try:
        yield
    finally:
        setattr(module, name, original)


def train_mix(d, X, y, alpha=ALPHA):
    return train_detector_head(*mixing.make_same_budget_mix(d["X_tr"], d["y_tr"], X, y, alpha))


def metrics(d, head) -> dict:
    s = audit.slice_metrics(d["y_va"], head.predict_proba(d["X_va"]), d["sl_va"])["per_slice"]
    return {
        "night_rain_recall": s["night_rain"]["recall"], "night_rain_precision": s["night_rain"]["precision"],
        "day_clear_recall": s["day_clear"]["recall"], "day_clear_f1": s["day_clear"]["f1"],
    }


def check_prediction_2(d) -> dict:
    G = d["gen"]
    missing = (G["verifier_scores"] < 0.55) | (label_trust.box_area(G["verifier_boxes"]) <= 0)
    low_iou = ~missing & (label_trust.box_iou(G["prompt_boxes"], G["verifier_boxes"]) < 0.60)
    ghost = ~missing & ~low_iou & (G["ghost_count"] > 0)
    clean = ~(missing | low_iou | ghost)
    groups = {
        "clean_only": clean, "clean_plus_missing": clean | missing, "clean_plus_low_iou": clean | low_iou,
        "clean_plus_ghost": clean | ghost, "all_unfiltered": np.ones(len(clean), dtype=bool),
    }
    heads = {k: train_mix(d, G["emb"][m], G["label"][m]) for k, m in groups.items()}
    v1 = train_detector_head(d["X_tr"], d["y_tr"])
    clean_model = train_detector_head(G["emb"][clean], G["label"][clean])
    agrees = clean_model.predict(G["emb"]) == G["label"]

    def cos(a, b):
        u, v = a.w[RAIN_CHANNELS], b.w[RAIN_CHANNELS]
        return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))

    return {
        "v1": metrics(d, v1),
        "mix_alpha_0.30": {k: {"n": int(groups[k].sum()), **metrics(d, h)} for k, h in heads.items()},
        "unfiltered_recall_by_alpha": {
            str(a): metrics(d, train_mix(d, G["emb"], G["label"], a))["night_rain_recall"] for a in (0.10, 0.20, 0.30, 0.45)
        },
        "bad_samples": int((~clean).sum()),
        "bad_samples_contradicted_by_clean_model": int((~agrees[~clean]).sum()),
        "rain_weight_cosine_vs_clean": {
            "v1": cos(v1, heads["clean_only"]), "unfiltered": cos(heads["all_unfiltered"], heads["clean_only"]),
        },
    }


def check_b2(d) -> dict:
    G = d["gen"]
    good = label_trust.box_iou(G["prompt_boxes"], G["verifier_boxes"])
    thresholds = (0.10, 0.30, 0.60)
    kept = {str(t): {"fixed": label_trust.filter_label_trust(G, min_iou=t)[1]["kept"]} for t in thresholds}
    with patched(label_trust, "box_area", buggy_box_area):
        bad = label_trust.box_iou(G["prompt_boxes"], G["verifier_boxes"])
        worst = float(label_trust.box_iou([[0, 0, 10, 10]], [[20, 20, 30, 30]])[0])
        for t in thresholds:
            kept[str(t)]["with_bug"] = label_trust.filter_label_trust(G, min_iou=t)[1]["kept"]
    changed = np.abs(bad - good) > 1e-6
    return {
        "wrong_iou_count": int(changed.sum()), "wrong_iou_min": float(bad[changed].min()),
        "wrong_iou_max": float(bad[changed].max()), "true_iou_max_of_those": float(good[changed].max()),
        "disjoint_example_iou": worst, "kept_by_min_iou": kept,
    }


def targeted_dr(pack, seed=12, **overrides):
    X, y, _ = sim_adapt.sanitize_sim_pool(pack.sim["emb"], pack.sim["label"])
    gap = sim_adapt.estimate_real_gap(X, pack.real["unlabeled_night_rain_emb"])
    jitter = overrides.pop("jitter_range", 0.15)
    out = sim_adapt.apply_targeted_dr(X, {**gap, **overrides}, seed=seed, jitter_range=jitter)
    active = np.array([c[c != 0].mean() for c in out.T])
    return out, y, float(np.linalg.norm(active - gap["real_active_mean"]))


def check_b3(d, pack) -> dict:
    clean_sim, _, _ = sim_adapt.sanitize_sim_pool(pack.sim["emb"], pack.sim["label"])
    mean, std = sim_adapt.channel_mean_std(clean_sim)
    out = {
        "channel_mean_range": [float(mean.min()), float(mean.max())],
        "channel_std_range": [float(std.min()), float(std.max())],
        "pooled_mean": float(clean_sim.mean()), "pooled_std": float(clean_sim.std()),
    }
    X, y, gap = targeted_dr(pack)
    out["fixed"] = {**metrics(d, train_mix(d, X, y)), "center_gap_after_dr": gap}
    # Thống kê kênh thật không đi qua channel_mean_std, nên lỗi chỉ làm hỏng phía sim.
    with patched(sim_adapt, "channel_mean_std", buggy_channel_mean_std):
        X, y, gap = targeted_dr(pack)
    out["with_bug"] = {**metrics(d, train_mix(d, X, y)), "center_gap_after_dr": gap}
    return out


def check_b4(d) -> dict:
    keep, _ = label_trust.filter_label_trust(d["gen"])
    keep, _ = curation.dedup_and_decontaminate(d["gen"]["emb"], keep, d["X_va"])
    X = np.vstack([d["gen"]["emb"][keep], d["sim_X"]])
    y = np.concatenate([d["gen"]["label"][keep], d["sim_y"]])
    p = train_mix(d, X, y, 0.10).predict_proba(d["X_va"])
    return {"fixed": mixing.expected_calibration_error(d["y_va"], p), "with_bug": buggy_ece(d["y_va"], p)}


def check_dedup_and_dr(d, pack) -> dict:
    G = d["gen"]
    trust, _ = label_trust.filter_label_trust(G)
    kept = {str(t): curation.dedup_and_decontaminate(G["emb"], trust, d["X_va"], t, t)[1]["kept_final"]
            for t in (0.90, 0.95, 0.99)}

    def recalls(val_embs):
        m, _ = curation.dedup_and_decontaminate(G["emb"], trust, val_embs)
        rows = sweep(d, np.vstack([G["emb"][m], d["sim_X"]]), np.concatenate([G["label"][m], d["sim_y"]]))
        return {str(r["alpha"]): r["night_rain_recall"] for r in rows if 0 < r["alpha"] <= 0.30}

    def seeds(**kw):
        r = [metrics(d, train_mix(d, *targeted_dr(pack, s, **kw)[:2]))["night_rain_recall"] for s in range(20)]
        return {"min": min(r), "mean": float(np.mean(r)), "max": max(r)}

    return {
        "kept_by_dedup_threshold": kept,
        "recall_without_leaks": recalls(d["X_va"]), "recall_with_leaks": recalls(np.empty((0, d["X_va"].shape[1]))),
        "targeted_dr_20_seeds": seeds(), "wide_dr_20_seeds": seeds(dropout_p=0.78, jitter_range=3.4),
    }


def main() -> None:
    d, pack = load("MSHV"), load_pack(PACKS["MSHV"])
    res = {
        "prediction_2": check_prediction_2(d), "b2": check_b2(d), "b3": check_b3(d, pack), "b4": check_b4(d),
        "dedup_and_dr": check_dedup_and_dr(d, pack),
    }
    write_json(OUT / "report_checks.json", res)

    pct = lambda v: f"{100 * v:.1f} %"  # noqa: E731
    p2 = res["prediction_2"]
    print("Mục 6 · dự đoán 2, trộn riêng gen_pool ở α = 0,30")
    print(f"  {'v1 (không trộn)':22s}       recall {pct(p2['v1']['night_rain_recall'])}")
    for k, m in p2["mix_alpha_0.30"].items():
        print(f"  {k:22s} n={m['n']:3d} recall {pct(m['night_rain_recall'])}, precision {pct(m['night_rain_precision'])}, "
              f"F1 ban ngày {pct(m['day_clear_f1'])}")
    c = p2["rain_weight_cosine_vs_clean"]
    print(f"  chưa lọc theo α: { {a: pct(r) for a, r in p2['unfiltered_recall_by_alpha'].items()} }")
    print(f"  mẫu lỗi trái nhãn: {p2['bad_samples_contradicted_by_clean_model']}/{p2['bad_samples']}; "
          f"cosine trọng số đêm mưa: v1 {c['v1']:+.2f}, chưa lọc {c['unfiltered']:+.2f}")
    b2 = res["b2"]
    print(f"Mục 5 · B2: {b2['wrong_iou_count']} IoU sai, từ {b2['wrong_iou_min']:.2f} đến {b2['wrong_iou_max']:.2f}; "
          f"hai hộp rời nhau -> {b2['disjoint_example_iou']:.1f}; số mẫu giữ theo min_iou {b2['kept_by_min_iou']}")
    b3 = res["b3"]
    print(f"Mục 5 · B3: mean kênh {b3['channel_mean_range'][0]:.2f}..{b3['channel_mean_range'][1]:.2f}, "
          f"std {b3['channel_std_range'][0]:.2f}..{b3['channel_std_range'][1]:.2f}, gộp {b3['pooled_mean']:.2f}/{b3['pooled_std']:.2f}")
    for k in ("fixed", "with_bug"):
        m = b3[k]
        print(f"  {k:8s} recall đêm mưa {pct(m['night_rain_recall'])}, recall ban ngày {pct(m['day_clear_recall'])}, "
              f"F1 ban ngày {pct(m['day_clear_f1'])}, lệch tâm còn lại {m['center_gap_after_dr']:.2f}")
    print(f"Mục 5 · B4: ECE đúng {res['b4']['fixed']:.3f}, có lỗi {res['b4']['with_bug']:.3f}")
    print(f"Mục 3, 4 · {res['dedup_and_dr']}")


if __name__ == "__main__":
    main()
