"""ST1 · Tự chọn (min_iou, min_score) từ 60 mẫu kiểm tay thay cho ngưỡng cố định (0.60, 0.55).

Chạy: python stretch/tune_trust.py  ->  stretch/results/st1_tune_trust.json
"""
from __future__ import annotations

import numpy as np

from common import OUT, PACKS, clean_pool, load, select, sweep
from lib.io import write_json
from starter.label_trust import audit_filter_quality, filter_label_trust

FIXED = (0.60, 0.55)
IOU_GRID = np.round(np.arange(0.0, 0.951, 0.05), 2)
SCORE_GRID = np.round(np.arange(0.0, 0.951, 0.05), 2)
MIN_PRECISION = 0.98


def tune_thresholds(gen: dict) -> dict:
    """Giữ nhiều mẫu nhất với clean_precision_kept >= MIN_PRECISION trên tập kiểm tay.

    Nhiều cặp ngưỡng thường hoà nhau; khi đó lấy cặp gần tâm vùng hoà nhất để cách đều các mép.
    """
    audit_mask, is_clean = gen["audit_mask"], gen["audit_is_clean"]
    rows = []
    for min_iou in IOU_GRID:
        for min_score in SCORE_GRID:
            keep, rep = filter_label_trust(gen, float(min_iou), float(min_score))
            if audit_filter_quality(keep, audit_mask, is_clean)["clean_precision_kept"] >= MIN_PRECISION:
                rows.append((rep["kept"], float(min_iou), float(min_score)))
    if not rows:
        raise ValueError("Không cặp ngưỡng nào đạt MIN_PRECISION trên tập kiểm tay")
    most = max(r[0] for r in rows)
    tied = np.array([r[1:] for r in rows if r[0] == most])
    best = tied[np.argmin(np.sum((tied - tied.mean(axis=0)) ** 2, axis=1))]
    return {
        "min_iou": float(best[0]), "min_score": float(best[1]), "n_tied": len(tied),
        "tied_iou_range": [float(tied[:, 0].min()), float(tied[:, 0].max())],
        "tied_score_range": [float(tied[:, 1].min()), float(tied[:, 1].max())],
    }


def with_verifier_jitter(gen: dict, std_px: float, seed: int = 0) -> dict:
    """[MÔ PHỎNG] Verifier định vị kém hơn: thêm nhiễu Gauss (pixel) vào các hộp hợp lệ."""
    boxes = gen["verifier_boxes"].astype(float)
    noise = np.random.default_rng(seed).normal(0.0, std_px, size=boxes.shape)
    valid = boxes[:, 2] > boxes[:, 0]
    return {**gen, "verifier_boxes": np.where(valid[:, None], boxes + noise, boxes)}


def evaluate(d: dict, gen: dict, reference: np.ndarray, min_iou: float, min_score: float) -> dict:
    keep, rep = filter_label_trust(gen, min_iou, min_score)
    quality = audit_filter_quality(keep, gen["audit_mask"], gen["audit_is_clean"])
    X, y = clean_pool({**d, "gen": gen}, keep)
    best = select(sweep(d, X, y))
    return {
        "min_iou": min_iou, "min_score": min_score, "kept": rep["kept"],
        "kept_outside_reference": int(np.sum(keep & ~reference)),
        "clean_precision_kept": quality["clean_precision_kept"],
        "selected_alpha": best["alpha"],
        "night_rain_recall": best["night_rain_recall"],
        "day_clear_f1": best["day_clear_f1"],
    }


def main() -> None:
    result = {}
    for name in PACKS:
        d = load(name)
        # Mốc đối chiếu: tập giữ lại khi verifier chưa bị thêm nhiễu.
        reference, _ = filter_label_trust(d["gen"], *FIXED)
        for jitter in (0.0, 10.0, 20.0):
            gen = with_verifier_jitter(d["gen"], jitter) if jitter else d["gen"]
            tuned = tune_thresholds(gen)
            row = {
                "tuning": tuned,
                "fixed": evaluate(d, gen, reference, *FIXED),
                "tuned": evaluate(d, gen, reference, tuned["min_iou"], tuned["min_score"]),
            }
            result[f"{name}_jitter{jitter:g}px"] = row
            print(f"{name} nhiễu verifier +{jitter:g}px · số cặp ngưỡng hoà {tuned['n_tied']}, "
                  f"IoU {tuned['tied_iou_range']}, score {tuned['tied_score_range']}")
            for k in ("fixed", "tuned"):
                r = row[k]
                print(f"  {k}: ({r['min_iou']:.2f}, {r['min_score']:.2f}) giữ {r['kept']} "
                      f"(ngoài mốc {r['kept_outside_reference']}), precision {r['clean_precision_kept']:.3f}, "
                      f"α*={r['selected_alpha']:.2f}, NR recall {r['night_rain_recall']:.3f}, DC F1 {r['day_clear_f1']:.3f}")
    OUT.mkdir(exist_ok=True)
    write_json(OUT / "st1_tune_trust.json", result)


if __name__ == "__main__":
    main()
