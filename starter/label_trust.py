"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    boxes = np.asarray(boxes, dtype=float)
    # Chặn từng cạnh về 0 trước khi nhân: hai cạnh cùng âm nhân nhau sẽ ra diện tích dương giả.
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return w * h


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4).

    Mỗi hàng có dạng [x1, y1, x2, y2]. Nếu một trong hai hộp có diện tích <= 0 (ví dụ hộp rỗng [-1, -1, -1, -1]),
    IoU của cặp đó bằng 0.0.

    Ví dụ:
        box_a = [[0, 0, 10, 10]], box_b = [[5, 0, 15, 10]]
        -> diện tích giao = 50, diện tích hợp = 100 + 100 - 50 = 150 -> IoU = 1/3 ≈ 0.333333.
    """
    a = np.asarray(boxes_a, dtype=float)
    b = np.asarray(boxes_b, dtype=float)
    area_a, area_b = box_area(a), box_area(b)

    # Hộp giao: góc trên-trái lớn nhất và góc dưới-phải nhỏ nhất; hai hộp rời nhau cho diện tích 0.
    inter = box_area(np.column_stack([np.maximum(a[:, :2], b[:, :2]), np.minimum(a[:, 2:], b[:, 2:])]))
    union = area_a + area_b - inter
    valid = (area_a > 0) & (area_b > 0)
    return np.divide(inter, union, out=np.zeros(len(a), dtype=float), where=valid)


def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier).

    Xét từng mẫu theo đúng thứ tự ưu tiên loại trừ (mỗi mẫu bị loại chỉ tính vào nguyên nhân đầu tiên khớp):
        1. Thiếu vật ("missing_object"): `verifier_scores < min_score` HOẶC `box_area(verifier_boxes) <= 0`.
        2. Lệch hộp ("low_iou")        : `box_iou(prompt_boxes, verifier_boxes) < min_iou`.
        3. Thừa vật ma ("unlabeled_ghost"): `ghost_count > max_ghosts`.
        4. Các mẫu qua cả 3 cổng trên được giữ (`keep_mask[i] = True`).

    Trả về `(keep_mask, report)` với `report` gồm:
        `total`, `kept`, `retention_rate`, `dropped_missing`, `dropped_low_iou`, `dropped_ghost`.
    """
    verifier_boxes = np.asarray(gen_pack["verifier_boxes"], dtype=float)
    scores = np.asarray(gen_pack["verifier_scores"], dtype=float)
    ghosts = np.asarray(gen_pack["ghost_count"])

    # Mỗi cổng chỉ xét mẫu đã qua các cổng trước, nên một mẫu bị loại chỉ được đếm một lần.
    missing = (scores < min_score) | (box_area(verifier_boxes) <= 0)
    low_iou = ~missing & (box_iou(gen_pack["prompt_boxes"], verifier_boxes) < min_iou)
    ghost = ~missing & ~low_iou & (ghosts > max_ghosts)
    keep_mask = ~(missing | low_iou | ghost)

    total, kept = len(keep_mask), int(np.sum(keep_mask))
    return keep_mask, {
        "total": total,
        "kept": kept,
        "retention_rate": kept / total if total > 0 else 0.0,
        "dropped_missing": int(np.sum(missing)),
        "dropped_low_iou": int(np.sum(low_iou)),
        "dropped_ghost": int(np.sum(ghost)),
    }


def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset — Slide 75).

    Tham số:
        keep_mask      : mảng bool (N,) toàn bộ gen_pool từ filter_label_trust.
        audit_mask     : mảng bool (N,) đánh dấu M mẫu đã được người kiểm tay.
        audit_is_clean : mảng {0, 1} dài M (1 = mẫu thật sự sạch, 0 = mẫu lỗi nhãn).

    Trả về dict:
        - "kept_in_audit"          : số mẫu được giữ trong tập kiểm tay.
        - "clean_precision_kept"   : tỷ lệ mẫu sạch trong nhóm được giữ (0.0 nếu kept_in_audit == 0).
        - "dirty_rejection_recall" : tỷ lệ mẫu bẩn (audit_is_clean == 0) đã bị loại thành công (1.0 nếu không có mẫu bẩn).
        - "residual_noise_rate"    : 1.0 - clean_precision_kept (0.0 nếu kept_in_audit == 0).
    """
    # audit_is_clean chỉ dài M, nên phải rút keep_mask về đúng M mẫu đã kiểm tay.
    kept = np.asarray(keep_mask, dtype=bool)[np.asarray(audit_mask, dtype=bool)]
    clean = np.asarray(audit_is_clean).astype(bool)
    n_kept, n_dirty = int(np.sum(kept)), int(np.sum(~clean))

    precision = int(np.sum(kept & clean)) / n_kept if n_kept > 0 else 0.0
    return {
        "kept_in_audit": n_kept,
        "clean_precision_kept": precision,
        "dirty_rejection_recall": int(np.sum(~kept & ~clean)) / n_dirty if n_dirty > 0 else 1.0,
        "residual_noise_rate": 1.0 - precision if n_kept > 0 else 0.0,
    }
