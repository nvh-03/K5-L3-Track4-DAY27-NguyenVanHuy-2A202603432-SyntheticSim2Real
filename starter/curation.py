"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math

import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    A_unit = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B_unit = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return A_unit @ B_unit.T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    embs = np.asarray(embs, dtype=float)
    candidates = np.flatnonzero(np.asarray(candidate_mask, dtype=bool))

    # 1. Chống rò rỉ: chạy trước để mẫu rò rỉ không chiếm chỗ của mẫu sạch ở bước khử trùng.
    survivors = candidates
    if len(val_embs) > 0 and len(candidates) > 0:
        max_val_sim = cosine_sim_matrix(embs[candidates], val_embs).max(axis=1)
        survivors = candidates[max_val_sim < leak_thresh]

    # 2. Khử trùng tham lam: chỉ so với các mẫu ĐÃ GIỮ, không so với mẫu đã bị loại.
    sim = cosine_sim_matrix(embs[survivors], embs[survivors])
    kept: list[int] = []  # vị trí trong survivors
    for i in range(len(survivors)):
        if not np.any(sim[i, kept] >= dup_thresh):
            kept.append(i)

    final_keep_mask = np.zeros(len(embs), dtype=bool)
    final_keep_mask[survivors[kept]] = True
    return final_keep_mask, {
        "candidates_in": len(candidates),
        "dropped_val_leak": len(candidates) - len(survivors),
        "dropped_duplicate": len(survivors) - len(kept),
        "kept_final": len(kept),
    }


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    w = np.asarray(weights, dtype=float).ravel()
    total = float(np.sum(w))
    if total <= 0:  # gồm cả mảng rỗng
        return 0.0
    return total ** 2 / float(np.sum(w ** 2))


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    labels = np.asarray(labels).ravel()
    keep_mask = np.asarray(keep_mask, dtype=bool)
    candidates = np.flatnonzero(keep_mask)
    if len(candidates) <= budget_k:
        return keep_mask.copy()

    u = 1.0 - np.abs(2.0 * np.asarray(v1_probs, dtype=float).ravel() - 1.0)
    # Sắp xếp ổn định: khi hoà độ bất định, chỉ số nhỏ hơn vẫn đứng trước.
    ranked = candidates[np.argsort(-u[candidates], kind="stable")]

    # Hạn mức mỗi lớp; chặn ở budget_k // 2 để hai lớp cộng lại không vượt ngân sách.
    q = min(int(math.floor(budget_k * min_class_ratio)), budget_k // 2)
    selected = np.zeros(len(labels), dtype=bool)
    selected[ranked[labels[ranked] == 1][:q]] = True
    selected[ranked[labels[ranked] == 0][:q]] = True

    # Phần ngân sách còn dư lấy theo độ bất định, không phân biệt lớp.
    remaining = ranked[~selected[ranked]]
    selected[remaining[: budget_k - int(np.sum(selected))]] = True
    return selected
