"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np

from lib.model import train_detector_head
from starter import curation, label_trust, sim_adapt

# Hệ số chọn (alpha, ngưỡng) trong build_v2_recipe.
DAY_F1_MARGIN = 0.010     # mức tụt F1 ban ngày được bỏ qua trên tập kiểm định
DAY_F1_PENALTY = 4.0
ECE_MARGIN = 0.05
ECE_PENALTY = 2.0


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            ece += (n_b / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0.0 <= alpha <= 0.95:  # viết dạng này để NaN cũng bị từ chối
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận được {alpha}")

    real_X, real_y = np.asarray(real_X), np.asarray(real_y)
    n_real, n_synth = len(real_y), len(synth_y)
    if alpha <= 0.0 or n_synth == 0:
        return real_X.copy(), real_y.copy(), np.ones(n_real, dtype=float)

    weights = np.concatenate([
        np.full(n_real, 1.0 - alpha),               # tổng = (1 - alpha) * B
        np.full(n_synth, alpha * n_real / n_synth),  # tổng = alpha * B
    ])
    return np.vstack([real_X, synth_X]), np.concatenate([real_y, synth_y]), weights


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    def guard(row: dict) -> float:
        return row.get("day_clear_f1", row["day_clear_recall"])

    rows = sorted(sweep_rows, key=lambda row: row["alpha"])
    base = rows[0]
    min_f1 = guard(base) - max_day_drop
    min_recall = base["day_clear_recall"] - max_day_drop

    eligible, rejected = [], []
    for row in rows:
        ok = guard(row) + 1e-12 >= min_f1 and row["day_clear_recall"] + 1e-12 >= min_recall
        (eligible if ok else rejected).append(row)

    # rows đã xếp theo alpha tăng dần nên dòng đầu tiên đạt mức tốt nhất có alpha nhỏ nhất.
    best_recall = max(row["night_rain_recall"] for row in eligible)
    best = next(row for row in eligible if row["night_rain_recall"] >= best_recall - 1e-9)
    return {
        "selected_alpha": best["alpha"],
        "baseline_day_clear_f1": guard(base),
        "min_allowed_day_clear_f1": min_f1,
        "selected_night_rain_recall": best["night_rain_recall"],
        "selected_day_clear_f1": guard(best),
        "selected_day_clear_recall": best["day_clear_recall"],
        "eligible_alphas": [row["alpha"] for row in eligible],
        "rejected_alphas": [row["alpha"] for row in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    s = np.asarray(slice_ids).ravel()
    day_neg = (s == 0) & (y == 0)
    night = s == 3
    n_day_neg, n_night_pos = int(np.sum(day_neg)), int(np.sum(night & (y == 1)))

    rows = []
    for th in np.round(0.15 + 0.05 * np.arange(15), 2):
        pred = p >= th
        tp = int(np.sum(pred & night & (y == 1)))
        fp = int(np.sum(pred & night & (y == 0)))
        denom = tp + fp + n_night_pos  # TP + FN = số mẫu dương, nên F1 = 2TP / (2TP + FP + FN) = 2TP / denom
        rows.append({
            "threshold": float(th),
            "night_rain_f1": 2.0 * tp / denom if denom > 0 else 0.0,
            "night_rain_recall": tp / n_night_pos if n_night_pos > 0 else 0.0,
            "day_clear_fpr": int(np.sum(pred & day_neg)) / n_day_neg if n_day_neg > 0 else 0.0,
        })

    allowed = [row for row in rows if row["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if not allowed:
        lowest = min(row["day_clear_fpr"] for row in rows)
        allowed = [row for row in rows if row["day_clear_fpr"] <= lowest + 1e-12]
    best_f1 = max(row["night_rain_f1"] for row in allowed)
    tied = [row for row in allowed if row["night_rain_f1"] >= best_f1 - 1e-9]
    return min(tied, key=lambda row: round(abs(row["threshold"] - 0.50), 6))


def _f1_at(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    pred = p >= threshold
    denom = int(np.sum(pred)) + int(np.sum(y == 1))
    return 2.0 * int(np.sum(pred & (y == 1))) / denom if denom > 0 else 0.0


def _balanced_class_weights(y: np.ndarray) -> np.ndarray:
    """Trọng số trung bình bằng 1, hai lớp có tổng bằng nhau (đều nhau nếu chỉ có một lớp)."""
    n, n_pos = len(y), int(np.sum(y == 1))
    if n_pos == 0 or n_pos == n:
        return np.ones(n, dtype=float)
    return np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * (n - n_pos)))


def _drop_channel_outliers(X: np.ndarray, y: np.ndarray, max_z: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Bỏ khung có gai nhiễu dưới ngưỡng tuyệt đối 20, dựa trên trung vị và MAD của từng kênh."""
    if len(X) == 0:
        return X, y
    med = np.median(X, axis=0)
    mad = 1.4826 * np.median(np.abs(X - med), axis=0) + 1e-6
    ok = np.all(np.abs(X - med) / mad < max_z, axis=1)
    return X[ok], y[ok]


def _balanced_gap_stats(sim_X: np.ndarray, sim_y: np.ndarray, real_unlabeled: np.ndarray) -> dict:
    """Như estimate_real_gap, nhưng hai lớp sim góp ngang nhau để lệch lớp không kéo lệch tâm căn chỉnh."""
    gap = sim_adapt.estimate_real_gap(sim_X, real_unlabeled)
    w = _balanced_class_weights(sim_y)[:, None]
    mean = np.mean(w * sim_X, axis=0)
    gap["sim_mean"] = mean
    gap["sim_std"] = np.maximum(np.sqrt(np.mean(w * (sim_X - mean) ** 2, axis=0)), 1e-6)
    return gap


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    # 1. Dữ liệu AI sinh: lọc nhãn, rồi khử rò rỉ và trùng lặp.
    trusted, _ = label_trust.filter_label_trust(gen_pack)
    keep, _ = curation.dedup_and_decontaminate(gen_pack["emb"], trusted, real_val_X)
    gen_X = np.asarray(gen_pack["emb"], dtype=float)[keep]
    gen_y = np.asarray(gen_pack["label"])[keep]

    # 2. Dữ liệu mô phỏng: bỏ khung hỏng, rồi đưa về miền đêm mưa thật.
    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    sim_X, sim_y = _drop_channel_outliers(sim_X, sim_y)
    if len(sim_y) > 0:
        gap = _balanced_gap_stats(sim_X, sim_y, real_unlabeled_nr)
        sim_X = sim_adapt.apply_targeted_dr(sim_X, gap, seed=0)

    # 3. Kiểm tra chéo: nhãn sim luôn đúng, nên dùng model học từ sim để bỏ mẫu AI sinh trái nhãn rõ rệt
    #    (loại lỗi mà cổng IoU không thấy được).
    if len(np.unique(sim_y)) == 2 and len(gen_y) > 0:
        p_gen = train_detector_head(sim_X, sim_y, _balanced_class_weights(sim_y)).predict_proba(gen_X)
        agree = np.where(gen_y == 1, p_gen, 1.0 - p_gen) >= 0.2
        gen_X, gen_y = gen_X[agree], gen_y[agree]

    synth_X = np.vstack([gen_X, sim_X])
    synth_y = np.concatenate([gen_y, sim_y])
    synth_w = _balanced_class_weights(synth_y)

    # 4. Chọn đồng thời alpha và ngưỡng trên tập kiểm định thật. F1 được làm trơn quanh ngưỡng
    #    để không bám vào một mốc may mắn.
    val_y = np.asarray(real_val_y)
    day, night = np.asarray(real_val_slices) == 0, np.asarray(real_val_slices) == 3
    n_real = len(real_train_y)

    def smooth_f1(p: np.ndarray, mask: np.ndarray, th: float) -> float:
        return float(np.mean([_f1_at(val_y[mask], p[mask], th + d) for d in (-0.03, 0.0, 0.03)]))

    base = train_detector_head(real_train_X, real_train_y)
    base_day_f1 = _f1_at(val_y[day], base.predict_proba(real_val_X)[day], 0.5)

    best_utility, best = -np.inf, None
    for alpha in np.round(np.arange(0.0, 0.701, 0.05), 2):
        X, y, w = make_same_budget_mix(real_train_X, real_train_y, synth_X, synth_y, float(alpha))
        if len(y) > n_real:
            w[n_real:] *= synth_w  # trung bình synth_w bằng 1 nên tổng ngân sách không đổi
        head = train_detector_head(X, y, w)
        p = head.predict_proba(real_val_X)
        ece_excess = max(0.0, expected_calibration_error(val_y, p) - ECE_MARGIN)
        for th in np.round(np.arange(0.30, 0.701, 0.05), 2):
            day_excess = max(0.0, base_day_f1 - DAY_F1_MARGIN - smooth_f1(p, day, th))
            utility = (
                smooth_f1(p, night, th)
                - DAY_F1_PENALTY * day_excess
                - ECE_PENALTY * ece_excess
                - 0.02 * abs(th - 0.5)
            )
            if utility > best_utility + 1e-9:
                best_utility = utility
                best = {"w": head.w, "b": head.b, "threshold": float(th)}
    return best
