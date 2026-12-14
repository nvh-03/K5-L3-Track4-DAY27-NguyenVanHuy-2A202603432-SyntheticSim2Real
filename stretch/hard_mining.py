"""ST2 · Hard-mining 50 % và chọn ngẫu nhiên 50 % trên kho tổng hợp sạch, ở cùng ngân sách.

Chạy: python stretch/hard_mining.py
  ->  stretch/results/st2_hard_mining.json, stretch/results/fig_st2_hard_mining.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ALPHAS, MAX_DAY_DROP, OUT, PACKS, clean_pool, load, mixing, select, sweep
from lib.io import write_json
from lib.model import train_detector_head
from starter.label_trust import filter_label_trust

N_RANDOM = 30  # một lần bốc ngẫu nhiên có thể may rủi, nên so với cả phân phối
METRICS = ("night_rain_recall", "night_rain_f1", "day_clear_recall", "day_clear_f1")
HARD, RANDOM = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


def hard_half(p_v1: np.ndarray) -> np.ndarray:
    """Chỉ số của 50 % mẫu gần biên quyết định của v1 nhất (|p - 0.5| nhỏ nhất)."""
    return np.argsort(np.abs(p_v1 - 0.5), kind="stable")[: len(p_v1) // 2]


def explain_dropped_half(d: dict, X: np.ndarray, y: np.ndarray, p_v1: np.ndarray, hard: np.ndarray, alpha: float) -> dict:
    """Thêm lại từng phần của nửa bị bỏ vào nhóm mẫu khó, xem phần nào tác động tới đêm mưa và ban ngày."""
    dropped = np.setdiff1d(np.arange(len(y)), hard)
    wrong = (p_v1[dropped] >= 0.5) != y[dropped]
    v1 = train_detector_head(d["X_tr"], d["y_tr"])
    day = slice(0, 10)  # kênh mang tín hiệu ban ngày (W_DAY trong data/generate.py)
    out = {}
    for name, idx in (
        ("hard", hard),
        ("hard_plus_confident_wrong", np.concatenate([hard, dropped[wrong]])),
        ("hard_plus_confident_right", np.concatenate([hard, dropped[~wrong]])),
    ):
        head = train_detector_head(*mixing.make_same_budget_mix(d["X_tr"], d["y_tr"], X[idx], y[idx], alpha))
        row = next(r for r in sweep(d, X[idx], y[idx]) if r["alpha"] == alpha)
        out[name] = {
            "n": len(idx), "alpha": alpha, "day_clear_f1": row["day_clear_f1"],
            "night_rain_recall": row["night_rain_recall"],
            "day_weight_norm_vs_v1": float(np.linalg.norm(head.w[day]) / np.linalg.norm(v1.w[day])),
        }
    return out


def run_pack(name: str) -> dict:
    d = load(name)
    trust, _ = filter_label_trust(d["gen"])
    X, y = clean_pool(d, trust)
    p_v1 = train_detector_head(d["X_tr"], d["y_tr"]).predict_proba(X)
    hard = hard_half(p_v1)

    hard_rows = sweep(d, X[hard], y[hard])
    random_runs = []
    for seed in range(N_RANDOM):
        idx = np.random.default_rng(seed).choice(len(y), size=len(hard), replace=False)
        random_runs.append(sweep(d, X[idx], y[idx]))
    curves = {m: np.array([[r[m] for r in run] for run in random_runs]) for m in METRICS}
    picks = [select(run) for run in random_runs]
    return {
        "pool_size": len(y),
        "selected_size": len(hard),
        "hard_positive_ratio": float(np.mean(y[hard])),
        "v1_accuracy_on_hard": float(np.mean((p_v1[hard] >= 0.5) == y[hard])),
        "v1_accuracy_on_pool": float(np.mean((p_v1 >= 0.5) == y)),
        "hard": hard_rows,
        "random_mean": [{"alpha": a, **{m: curves[m][:, i].mean() for m in METRICS}} for i, a in enumerate(ALPHAS)],
        "random_min": [{"alpha": a, **{m: curves[m][:, i].min() for m in METRICS}} for i, a in enumerate(ALPHAS)],
        "random_max": [{"alpha": a, **{m: curves[m][:, i].max() for m in METRICS}} for i, a in enumerate(ALPHAS)],
        "full_pool": sweep(d, X, y),
        "explain_dropped_half": [explain_dropped_half(d, X, y, p_v1, hard, a) for a in (0.10, 0.45)],
        "selected_hard": select(hard_rows),
        "selected_full_pool": select(sweep(d, X, y)),
        "selected_random_mean": {m: float(np.mean([p[m] for p in picks])) for m in METRICS},
        "selected_random_alphas": {str(a): sum(p["alpha"] == a for p in picks) for a in ALPHAS},
    }


def plot(res: dict, path) -> None:
    x = np.array(ALPHAS) * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor="#ffffff")
    for ax, metric, title in (
        (axes[0], "night_rain_recall", "Recall đêm mưa (%)"),
        (axes[1], "day_clear_f1", "F1 ban ngày (%)"),
    ):
        get = lambda key: np.array([r[metric] for r in res[key]]) * 100  # noqa: E731
        ax.fill_between(x, get("random_min"), get("random_max"), color=RANDOM, alpha=0.18, linewidth=0,
                        label=f"Ngẫu nhiên: nhỏ nhất–lớn nhất ({N_RANDOM} lần)")
        ax.plot(x, get("random_mean"), color=RANDOM, lw=2, marker="s", ms=7, mec="#ffffff", label="Ngẫu nhiên 50 %: trung bình")
        ax.plot(x, get("hard"), color=HARD, lw=2, marker="o", ms=8, mec="#ffffff", label="Hard-mining 50 %")
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.set_xlabel("Tỷ lệ dữ liệu tổng hợp α (%)", color=INK_2)
        ax.set_xticks(x)
        ax.tick_params(colors=INK_2, length=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    floor = (res["hard"][0]["day_clear_f1"] - MAX_DAY_DROP) * 100
    axes[1].axhline(floor, color=INK_2, lw=1, ls="--")
    axes[1].text(x[-1], floor + 0.3, f"mức tối thiểu {floor:.1f} %", ha="right", color=INK_2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=3, frameon=False, labelcolor=INK_2)
    fig.suptitle("ST2 · Hard-mining giữ F1 ban ngày tốt hơn nhưng cứu đêm mưa chậm hơn ở α = 10 %",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.98))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    result = {name: run_pack(name) for name in PACKS}
    OUT.mkdir(exist_ok=True)
    write_json(OUT / "st2_hard_mining.json", result)
    plot(result["MSHV"], OUT / "fig_st2_hard_mining.png")
    for name, r in result.items():
        print(f"{name}: kho {r['pool_size']} -> {r['selected_size']} mẫu; v1 đúng {r['v1_accuracy_on_hard']:.1%} "
              f"trên mẫu khó, {r['v1_accuracy_on_pool']:.1%} trên cả kho")
        for h, m, lo, hi in zip(r["hard"], r["random_mean"], r["random_min"], r["random_max"]):
            print(f"  α={h['alpha']:.2f}  NR recall khó {h['night_rain_recall']:.3f} / ngẫu nhiên {m['night_rain_recall']:.3f}"
                  f" [{lo['night_rain_recall']:.3f}, {hi['night_rain_recall']:.3f}]"
                  f"  DC F1 khó {h['day_clear_f1']:.3f} / ngẫu nhiên {m['day_clear_f1']:.3f}"
                  f" [{lo['day_clear_f1']:.3f}, {hi['day_clear_f1']:.3f}]")
        for k in ("selected_hard", "selected_full_pool", "selected_random_mean"):
            s = r[k]
            print(f"  {k}: α*={s.get('alpha', '-')}  NR recall {s['night_rain_recall']:.3f}  DC F1 {s['day_clear_f1']:.3f}")
        for block in r["explain_dropped_half"]:
            for k, e in block.items():
                print(f"  α={e['alpha']} {k} ({e['n']} mẫu): NR recall {e['night_rain_recall']:.3f}, "
                      f"DC F1 {e['day_clear_f1']:.3f}, trọng số ban ngày so với v1 {e['day_weight_norm_vs_v1']:.2f}")
        print("  số lần ngẫu nhiên chọn α*:", {a: n for a, n in r["selected_random_alphas"].items() if n})


if __name__ == "__main__":
    main()
