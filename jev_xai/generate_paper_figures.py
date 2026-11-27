"""Generate dedicated publication figures for the Planted Benchmark and Multi-Model Reliability."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
FIG_DIR = PAPER / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_planted_benchmark() -> None:
    fo_paths = sorted((ROOT / "results" / "planted-v2").glob("*/first_order.parquet"))
    int_paths = sorted((ROOT / "results" / "planted-v2").glob("*/interactions.parquet"))
    if not fo_paths or not int_paths:
        print("planted-v2 parquet files not found")
        return
    # Pool open-weight System 1 models cleanly (excluding System 2 control reported separately)
    df = pd.concat([pd.read_parquet(p) for p in fo_paths if "qwen3.5" not in p.parent.name], ignore_index=True)
    df_int = pd.concat([pd.read_parquet(p) for p in int_paths if "qwen3.5" not in p.parent.name], ignore_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 4.5), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left panel: First-order Prec@g across all 6 regimes
    regimes = ["single", "case_variant", "or2", "or3", "and2", "distractor"]
    regime_labels = ["Single\n($g{=}1$)", "Case Var.\n($g{=}1$)", "Dual OR\n($g{=}2$)", "Multi OR\n($g{=}3$)", "Dual AND\n($g{=}2$)", "Distractor\n($g{=}1$)"]
    methods = ["loo", "lime", "kernelshap", "logit_kernelshap", "random"]
    method_labels = ["LOO", "LIME", "KernelSHAP", "S1-SHAP (logit)", "Random"]
    colors = ["#7f7f7f", "#2ca02c", "#1f77b4", "#d62728", "#c7c7c7"]

    agg = df.groupby(["regime", "method"])["prec_at_g"].mean()
    x = np.arange(len(regimes))
    width = 0.16
    for idx, (m, lbl, col) in enumerate(zip(methods, method_labels, colors)):
        vals = [float(agg.loc[(reg, m)]) if (reg, m) in agg.index else 0.0 for reg in regimes]
        offset = (idx - 2) * width
        bars = ax1.bar(x + offset, vals, width, label=lbl, color=col, edgecolor="black", linewidth=0.65)
        if m == "logit_kernelshap":
            for b, v, reg in zip(bars, vals, regimes):
                if reg in ("or2", "or3", "distractor"):
                    ax1.annotate(
                        f"{v:.2f}",
                        xy=(b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#9e1212",
                    )

    ax1.set_title("First-Order Trigger Recovery Across All Six Regimes (Prec@$g$)", fontsize=11, fontweight="bold", pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regime_labels, fontsize=8.8)
    ax1.set_ylabel("Trigger Precision@$g$ ($\\uparrow$)", fontsize=10)
    ax1.set_ylim(0, 1.15)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=True, ncol=5)

    # Right panel: Pairwise Boolean Gate Recovery (Prob. Space vs. Log-Odds S1-SHAP)
    agg_int = df_int.groupby(["regime", "space", "estimator"])["gate_recovered"].mean()
    pairs = [("or2", "sii"), ("or2", "archdetect"), ("or3", "sii"), ("or3", "archdetect"), ("and2", "sii")]
    pair_labels = ["Dual OR\n(SII)", "Dual OR\n(ArchDet.)", "Multi OR\n(SII)", "Multi OR\n(ArchDet.)", "Dual AND\n(SII)"]
    x2 = np.arange(len(pairs))
    w2 = 0.34
    prob_vals = [float(agg_int.loc[(reg, "prob", est)]) for reg, est in pairs]
    logit_vals = [float(agg_int.loc[(reg, "logit", est)]) for reg, est in pairs]

    b_prob = ax2.bar(x2 - w2 / 2, prob_vals, w2, label="Prob. Space (KernelSHAP)", color="#1f77b4", edgecolor="black", linewidth=0.75)
    b_log = ax2.bar(x2 + w2 / 2, logit_vals, w2, label="Log-Odds Space (S1-SHAP)", color="#d62728", edgecolor="black", linewidth=0.75)
    for b, v in zip(b_prob, prob_vals):
        ax2.annotate(f"{v*100:.0f}%", xy=(b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=7.3)
    for b, v in zip(b_log, logit_vals):
        ax2.annotate(f"{v*100:.0f}%", xy=(b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#9e1212")

    ax2.set_title("Pairwise Boolean Logic-Gate Recovery", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(pair_labels, fontsize=8.5)
    ax2.set_ylabel("Full Gate Recovery Rate ($\\uparrow$)", fontsize=10)
    ax2.set_ylim(0, 1.15)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(fontsize=8.3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=True, ncol=2)

    fig.tight_layout()
    out_path = FIG_DIR / "planted_benchmark_regimes.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_multimodel_calibration() -> None:
    """2x2 small-multiples calibration plot (e-SNLI vs HANS, split into <=4B/non-Qwen and 9B-27B/Gemma)
    to avoid visual clutter from overlaying 11+ curves on a single axis."""
    exp_dir = ROOT / "results" / "expanded-900"

    panel_groups = [
        (
            "S1 ($\\leq$4B) vs. Qwen3.5-4B S2",
            [
                ("laya:latest", "Laya-421M (MBERT S1)", exp_dir / "laya-latest" / "predictions.parquet", "#e377c2", "-"),
                ("tev1:0.8b", "Tev1-0.8B (Qwen S1)", exp_dir / "tev1-0.8b" / "predictions.parquet", "#ff7f0e", "-"),
                ("d1:3b-q8_0", "d1-3B (LFM2.5 S1)", exp_dir / "d1-3b-q8_0" / "predictions.parquet", "#17becf", "-"),
                ("tev1:latest", "Tev1-4B (Qwen S1)", exp_dir / "tev1-latest" / "predictions.parquet", "#2ca02c", "-"),
                ("qwen3.5-4b-logprob", "Qwen3.5-4B (1-Tok S2)", exp_dir / "qwen3.5-4b-logprob" / "predictions.parquet", "#1f77b4", "--"),
                ("qwen3.5-4b-cot", "Qwen3.5-4B (CoT S2)", exp_dir / "qwen3.5-4b-cot" / "predictions.parquet", "#d62728", ":"),
            ],
        ),
        (
            "S1 (9B--27B) vs. Gemma4-8B S2",
            [
                ("nimble:latest", "Nimble-9B (Qwen S1)", exp_dir / "nimble-latest" / "predictions.parquet", "#1f77b4", "-"),
                ("clef-flash:latest", "Clef-Flash-9B (Clef S1)", exp_dir / "clef-flash-latest" / "predictions.parquet", "#9467bd", "-"),
                ("clef:27b", "Clef-27B (Clef S1)", exp_dir / "clef-27b" / "predictions.parquet", "#2ca02c", "-"),
                ("gemma4-logprob", "Gemma4-8B (1-Tok S2)", exp_dir / "gemma4-logprob" / "predictions.parquet", "#ff7f0e", "--"),
                ("gemma4-json", "Gemma4-8B (JSON S2)", exp_dir / "gemma4-json" / "predictions.parquet", "#d62728", "--"),
                ("gemma4-cot", "Gemma4-8B (CoT S2)", exp_dir / "gemma4-cot" / "predictions.parquet", "#8c564b", ":"),
            ],
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True, sharey=True)
    col_titles = ["In-Distribution: e-SNLI (Choice)", "Adversarial Shortcut Shift: HANS (Choice)"]

    for row_idx, (row_title, models) in enumerate(panel_groups):
        for col_idx, source in enumerate(["esnli", "hans"]):
            ax = axes[row_idx, col_idx]
            ax.plot([0, 1], [0, 1], "k:", alpha=0.55, linewidth=1.1, label="Perfect Calibration")
            for m_id, label, path, color, ls in models:
                if not path.exists():
                    continue
                df = pd.read_parquet(path)
                clean = df[(df["condition"] == "clean") & (df["head"] == "label") & (df["source"] == source)]
                if clean.empty:
                    continue
                conf = clean["conf"].to_numpy()
                corr = clean["correct"].to_numpy().astype(float)
                bins = np.linspace(0.0, 1.0, 9)
                bin_acc, bin_conf = [], []
                for b_idx in range(len(bins) - 1):
                    lo, hi = bins[b_idx], bins[b_idx + 1]
                    mask = (conf >= lo) & (conf < hi if b_idx < len(bins) - 2 else conf <= hi)
                    if mask.any():
                        bin_acc.append(corr[mask].mean())
                        bin_conf.append(conf[mask].mean())
                if bin_conf:
                    ax.plot(bin_conf, bin_acc, marker="o", linestyle=ls, label=label, color=color, linewidth=1.8, markersize=4.6)

            ax.set_xlim(0.32, 1.02)
            ax.set_ylim(0.0, 1.05)
            ax.grid(True, linestyle="--", alpha=0.45)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11.5, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(f"{row_title}\nEmpirical Accuracy", fontsize=9.3, fontweight="bold")
            if row_idx == 1:
                ax.set_xlabel("Mean Predicted Confidence", fontsize=10.2)
            if col_idx == 1:
                ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    out_path = FIG_DIR / "multimodel_calibration.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    plot_planted_benchmark()
    plot_multimodel_calibration()
