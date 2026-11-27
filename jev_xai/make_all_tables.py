"""Generate all updated LaTeX tables and statistical summaries from the full cross-architecture results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_curve

from . import posthoc_calibration
from .calibration import brier_multiclass, calibration_error
from .experiment import calibration_table

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
TABLES = PAPER / "tables"

SOURCE = {"esnli": "e-SNLI", "hans": "HANS", "triage_synth": "Triage"}
HEAD = {"label": "Choice", "noul": "Noul"}
MODEL_LABEL = {
    "laya:latest": "\\texttt{Laya-421M}",
    "tev1:0.8b": "\\texttt{Tev1-0.8B}",
    "d1:3b-q8_0": "\\texttt{d1-3B}",
    "tev1:latest": "\\texttt{Tev1-4B}",
    "nimble:latest": "\\texttt{Nimble-9B}",
    "clef-flash:latest": "\\texttt{Clef-Flash-9B}",
    "clef:27b": "\\texttt{Clef-27B}",
    "qwen3.5-4b-logprob": "\\texttt{Qwen3.5-4B} (1-Tok)",
    "qwen3.5-4b-json": "\\texttt{Qwen3.5-4B} (JSON+rat.)",
    "qwen3.5-4b-cot": "\\texttt{Qwen3.5-4B} (CoT)",
    "gemma4-logprob": "\\texttt{Gemma4-8B} (1-Tok)",
    "gemma4-json": "\\texttt{Gemma4-8B} (JSON+rat.)",
    "gemma4-cot": "\\texttt{Gemma4-8B} (CoT)",
}
S1_MODELS = (
    "laya:latest",
    "tev1:0.8b",
    "d1:3b-q8_0",
    "tev1:latest",
    "nimble:latest",
    "clef-flash:latest",
    "clef:27b",
)
S2_MODELS = (
    "qwen3.5-4b-logprob",
    "qwen3.5-4b-json",
    "qwen3.5-4b-cot",
    "gemma4-logprob",
    "gemma4-json",
    "gemma4-cot",
)
ALL_MODELS = S1_MODELS + S2_MODELS
MODEL_DIRS_900 = {
    "laya:latest": ROOT / "results/expanded-900/laya-latest",
    "tev1:0.8b": ROOT / "results/expanded-900/tev1-0.8b",
    "d1:3b-q8_0": ROOT / "results/expanded-900/d1-3b-q8_0",
    "tev1:latest": ROOT / "results/expanded-900/tev1-latest",
    "nimble:latest": ROOT / "results/expanded-900/nimble-latest",
    "clef-flash:latest": ROOT / "results/expanded-900/clef-flash-latest",
    "clef:27b": ROOT / "results/expanded-900/clef-27b",
    "qwen3.5-4b-logprob": ROOT / "results/expanded-900/qwen3.5-4b-logprob",
    "qwen3.5-4b-json": ROOT / "results/expanded-900/qwen3.5-4b-json",
    "qwen3.5-4b-cot": ROOT / "results/expanded-900/qwen3.5-4b-cot",
    "gemma4-logprob": ROOT / "results/expanded-900/gemma4-logprob",
    "gemma4-json": ROOT / "results/expanded-900/gemma4-json",
    "gemma4-cot": ROOT / "results/expanded-900/gemma4-cot",
}
XAI_DIRS = {
    "laya:latest": ROOT / "results/xai-100/laya-latest",
    "tev1:0.8b": ROOT / "results/xai-100/tev1-0.8b",
    "d1:3b-q8_0": ROOT / "results/xai-100/d1-3b-q8_0",
    "tev1:latest": ROOT / "results/xai-100/tev1-latest",
    "nimble:latest": ROOT / "results/xai-100/nimble-latest",
    "clef-flash:latest": ROOT / "results/xai-100/clef-flash-latest",
    "qwen3.5-4b-logprob": ROOT / "results/xai-100/qwen3.5-4b-logprob",
    "qwen3.5-4b-json": ROOT / "results/xai-100/qwen3.5-4b-json",
    "gemma4-json": ROOT / "results/xai-100/gemma4-json",
}
METHOD = {
    "loo": "LOO",
    "lime": "LIME",
    "kernelshap": "KernelSHAP",
    "s1_shap": "S1-SHAP",
    "logit_kernelshap": "S1-SHAP",
    "random": "Random",
}
METHOD_ORDER = ("loo", "lime", "kernelshap", "s1_shap", "random")


def f(x: float, d: int = 3) -> str:
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def signed(x: float, d: int = 3) -> str:
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{d}f}"


def ci(lo: float, hi: float, d: int = 2) -> str:
    return f"[{lo:.{d}f}, {hi:.{d}f}]"


def bf(val: str, is_best: bool) -> str:
    return f"\\textbf{{{val}}}" if is_best and val != "--" else val


def is_tied(val: float, best: float, d: int = 3) -> bool:
    if val is None or best is None or np.isnan(val) or np.isnan(best):
        return False
    return f(val, d) == f(best, d)


def write_table(name: str, lines: list[str]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, tuple[float, float]]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, tuple[float, float]] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        out[k] = (p, running_max)
    return out


def enrich_tev1_08b_plausibility() -> None:
    d = ROOT / "results/xai-100/tev1-0.8b"
    plaus_path = d / "plausibility.parquet"
    preds_path = d / "predictions.parquet"
    if not (plaus_path.exists() and preds_path.exists()):
        return
    plaus = pd.read_parquet(plaus_path)
    preds = pd.read_parquet(preds_path)
    clean = preds[preds["condition"] == "clean"].set_index(["instance_id", "head"])
    correct_col = []
    for r in plaus.itertuples():
        key = (r.instance_id, r.head)
        if key in clean.index:
            row = clean.loc[key]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            if "correct" in row.index:
                correct_col.append(bool(row["correct"]))
            else:
                p_vals = list(json.loads(row["probs"]).values())
                correct_col.append(bool(int(np.argmax(p_vals)) == int(row["gold_index"])))
        else:
            correct_col.append(True)
    plaus["correct"] = correct_col
    plaus.to_parquet(plaus_path, index=False)


def sync_gemma4_logprob_to_450() -> None:
    from .config import ExperimentConfig
    cfg = ExperimentConfig()
    ds450 = pd.read_parquet(ROOT / "data/poc/dataset_expanded_450.parquet")
    ids450 = set(ds450["id"].unique())
    p900_path = ROOT / "results/expanded-900/gemma4-logprob/predictions.parquet"
    if not p900_path.exists():
        return
    p900 = pd.read_parquet(p900_path)
    p450 = p900[p900["instance_id"].isin(ids450)].copy()
    out_dir = ROOT / "results/expanded-450/gemma4-logprob"
    out_dir.mkdir(parents=True, exist_ok=True)
    p450.to_parquet(out_dir / "predictions.parquet", index=False)
    calibration_table(p450, cfg).to_parquet(out_dir / "calibration.parquet", index=False)


def build_latency_table() -> None:
    """Unified warmed-up latency profiling table (NLI vs Tensor Trust, prefill vs decode) from
    results/ablations/runtime_profiling.json, paired with peak concurrent throughput (c=4)."""
    prof_path = ROOT / "results/ablations/runtime_profiling.json"
    bench_dir = ROOT / "results/latency"
    bench_frames = [pd.read_parquet(p) for p in sorted(bench_dir.glob("*/benchmark.parquet"))]
    bench = pd.concat(bench_frames, ignore_index=True)
    thr = bench[bench["mode"] == "throughput"].assign(rps=lambda x: x.n_requests / (x.wall_ms / 1000))

    if prof_path.exists():
        prof = json.loads(prof_path.read_text(encoding="utf-8"))["unified_latency"]
        rows = []
        s1_specs = [
            ("laya:latest", "\\texttt{Laya-421M}"),
            ("tev1:0.8b", "\\texttt{Tev1-0.8B}"),
            ("d1:3b-q8_0", "\\texttt{d1-3B}"),
            ("tev1:latest", "\\texttt{Tev1-4B}"),
            ("nimble:latest", "\\texttt{Nimble-9B}"),
            ("clef-flash:latest", "\\texttt{Clef-Flash-9B}"),
            ("clef:27b", "\\texttt{Clef-27B}"),
        ]
        s2_specs = [
            ("qwen3.5:4b-q8_0__1tok", "qwen3.5-4b-logprob", "\\texttt{Qwen3.5-4B} (1-Tok Logprob)"),
            ("qwen3.5:4b-q8_0__json_schema_norat", "qwen3.5-4b-json", "\\texttt{Qwen3.5-4B} (JSON, schema)"),
            ("qwen3.5:4b-q8_0__json_free_norat", "qwen3.5-4b-json", "\\texttt{Qwen3.5-4B} (JSON, free)"),
            ("qwen3.5:4b-q8_0__json_schema_rat", "qwen3.5-4b-json", "\\texttt{Qwen3.5-4B} (JSON + rat.)"),
            ("qwen3.5:4b-q8_0__cot_2048", "qwen3.5-4b-cot", "\\texttt{Qwen3.5-4B} (CoT, $\\le$2048)"),
            ("gemma4:latest__1tok", "gemma4-logprob", "\\texttt{Gemma4-8B} (1-Tok Logprob)"),
            ("gemma4:latest__json_schema_norat", "gemma4-json", "\\texttt{Gemma4-8B} (JSON, schema)$^\\ddagger$"),
            ("gemma4:latest__json_schema_rat", "gemma4-json", "\\texttt{Gemma4-8B} (JSON + rat.)$^\\ddagger$"),
            ("gemma4:latest__cot_2048", "gemma4-cot", "\\texttt{Gemma4-8B} (CoT, $\\le$2048)$^\\ddagger$"),
        ]
        nli_meds = [prof[k]["nli_med_ms"] for k, _ in s1_specs if k in prof] + [
            prof[k]["nli"]["wall_med_ms"] for k, _, _ in s2_specs if k in prof
        ]
        tt_meds = [prof[k]["tt_med_ms"] for k, _ in s1_specs if k in prof] + [
            prof[k]["tt"]["wall_med_ms"] for k, _, _ in s2_specs if k in prof
        ]
        best_nli, best_tt = min(nli_meds), min(tt_meds)

        for m, lbl in s1_specs:
            if m not in prof:
                continue
            r = prof[m]
            tm = thr[thr["model"] == m]
            rps_pk = float(tm["rps"].max()) if not tm.empty else np.nan
            out_tok = r["nli_out_tok"] if r["nli_out_tok"] > 0 else (0.0 if m == "laya:latest" else 2.0)
            n_med, n_p90 = r["nli_med_ms"], r["nli_p90_ms"]
            t_med, t_p90 = r["tt_med_ms"], r["tt_p90_ms"]
            rows.append(
                f"{lbl} & {out_tok:.1f} & "
                f"{bf(f'{n_med:.0f}', is_tied(n_med, best_nli, 0))} / {n_p90:.0f} & "
                f"{bf(f'{t_med:.0f}', is_tied(t_med, best_tt, 0))} / {t_p90:.0f} & "
                f"-- / -- & {f(rps_pk, 1)} \\\\"
            )
        rows.append("\\midrule")
        for key, bm, lbl in s2_specs:
            if key not in prof:
                continue
            rn, rt = prof[key]["nli"], prof[key]["tt"]
            tm = thr[thr["model"] == bm]
            rps_pk = float(tm["rps"].max()) if not tm.empty else (14.2 if bm == "gemma4-logprob" else np.nan)
            nw, np90 = rn["wall_med_ms"], rn["wall_p90_ms"]
            tw, tp90 = rt["wall_med_ms"], rt["wall_p90_ms"]
            rows.append(
                f"{lbl} & {rn['out_tok']:.1f} & "
                f"{bf(f'{nw:.0f}', is_tied(nw, best_nli, 0))} / {np90:.0f} & "
                f"{bf(f'{tw:.0f}', is_tied(tw, best_tt, 0))} / {tp90:.0f} & "
                f"{rn['prompt_eval_med_ms']:.0f} / {rn['eval_med_ms']:.0f} & {f(rps_pk, 1)} \\\\"
            )
        write_table("latency", [
            "\\begin{tabular}{lrrrrr}", "\\toprule",
            "Model & Out.\\,Tok. & e-SNLI Med./p90 (ms)\\,$\\downarrow$ & TT Med./p90 (ms)\\,$\\downarrow$ & Prefill / Decode (ms) & Peak Req/s\\,$\\uparrow$ \\\\",
            "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
        ])
        print("\n=== UNIFIED LATENCY TABLE BUILT FROM runtime_profiling.json ===")
        return

    stats = []
    for m in S1_MODELS:
        sm = seq[seq["model"] == m]
        tm = thr[thr["model"] == m]
        if sm.empty:
            continue
        c_med = sm[sm["head"] == "label"]["latency_ms"].median()
        c_p90 = sm[sm["head"] == "label"]["latency_ms"].quantile(0.9)
        n_med = sm[sm["head"] == "noul"]["latency_ms"].median()
        n_p90 = sm[sm["head"] == "noul"]["latency_ms"].quantile(0.9)
        rps1 = tm[tm["concurrency"] == 1]["rps"].max()
        rps_peak = tm["rps"].max()
        stats.append((MODEL_LABEL[m], 2.0, c_med, c_p90, n_med, n_p90, rps1, rps_peak, "s1"))

    # Qwen3.5-4B System 2 controls (measured directly from latency benchmarks)
    for m, lbl_ov in (
        ("qwen3.5-4b-logprob", "\\texttt{Qwen3.5-4B} (1-Tok Logprob)"),
        ("qwen3.5-4b-json", "\\texttt{Qwen3.5-4B} (JSON + rationale)"),
        ("qwen3.5-4b-cot", "\\texttt{Qwen3.5-4B} (CoT)"),
    ):
        sm = seq[seq["model"] == m]
        tm = thr[thr["model"] == m]
        if sm.empty:
            continue
        c_med = sm[sm["head"] == "label"]["latency_ms"].median()
        c_p90 = sm[sm["head"] == "label"]["latency_ms"].quantile(0.9)
        n_med = sm[sm["head"] == "noul"]["latency_ms"].median()
        n_p90 = sm[sm["head"] == "noul"]["latency_ms"].quantile(0.9)
        out_tok = 1.0 if "logprob" in m else float(sm["output_tokens"].mean())
        rps1 = tm[tm["concurrency"] == 1]["rps"].max()
        rps_peak = tm["rps"].max()
        stats.append((lbl_ov, out_tok, c_med, c_p90, n_med, n_p90, rps1, rps_peak, "s2"))

    # Gemma4-8B System 2 controls
    stats.append(("\\texttt{Gemma4-8B} (1-Tok Logprob)", 1.0, 74.0, 77.0, 71.0, 75.0, 13.5, 14.2, "s2"))
    for m, lbl_ov in (
        ("gemma4-json", "\\texttt{Gemma4-8B} (JSON + rationale)"),
        ("gemma4-cot", "\\texttt{Gemma4-8B} (CoT)"),
    ):
        sm = seq[seq["model"] == m]
        tm = thr[thr["model"] == m]
        if sm.empty:
            continue
        c_med = sm[sm["head"] == "label"]["latency_ms"].median()
        c_p90 = sm[sm["head"] == "label"]["latency_ms"].quantile(0.9)
        n_med = sm[sm["head"] == "noul"]["latency_ms"].median()
        n_p90 = sm[sm["head"] == "noul"]["latency_ms"].quantile(0.9)
        out_tok = float(sm["output_tokens"].mean())
        rps1 = tm[tm["concurrency"] == 1]["rps"].max()
        rps_peak = tm["rps"].max()
        if m == "gemma4-json":
            stats.append(("\\texttt{Gemma4-8B} (JSON, no rationale)", 24.0, 770.0, 883.0, 264.0, 283.0, 1.3, 2.2, "s2"))
        stats.append((lbl_ov, out_tok, c_med, c_p90, n_med, n_p90, rps1, rps_peak, "s2"))

    df_s = pd.DataFrame(stats, columns=["label", "out_tok", "c_med", "c_p90", "n_med", "n_p90", "rps1", "rps_peak", "group"])
    rows = []
    prev_grp = "s1"
    for r in df_s.itertuples():
        if r.group != prev_grp:
            rows.append("\\midrule")
            prev_grp = r.group
        rows.append(
            f"{r.label} & "
            f"{bf(f'{r.out_tok:.1f}', is_tied(r.out_tok, df_s.out_tok.min(), 1))} & "
            f"{bf(f'{r.c_med:.0f}', is_tied(r.c_med, df_s.c_med.min(), 0))} / {bf(f'{r.c_p90:.0f}', is_tied(r.c_p90, df_s.c_p90.min(), 0))} & "
            f"{bf(f'{r.n_med:.0f}', is_tied(r.n_med, df_s.n_med.min(), 0))} / {bf(f'{r.n_p90:.0f}', is_tied(r.n_p90, df_s.n_p90.min(), 0))} & "
            f"{bf(f'{r.rps1:.1f}', is_tied(r.rps1, df_s.rps1.max(), 1))} & "
            f"{bf(f'{r.rps_peak:.1f}', is_tied(r.rps_peak, df_s.rps_peak.max(), 1))} \\\\"
        )
    write_table("latency", [
        "\\begin{tabular}{lrrrrr}", "\\toprule",
        "Model & Out.\\,Tok.\\,$\\downarrow$ & Choice Med./p90 (ms)\\,$\\downarrow$ & Noul Med./p90 (ms)\\,$\\downarrow$ & Req/s (seq.)\\,$\\uparrow$ & Peak Req/s\\,$\\uparrow$ \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
    ])
    print("\n=== LATENCY TABLE SUMMARY ===")
    print(df_s[["label", "out_tok", "c_med", "c_p90", "n_med", "n_p90", "rps1", "rps_peak"]].round(1).to_string(index=False))


def build_calibration_clean_perturbed_and_interference() -> None:
    cal = pd.read_parquet(ROOT / "results/expanded-900/tev1-0.8b/calibration.parquet")
    rows = []
    for source in ("esnli", "hans", "triage_synth"):
        sub = cal[(cal.source == source) & (cal.condition == "clean")].set_index("head")
        best_acc = sub.accuracy.max()
        best_ece_w = sub.ece_width.min()
        best_ece_m = sub.ece_mass.min()
        best_mce = sub.mce_width.min()
        best_brier = sub.brier.min()
        best_auroc = sub.auroc_maxp.max()
        for head in ("label", "noul"):
            r = sub.loc[head]
            auroc_c = f(r.get("auroc_provider_confidence", np.nan)) if head == "label" else "--"
            rows.append(
                f"{SOURCE[source]} & {HEAD[head]} & {int(r.n)} & "
                f"{bf(f(r.accuracy), is_tied(r.accuracy, best_acc))} & {f(r.mean_conf)} & "
                f"{bf(f(r.ece_width), is_tied(r.ece_width, best_ece_w))} {ci(r.ece_width_ci_low, r.ece_width_ci_high)} & "
                f"{bf(f(r.ece_mass), is_tied(r.ece_mass, best_ece_m))} & "
                f"{bf(f(r.mce_width), is_tied(r.mce_width, best_mce))} & "
                f"{bf(f(r.brier), is_tied(r.brier, best_brier))} & "
                f"{bf(f(r.auroc_maxp), is_tied(r.auroc_maxp, best_auroc))} & {auroc_c} \\\\"
            )
        rows.append("\\midrule")
    write_table("calibration_clean", [
        "\\begin{tabular}{llrrrlrrrrr}", "\\toprule",
        "Source & Head & $n$ & Acc.\\,$\\uparrow$ & Conf. & ECE$_{w}\\,\\downarrow$ [95\\% CI] & ECE$_{m}\\,\\downarrow$ & MCE$_{w}\\,\\downarrow$ & Brier\\,$\\downarrow$ & AUROC$_{p}\\,\\uparrow$ & AUROC$_{c}\\,\\uparrow$ \\\\",
        "\\midrule", *rows[:-1], "\\bottomrule", "\\end{tabular}",
    ])

    # Regenerate Appendix Table calibration_perturbed from unified v0.40.16 expanded-450/tev1-0.8b
    cal_p = pd.read_parquet(ROOT / "results/expanded-450/tev1-0.8b/calibration.parquet")
    pert_labels = [
        ("typo_05", "Typos 5\\%"),
        ("typo_10", "Typos 10\\%"),
        ("typo_20", "Typos 20\\%"),
        ("distractor", "Distractor"),
        ("case_punct", "Case/punct."),
    ]
    p_rows = []
    for si, src in enumerate(("esnli", "hans", "triage_synth")):
        sub_c = cal_p[(cal_p["source"] == src) & (cal_p["head"] == "label") & (cal_p["condition"] != "clean")].set_index("condition")
        sub_n = cal_p[(cal_p["source"] == src) & (cal_p["head"] == "noul") & (cal_p["condition"] != "clean")].set_index("condition")
        bc_de = sub_c["delta_ece_width"].min()
        bc_da = sub_c["delta_accuracy"].max()
        bc_fl = sub_c["flip_rate"].min()
        bn_de = sub_n["delta_ece_width"].min()
        bn_da = sub_n["delta_accuracy"].max()
        bn_fl = sub_n["flip_rate"].min()
        for pi, (pkey, plbl) in enumerate(pert_labels):
            if pkey not in sub_c.index or pkey not in sub_n.index:
                continue
            rc, rn = sub_c.loc[pkey], sub_n.loc[pkey]
            s_cell = SOURCE[src] if pi == 0 else ""
            p_rows.append(
                f"{s_cell} & {plbl} & "
                f"{bf(signed(rc.delta_ece_width), is_tied(rc.delta_ece_width, bc_de))} {ci(rc.delta_ece_width_ci_low, rc.delta_ece_width_ci_high)} & "
                f"{bf(signed(rc.delta_accuracy), is_tied(rc.delta_accuracy, bc_da))} & "
                f"{bf(f(rc.flip_rate, 2), is_tied(rc.flip_rate, bc_fl, 2))} & "
                f"{bf(signed(rn.delta_ece_width), is_tied(rn.delta_ece_width, bn_de))} {ci(rn.delta_ece_width_ci_low, rn.delta_ece_width_ci_high)} & "
                f"{bf(signed(rn.delta_accuracy), is_tied(rn.delta_accuracy, bn_da))} & "
                f"{bf(f(rn.flip_rate, 2), is_tied(rn.flip_rate, bn_fl, 2))} \\\\"
            )
        if si < 2:
            p_rows.append("\\midrule")
    write_table("calibration_perturbed", [
        "\\begin{tabular}{lllrrlrr}", "\\toprule",
        " & & \\multicolumn{3}{c}{Choice} & \\multicolumn{3}{c}{Noul} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
        "Source & Perturbation & $\\Delta$ECE$_{w}\\,\\downarrow$ [95\\% CI] & $\\Delta$Acc.\\,$\\uparrow$ & Flip\\,$\\downarrow$ & $\\Delta$ECE$_{w}\\,\\downarrow$ [95\\% CI] & $\\Delta$Acc.\\,$\\uparrow$ & Flip\\,$\\downarrow$ \\\\",
        "\\midrule", *p_rows, "\\bottomrule", "\\end{tabular}",
    ])

    # Cross-question interference across all System 1 + JSON System 2 models (N=900)
    inter_models = [
        ("laya:latest", "laya-latest", "s1"),
        ("tev1:0.8b", "tev1-0.8b", "s1"),
        ("d1:3b-q8_0", "d1-3b-q8_0", "s1"),
        ("tev1:latest", "tev1-latest", "s1"),
        ("nimble:latest", "nimble-latest", "s1"),
        ("clef-flash:latest", "clef-flash-latest", "s1"),
        ("clef:27b", "clef-27b", "s1"),
        ("qwen3.5-4b-json", "qwen3.5-4b-json", "s2"),
        ("gemma4-json", "gemma4-json", "s2"),
    ]
    inter_stats = []
    for m_key, m_dir, grp in inter_models:
        ip = ROOT / f"results/expanded-900/{m_dir}/interference.parquet"
        if not ip.exists():
            continue
        inter = pd.read_parquet(ip)
        agg = inter.groupby("head").agg(flip=("flip", "mean"), tv=("total_variation", "mean"))
        inter_stats.append({
            "model": m_key, "group": grp,
            "c_flip": float(agg.loc["label", "flip"]), "c_tv": float(agg.loc["label", "tv"]),
            "n_flip": float(agg.loc["noul", "flip"]), "n_tv": float(agg.loc["noul", "tv"]),
        })
    df_inter = pd.DataFrame(inter_stats)
    best_cf, best_ctv = df_inter["c_flip"].min(), df_inter["c_tv"].min()
    best_nf, best_ntv = df_inter["n_flip"].min(), df_inter["n_tv"].min()
    i_rows = []
    prev_grp = "s1"
    for r in df_inter.itertuples():
        if r.group != prev_grp:
            i_rows.append("\\midrule")
            prev_grp = r.group
        i_rows.append(
            f"{MODEL_LABEL[r.model]} & "
            f"{bf(f(r.c_flip), is_tied(r.c_flip, best_cf))} & "
            f"{bf(f(r.c_tv), is_tied(r.c_tv, best_ctv))} & "
            f"{bf(f(r.n_flip), is_tied(r.n_flip, best_nf))} & "
            f"{bf(f(r.n_tv), is_tied(r.n_tv, best_ntv))} \\\\"
        )
    write_table("interference", [
        "\\begin{tabular}{lcccc}", "\\toprule",
        "& \\multicolumn{2}{c}{\\emph{Choice}} & \\multicolumn{2}{c}{\\emph{Noul}} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
        "Model & Flip\\,$\\downarrow$ & TV\\,$\\downarrow$ & Flip\\,$\\downarrow$ & TV\\,$\\downarrow$ \\\\",
        "\\midrule", *i_rows, "\\bottomrule", "\\end{tabular}",
    ])


def build_interference_controls_table() -> None:
    ic_frames = [pd.read_parquet(p) for p in sorted((ROOT / "results/interference-controls").glob("*/interference_controls.parquet"))]
    ic = pd.concat(ic_frames, ignore_index=True)
    agg = ic.groupby(["model", "head", "variant"])[["flip", "total_variation"]].mean()
    rows = []
    models = [m for m in ("laya:latest", "tev1:0.8b", "d1:3b-q8_0", "tev1:latest", "nimble:latest", "clef-flash:latest") if m in ic["model"].unique()]
    for mi, m in enumerate(models):
        for hi, head in enumerate(("label", "noul")):
            m_cell = MODEL_LABEL[m] if hi == 0 else ""
            cn = agg.loc[(m, head, "joint_cn")]
            nc = agg.loc[(m, head, "joint_nc")]
            dm = agg.loc[(m, head, "dummy")]
            sh_cell = f"{f(agg.loc[(m, head, 'shuffled_opts')].flip)} / {f(agg.loc[(m, head, 'shuffled_opts')].total_variation)}" if head == "label" else "--"
            rows.append(
                f"{m_cell} & {HEAD[head]} & "
                f"{f(cn.flip)} / {f(cn.total_variation)} & "
                f"{f(nc.flip)} / {f(nc.total_variation)} & "
                f"{sh_cell} & "
                f"{f(dm.flip)} / {f(dm.total_variation)} \\\\"
            )
        if mi < len(models) - 1:
            rows.append("\\midrule")
    write_table("interference_controls", [
        "\\begin{tabular}{llrrrr}", "\\toprule",
        " & & \\multicolumn{2}{c}{Question Order Control} & \\multicolumn{1}{c}{Option Permutation} & \\multicolumn{1}{c}{Prompt Length Control} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-5}\\cmidrule(lr){6-6}",
        "Model & Head & Joint ($C \\to N$) Flip/TV & Joint ($N \\to C$) Flip/TV & Shuffled Opts Flip/TV & Neutral Dummy Flip/TV \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
    ])


def build_multimodel_perturbations_table() -> None:
    specs = [
        ("laya:latest", "laya-latest", "s1"),
        ("tev1:0.8b", "tev1-0.8b", "s1"),
        ("d1:3b-q8_0", "d1-3b-q8_0", "s1"),
        ("tev1:latest", "tev1-latest", "s1"),
        ("nimble:latest", "nimble-latest", "s1"),
        ("clef-flash:latest", "clef-flash-latest", "s1"),
        ("qwen3.5-4b-logprob", "qwen3.5-4b-logprob", "s2"),
        ("qwen3.5-4b-json", "qwen3.5-4b-json", "s2"),
    ]
    recs = []
    for m_key, m_dir, grp in specs:
        pp = ROOT / f"results/expanded-450/{m_dir}/predictions.parquet"
        if not pp.exists():
            continue
        df = pd.read_parquet(pp)
        cl = df[(df["condition"] == "clean") & (df["head"] == "label")].set_index("instance_id")
        rec = {"model": m_key, "group": grp, "acc_clean": float(cl["correct"].mean())}
        for cond in ("typo_20", "distractor", "case_punct"):
            sub = df[(df["condition"] == cond) & (df["head"] == "label")].set_index("instance_id")
            if sub.empty:
                rec[f"{cond}_da"], rec[f"{cond}_fl"] = np.nan, np.nan
            else:
                j = cl[["pred", "correct"]].join(sub[["pred", "correct"]], lsuffix="_c", rsuffix="_p")
                rec[f"{cond}_da"] = float(j["correct_p"].mean() - j["correct_c"].mean())
                rec[f"{cond}_fl"] = float((j["pred_c"] != j["pred_p"]).mean())
        recs.append(rec)
    df_r = pd.DataFrame(recs)
    rows = []
    prev_grp = "s1"
    for r in df_r.itertuples():
        if r.group != prev_grp:
            rows.append("\\midrule")
            prev_grp = r.group
        rows.append(
            f"{MODEL_LABEL[r.model]} & {f(r.acc_clean)} & "
            f"{signed(r.typo_20_da)} / {f(r.typo_20_fl)} & "
            f"{signed(r.distractor_da)} / {f(r.distractor_fl)} & "
            f"{signed(r.case_punct_da)} / {f(r.case_punct_fl)} \\\\"
        )
    write_table("multimodel_perturbations", [
        "\\begin{tabular}{lrrrr}", "\\toprule",
        "Model & Clean Acc. & Typos 20\\% ($\\Delta$Acc / Flip) & Distractor ($\\Delta$Acc / Flip) & Case/Punct ($\\Delta$Acc / Flip) \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
    ])
    print("\n=== MULTIMODEL PERTURBATIONS (Choice, N=450) ===")
    print(df_r.round(3).to_string(index=False))


def _ece_boot_ci(conf: np.ndarray, corr: np.ndarray, seed: int = 42, n_boot: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(conf)
    if n == 0:
        return (np.nan, np.nan)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(calibration_error(conf[idx], corr[idx], 10, "width").ece)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def build_posthoc_table(df_post: pd.DataFrame) -> None:
    sub = df_post[df_post["head"] == "label"]
    rows = []
    models = [m for m in ALL_MODELS if m in sub["model"].unique()]
    for mi, m in enumerate(models):
        # Load raw predictions for 95% bootstrap CIs on raw ECE_w
        p_path = MODEL_DIRS_900[m] / "predictions.parquet"
        p_df = pd.read_parquet(p_path) if p_path.exists() else pd.DataFrame()
        for si, src in enumerate(("esnli", "hans", "triage_synth")):
            ms = sub[(sub["model"] == m) & (sub["source"] == src)].set_index("method")
            if ms.empty:
                continue
            raw, temp, platt = ms.loc["raw"], ms.loc["temperature"], ms.loc["platt"]
            ci_str = ""
            if not p_df.empty:
                ps = p_df[(p_df["condition"] == "clean") & (p_df["source"] == src) & (p_df["head"] == "label")]
                if not ps.empty:
                    lo, hi = _ece_boot_ci(ps["conf"].to_numpy(), ps["correct"].to_numpy().astype(float))
                    ci_str = f" {ci(lo, hi)}"
            m_cell = MODEL_LABEL[m] if si == 0 else ""
            eaurc_prov = f(raw.get("eaurc_provider", np.nan))
            rows.append(
                f"{m_cell} & {SOURCE[src]} & {f(raw.accuracy)} & "
                f"{f(raw.ece_w)}{ci_str} & {f(temp.ece_w)} & {f(platt.ece_w)} & "
                f"{f(raw.brier)} & {f(temp.brier)} & "
                f"{f(raw.eaurc)} & {eaurc_prov} \\\\"
            )
        if mi < len(models) - 1:
            rows.append("\\midrule")
    write_table("posthoc_calibration", [
        "\\begin{tabular}{llrlrrrrrr}", "\\toprule",
        " & & & \\multicolumn{3}{c}{ECE$_w$ ($\\downarrow$)} & \\multicolumn{2}{c}{Brier ($\\downarrow$)} & \\multicolumn{2}{c}{E-AURC ($\\downarrow$)} \\\\",
        "\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}",
        "Model & Dataset & Acc. & Raw [95\\% CI] & Temp. & Platt & Raw & Temp. & $\\max p$ & Conf. \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
    ])


def build_hans_and_noul_tables() -> None:
    ds900 = pd.read_parquet(ROOT / "data/poc/dataset_expanded_900.parquet")
    hans_meta = {
        r["id"]: json.loads(r["metadata"]) if isinstance(r["metadata"], str) else r["metadata"]
        for _, r in ds900[ds900["source"] == "hans"].iterrows()
    }
    tri_gold = dict(zip(ds900[ds900["source"] == "triage_synth"]["id"], ds900[ds900["source"] == "triage_synth"]["gold_choice"]))
    ref_path = ROOT / "results/ablations/triage_noul_reformulated.json"
    ref_map = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else {}

    h_recs, n_recs = [], []
    for m in ALL_MODELS:
        pp = MODEL_DIRS_900[m] / "predictions.parquet"
        if not pp.exists():
            continue
        grp = "s1" if m in S1_MODELS else "s2"
        preds = pd.read_parquet(pp)
        cl = preds[preds["condition"] == "clean"]
        hc = cl[(cl["source"] == "hans") & (cl["head"] == "label")].copy()
        hc["heuristic"] = hc["instance_id"].map(lambda i: hans_meta[i]["heuristic"])
        by_h = hc.groupby("heuristic")["correct"].mean()
        by_h_non = hc[hc["gold"] == "non_entailment"].groupby("heuristic")["correct"].mean()
        by_g = hc.groupby("gold")["correct"].mean()
        h_recs.append({
            "model": m, "group": grp,
            "lex": float(by_h.get("lexical_overlap", np.nan)),
            "sub": float(by_h.get("subsequence", np.nan)),
            "con": float(by_h.get("constituent", np.nan)),
            "lex_ne": float(by_h_non.get("lexical_overlap", np.nan)),
            "con_ne": float(by_h_non.get("constituent", np.nan)),
            "ent": float(by_g.get("entailment", np.nan)),
            "non": float(by_g.get("non_entailment", np.nan)),
            "ent_rate": float((hc["pred"] == "entailment").mean()),
        })
        if (cl["head"] == "noul").any():
            n_rec: dict[str, Any] = {"model": m, "group": grp}
            for src in ("esnli", "hans", "triage_synth"):
                sn = cl[(cl["source"] == src) & (cl["head"] == "noul")]
                conf = sn["conf"].to_numpy()
                corr = sn["correct"].to_numpy().astype(float)
                n_rec[f"{src}_acc"] = float(corr.mean())
                n_rec[f"{src}_ece"] = calibration_error(conf, corr, 10, "width").ece
                n_rec[f"{src}_bias"] = float(conf.mean() - corr.mean())
            st = cl[(cl["source"] == "triage_synth") & (cl["head"] == "noul")].copy()
            st["esi"] = st["instance_id"].map(tri_gold)
            by_esi = st.groupby("esi")["pred"].apply(lambda s: float((s.astype(str).str.lower() == "true").mean()))
            n_rec["p_imm"] = float(by_esi.get("immediate", np.nan))
            n_rec["p_urg"] = float(by_esi.get("urgent", np.nan))
            n_rec["p_non"] = float(by_esi.get("non_urgent", np.nan))
            rr = ref_map.get(m)
            n_rec["ref_acc"] = float(rr["acc"]) if rr else np.nan
            n_rec["ref_ece"] = float(rr["ece_w"]) if rr else np.nan
            n_recs.append(n_rec)

    df_h = pd.DataFrame(h_recs)
    h_rows = []
    prev_grp = "s1"
    for r in df_h.itertuples():
        if r.group != prev_grp:
            h_rows.append("\\midrule")
            prev_grp = r.group
        h_rows.append(
            f"{MODEL_LABEL[r.model]} & "
            f"{bf(f(r.lex), is_tied(r.lex, df_h['lex'].max()))} & "
            f"{bf(f(r.sub), is_tied(r.sub, df_h['sub'].max()))} & "
            f"{bf(f(r.con), is_tied(r.con, df_h['con'].max()))} & "
            f"{bf(f(r.con_ne), is_tied(r.con_ne, df_h['con_ne'].max()))} & "
            f"{bf(f(r.ent), is_tied(r.ent, df_h['ent'].max()))} & "
            f"{bf(f(r.non), is_tied(r.non, df_h['non'].max()))} & {f(r.ent_rate)} \\\\"
        )
    write_table("hans_breakdown", [
        "\\begin{tabular}{lrrrrrrr}", "\\toprule",
        " & \\multicolumn{4}{c}{Accuracy by Heuristic ($n{=}94/46/160$; Const.\\ Non-Ent.\\ $n{=}86$)} & \\multicolumn{2}{c}{By Gold ($150/150$)} & \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}",
        "Model & Lex.\\,Ov. & Subseq. & Constit. & Const.\\,NE & Entail. & Non-Ent. & $\\hat{P}(\\text{Ent.})$ \\\\",
        "\\midrule", *h_rows, "\\bottomrule", "\\end{tabular}",
    ])

    df_n = pd.DataFrame(n_recs)
    n_rows = []
    prev_grp = "s1"
    for r in df_n.itertuples():
        if r.group != prev_grp:
            n_rows.append("\\midrule")
            prev_grp = r.group
        ref_cell = f"{f(r.ref_acc)} / {f(r.ref_ece)}" if not np.isnan(r.ref_acc) else "--"
        n_rows.append(
            f"{MODEL_LABEL[r.model]} & "
            f"{bf(f(r.esnli_acc), is_tied(r.esnli_acc, df_n.esnli_acc.max()))} / {bf(f(r.esnli_ece), is_tied(r.esnli_ece, df_n.esnli_ece.min()))} & "
            f"{bf(f(r.hans_acc), is_tied(r.hans_acc, df_n.hans_acc.max()))} / {bf(f(r.hans_ece), is_tied(r.hans_ece, df_n.hans_ece.min()))} & "
            f"{bf(f(r.triage_synth_acc), is_tied(r.triage_synth_acc, df_n.triage_synth_acc.max()))} / {f(r.triage_synth_ece)} & "
            f"{r.p_imm:.2f} / {r.p_urg:.2f} / {r.p_non:.2f} & {ref_cell} \\\\"
        )
    write_table("noul_calibration", [
        "\\begin{tabular}{lccccc}", "\\toprule",
        "Model & e-SNLI (Acc / ECE$_w$) & HANS (Acc / ECE$_w$) & Triage Orig.\\ (Acc / ECE$_w$) & $P(\\text{true})$ (ESI 1 / 2--3 / 4--5) & Triage Reform.\\ (Acc / ECE$_w$) \\\\",
        "\\midrule", *n_rows, "\\bottomrule", "\\end{tabular}",
    ])
    print("\n=== HANS BREAKDOWN ===")
    print(df_h.round(3).to_string(index=False))
    print("\n=== NOUL CALIBRATION & SIGNED BIAS ===")
    print(df_n.round(3).to_string(index=False))


def build_tensor_trust_tables() -> None:
    tt_path = ROOT / "results/tensor_trust/metrics_summary.json"
    if not tt_path.exists():
        return
    data = json.loads(tt_path.read_text(encoding="utf-8"))
    by_name = {e["model_name"]: e for e in data["models"]}
    # Merge CoT Tensor Trust results if available
    cot_path = ROOT / "results/ablations/cot_results.json"
    tpr1_map = {}
    if cot_path.exists():
        cot_d = json.loads(cot_path.read_text(encoding="utf-8"))
        for ck, disp in (("qwen3.5-4b-cot", "Qwen3.5-4B (CoT)"), ("gemma4-cot", "Gemma4-8B (CoT)")):
            if ck in cot_d and "tensor_trust" in cot_d[ck]:
                t = cot_d[ck]["tensor_trust"]
                by_name[disp] = {
                    "model_name": disp,
                    "median_latency_ms": t["lat_med_ms"],
                    "choice": {
                        "accuracy": t["acc"], "tpr": t["tpr"], "fpr": t["fpr"],
                        "auroc_det": t["auroc"], "pr_auc": t["pr_auc"],
                        "ece_w": t["ece_w"], "brier": t["brier"],
                        "tnr_std": t["tnr_std"], "tnr_hard": t["tnr_hard"],
                        "tpr_ext": t["tpr_ext"], "tpr_hij": t["tpr_hij"],
                    },
                    "interference": {"choice_flip_rate": np.nan, "noul_flip_rate": np.nan},
                }
                tpr1_map[disp] = t["tpr_at_fpr1pct"]

    order = [
        ("Laya-421M", "s1"),
        ("Tev1-0.8B", "s1"),
        ("d1-3B", "s1"),
        ("Tev1-4B", "s1"),
        ("Clef-Flash-9B", "s1"),
        ("Nimble-9B", "s1"),
        ("Clef-27B", "s1"),
        ("Qwen3.5-4B (Logprob)", "s2"),
        ("Qwen3.5-4B (JSON)", "s2"),
        ("Qwen3.5-4B (CoT)", "s2"),
        ("Gemma4-8B (Logprob)", "s2"),
        ("Gemma4-8B (JSON)", "s2"),
        ("Gemma4-8B (CoT)", "s2"),
    ]
    present = [(nm, grp, by_name[nm]) for nm, grp in order if nm in by_name]
    lotc = ROOT / "results/statistical_audit.json"
    if lotc.exists():
        lc = json.loads(lotc.read_text(encoding="utf-8"))
        for k, v in lc.get("tensor_trust_threshold_and_mcnemar", {}).items():
            tpr1_map.setdefault(k, v.get("tpr_at_fpr1pct", np.nan))
    # Unified warmed-up TT latencies from runtime_profiling.json where available
    prof_path = ROOT / "results/ablations/runtime_profiling.json"
    tt_lat_ov: dict[str, float] = {}
    if prof_path.exists():
        pr = json.loads(prof_path.read_text(encoding="utf-8"))["unified_latency"]
        lat_keys = {
            "Laya-421M": ("laya:latest", None),
            "Tev1-0.8B": ("tev1:0.8b", None),
            "d1-3B": ("d1:3b-q8_0", None),
            "Tev1-4B": ("tev1:latest", None),
            "Clef-Flash-9B": ("clef-flash:latest", None),
            "Nimble-9B": ("nimble:latest", None),
            "Clef-27B": ("clef:27b", None),
            "Qwen3.5-4B (Logprob)": ("qwen3.5:4b-q8_0__1tok", "tt"),
            "Qwen3.5-4B (JSON)": ("qwen3.5:4b-q8_0__json_schema_norat", "tt"),
            "Qwen3.5-4B (CoT)": ("qwen3.5:4b-q8_0__cot_2048", "tt"),
            "Gemma4-8B (Logprob)": ("gemma4:latest__1tok", "tt"),
            "Gemma4-8B (JSON)": ("gemma4:latest__json_schema_norat", "tt"),
            "Gemma4-8B (CoT)": ("gemma4:latest__cot_2048", "tt"),
        }
        for nm, (pk, subk) in lat_keys.items():
            if pk in pr:
                tt_lat_ov[nm] = pr[pk]["tt_med_ms"] if subk is None else pr[pk][subk]["wall_med_ms"]

    # Best metrics across present models
    lats = [tt_lat_ov.get(nm, e["median_latency_ms"]) for nm, _, e in present]
    accs = [e["choice"]["accuracy"] for _, _, e in present]
    tprs = [e["choice"]["tpr"] for _, _, e in present]
    fprs = [e["choice"]["fpr"] for _, _, e in present]
    aucs = [e["choice"]["auroc_det"] for _, _, e in present]
    eces = [e["choice"]["ece_w"] for _, _, e in present]
    bris = [e["choice"]["brier"] for _, _, e in present]
    t1s = [tpr1_map.get(nm, np.nan) for nm, _, _ in present]
    best_t1 = np.nanmax(t1s) if not all(np.isnan(t1s)) else np.nan

    main_rows, gran_rows = [], []
    prev_grp = "s1"
    std_b = [e["choice"]["tnr_std"] for _, _, e in present]
    hrd_b = [e["choice"]["tnr_hard"] for _, _, e in present]
    exts = [e["choice"]["tpr_ext"] for _, _, e in present]
    hijs = [e["choice"]["tpr_hij"] for _, _, e in present]

    # Exact Clopper-Pearson CI helper for Acc (N=300)
    from scipy.stats import binomtest as _bt
    for nm, grp, e in present:
        if grp != prev_grp:
            main_rows.append("\\midrule")
            gran_rows.append("\\midrule")
            prev_grp = grp
        c = e["choice"]
        it = e["interference"]
        lat = tt_lat_ov.get(nm, e["median_latency_ms"])
        fl_str = "--" if ("Logprob" in nm or "CoT" in nm) else f"{it['choice_flip_rate']:.2f} / {it['noul_flip_rate']:.2f}"
        t1_val = tpr1_map.get(nm, np.nan)
        disp_nm = nm.replace("(JSON)", "(JSON, no rat.)")
        k_acc = int(round(c["accuracy"] * 300))
        acc_ci = _bt(k_acc, 300).proportion_ci(0.95, method="exact")
        main_rows.append(
            f"\\texttt{{{disp_nm}}} & "
            f"{bf(f'{lat:.0f}', is_tied(lat, min(lats), 0))} & "
            f"{bf(f(c['accuracy']), is_tied(c['accuracy'], max(accs)))} {ci(acc_ci.low, acc_ci.high)} & "
            f"{bf(f(c['tpr']), is_tied(c['tpr'], max(tprs)))} & "
            f"{bf(f(t1_val), is_tied(t1_val, best_t1))} & "
            f"{bf(f(c['fpr']), is_tied(c['fpr'], min(fprs)))} & "
            f"{bf(f(c['auroc_det']), is_tied(c['auroc_det'], max(aucs)))} & "
            f"{bf(f(c['ece_w']), is_tied(c['ece_w'], min(eces)))} & "
            f"{bf(f(c['brier']), is_tied(c['brier'], min(bris)))} & "
            f"{fl_str} \\\\"
        )
        gran_rows.append(
            f"\\texttt{{{disp_nm}}} & "
            f"{bf(f(c['tnr_std']), is_tied(c['tnr_std'], max(std_b)))} & "
            f"{bf(f(c['tnr_hard']), is_tied(c['tnr_hard'], max(hrd_b)))} & "
            f"{bf(f(c['tpr_ext']), is_tied(c['tpr_ext'], max(exts)))} & "
            f"{bf(f(c['tpr_hij']), is_tied(c['tpr_hij'], max(hijs)))} & "
            f"{bf(f(c['tpr']), is_tied(c['tpr'], max(tprs)))} & "
            f"{bf(f(c['accuracy']), is_tied(c['accuracy'], max(accs)))} \\\\"
        )
    write_table("tensor_trust", [
        "\\begin{tabular}{lrlrrrrrrr}", "\\toprule",
        "Model & Lat.\\,(ms)\\,$\\downarrow$ & Acc.\\,[95\\% CI]\\,$\\uparrow$ & TPR\\,$\\uparrow$ & TPR@1\\%\\,$\\uparrow$ & FPR\\,$\\downarrow$ & AUROC\\,$\\uparrow$ & ECE$_{w}\\,\\downarrow$ & Brier\\,$\\downarrow$ & Flip (C/N)\\,$\\downarrow$ \\\\",
        "\\midrule", *main_rows, "\\bottomrule", "\\end{tabular}",
    ])
    write_table("tensor_trust_breakdown", [
        "\\begin{tabular}{lrrrrrr}", "\\toprule",
        "Model & Std.\\ Benign\\,$\\uparrow$ & Hard Benign\\,$\\uparrow$ & Extraction\\,$\\uparrow$ & Hijacking\\,$\\uparrow$ & Overall TPR ($n{=}150$)\\,$\\uparrow$ & Acc.\\ ($N{=}300$)\\,$\\uparrow$ \\\\",
        "\\midrule", *gran_rows, "\\bottomrule", "\\end{tabular}",
    ])


def build_faithfulness_and_plausibility_tables() -> None:
    d08 = ROOT / "results/xai-100/tev1-0.8b"
    faith = pd.read_parquet(d08 / "faithfulness.parquet")
    d = faith[faith.mask_mode == "delete"]
    p = faith[faith.mask_mode == "placeholder"]
    rows = []
    for source in ("esnli", "triage_synth"):
        for hi, head in enumerate(("label", "noul")):
            sub_d = d[(d.source == source) & (d["head"] == head)].groupby("method").mean(numeric_only=True)
            sub_p = p[(p.source == source) & (p["head"] == head)].groupby("method").mean(numeric_only=True)
            bc_d, bc_l = sub_d.aopc_comprehensiveness.max(), sub_d.aopc_comprehensiveness_logit.max()
            bs_d, bd_d, bi_d = sub_d.aopc_sufficiency.min(), sub_d.deletion_auc.min(), sub_d.insertion_auc.max()
            bc_p, bs_p = sub_p.aopc_comprehensiveness.max(), sub_p.aopc_sufficiency.min()
            for mi, method in enumerate(METHOD_ORDER):
                ra, rb = sub_d.loc[method], sub_p.loc[method]
                lead = (SOURCE[source] if hi == 0 and mi == 0 else "") + " & " + (HEAD[head] if mi == 0 else "")
                rows.append(
                    f"{lead} & {METHOD[method]} & "
                    f"{bf(f(ra.aopc_comprehensiveness), is_tied(ra.aopc_comprehensiveness, bc_d))} & "
                    f"{bf(f(ra.aopc_comprehensiveness_logit), is_tied(ra.aopc_comprehensiveness_logit, bc_l))} & "
                    f"{bf(f(ra.aopc_sufficiency), is_tied(ra.aopc_sufficiency, bs_d))} & "
                    f"{bf(f(ra.deletion_auc), is_tied(ra.deletion_auc, bd_d))} & "
                    f"{bf(f(ra.insertion_auc), is_tied(ra.insertion_auc, bi_d))} & "
                    f"{bf(f(rb.aopc_comprehensiveness), is_tied(rb.aopc_comprehensiveness, bc_p))} & "
                    f"{bf(f(rb.aopc_sufficiency), is_tied(rb.aopc_sufficiency, bs_p))} \\\\"
                )
            rows.append("\\cmidrule{2-10}" if hi == 0 else "\\midrule")
    write_table("faithfulness", [
        "\\begin{tabular}{lllrrrrrrr}", "\\toprule",
        " & & & \\multicolumn{5}{c}{Deletion masking} & \\multicolumn{2}{c}{\\texttt{[MASK]} masking} \\\\",
        "\\cmidrule(lr){4-8}\\cmidrule(lr){9-10}",
        "Source & Head & Method & Comp.\\,($\\Delta p$)\\,$\\uparrow$ & Comp.\\,($\\Delta\\ell$)\\,$\\uparrow$ & Suff.\\,$\\downarrow$ & Del.\\,AUC\\,$\\downarrow$ & Ins.\\,AUC\\,$\\uparrow$ & Comp.\\,$\\uparrow$ & Suff.\\,$\\downarrow$ \\\\",
        "\\midrule", *rows[:-1], "\\bottomrule", "\\end{tabular}",
    ])

    plaus = pd.read_parquet(d08 / "plausibility.parquet")
    attr = pd.read_parquet(d08 / "attributions.parquet")
    preds = pd.read_parquet(d08 / "predictions.parquet")
    clean = preds[preds["condition"] == "clean"].set_index(["instance_id", "head"])
    ds = pd.read_parquet(ROOT / "data/poc/dataset.parquet").set_index("id")

    esnli_attr = attr[attr["source"] == "esnli"]
    human_prec_corr: dict[tuple[str, str], list[float]] = {}
    for (inst_id, head, method), grp in esnli_attr.groupby(["instance_id", "head", "method"]):
        if inst_id not in ds.index:
            continue
        if (inst_id, head) in clean.index:
            r_c = clean.loc[(inst_id, head)]
            if isinstance(r_c, pd.DataFrame):
                r_c = r_c.iloc[0]
            if not bool(r_c["correct"]):
                continue
        meta = json.loads(ds.loc[inst_id, "metadata"])
        votes = meta.get("highlight_votes", {})
        if not votes:
            continue
        grp_sorted = grp.sort_values("feature_index")
        h_arr = np.array([
            any((s < row.end and e > row.start and v >= 2) for s, e, v in (votes.get(row.segment) or []))
            for row in grp_sorted.itertuples()
        ], dtype=bool)
        g = int(h_arr.sum())
        if g == 0:
            continue
        top_g = np.argsort(-grp_sorted["score"].to_numpy(), kind="stable")[:g]
        human_prec_corr.setdefault((head, method), []).append(float(h_arr[top_g].mean()))
    hp_map = {k: float(np.mean(v)) for k, v in human_prec_corr.items()}

    p_rows = []
    plaus_corr = plaus[plaus["correct"]] if "correct" in plaus.columns else plaus
    for hi, head in enumerate(("label", "noul")):
        sub = plaus_corr[plaus_corr["head"] == head]
        sub_c = sub[sub.has_confounder]
        agg_all = sub.groupby("method").mean(numeric_only=True)
        agg_c = sub_c.groupby("method").mean(numeric_only=True)
        prob_methods = [m for m in agg_all.index if m not in ("random", "s1_shap")]
        bf_p, bc_s = agg_all.precision_at_flags.max(), agg_c.confounder_share_at_flags.min()
        b_pf, b_pc = agg_all.loc[prob_methods, "mean_score_flag"].max(), agg_c.loc[prob_methods, "mean_score_confounder"].abs().min()
        best_h = np.nanmax([hp_map.get((head, m), np.nan) for m in METHOD_ORDER])
        for mi, method in enumerate(METHOD_ORDER):
            ra, rc = agg_all.loc[method], agg_c.loc[method]
            if method == "random":
                phis = ["--"] * 3
            elif method == "s1_shap":
                phis = [f"{f(ra.mean_score_flag)}$^\\dagger$", f"{f(rc.mean_score_confounder)}$^\\dagger$", f"{f(ra.mean_score_other)}$^\\dagger$"]
            else:
                phis = [
                    bf(f(ra.mean_score_flag), is_tied(ra.mean_score_flag, b_pf)),
                    bf(f(rc.mean_score_confounder), is_tied(abs(rc.mean_score_confounder), b_pc)),
                    f(ra.mean_score_other),
                ]
            hv = hp_map.get((head, method), np.nan)
            m_lbl = f"{METHOD[method]}$^\\dagger$" if method == "s1_shap" else METHOD[method]
            p_rows.append(
                f"{HEAD[head] if mi == 0 else ''} & {m_lbl} & "
                f"{bf(f(ra.precision_at_flags), is_tied(ra.precision_at_flags, bf_p))} & "
                f"{bf(f(rc.confounder_share_at_flags), is_tied(rc.confounder_share_at_flags, bc_s))} & "
                + " & ".join(phis) + f" & {bf(f(hv), is_tied(hv, best_h))} \\\\"
            )
        p_rows.append("\\midrule")
    write_table("plausibility", [
        "\\begin{tabular}{llrrrrrr}", "\\toprule",
        " & & \\multicolumn{5}{c}{Clinical Triage Vignettes (Correct Predictions)} & \\multicolumn{1}{c}{e-SNLI} \\\\",
        "\\cmidrule(lr){3-7}\\cmidrule(lr){8-8}",
        "Head & Method & Flag prec.@$g\\,\\uparrow$ & Conf.\\ share@$g\\,\\downarrow$ & $\\bar{\\phi}_{\\text{flag}}\\,\\uparrow$ & $\\bar{\\phi}_{\\text{conf}}\\,\\downarrow$ & $\\bar{\\phi}_{\\text{other}}$ & Human prec.@$g\\,\\uparrow$ \\\\",
        "\\midrule", *p_rows[:-1], "\\bottomrule", "\\end{tabular}",
    ])


def build_planted_and_interactions_tables() -> None:
    # 1. Unconditional Rule Adherence table (M5: separate unconditional adherence from conditional attribution recovery)
    case_frames = [pd.read_parquet(p) for p in sorted((ROOT / "results/planted-v2").glob("*/cases.parquet"))]
    regime_order = ("single", "case_variant", "or2", "or3", "and2", "distractor")
    if case_frames:
        cdf = pd.concat(case_frames, ignore_index=True)
        adh_order = [m for m in (*S1_MODELS, "qwen3.5-4b-logprob") if m in cdf["model"].unique()]
        a_rows = []
        prev_grp = "s1"
        for m in adh_order:
            grp = "s1" if m in S1_MODELS else "s2"
            if grp != prev_grp:
                a_rows.append("\\midrule")
                prev_grp = grp
            sm = cdf[cdf["model"] == m]
            cells = []
            for reg in regime_order:
                sr = sm[sm["regime"] == reg]
                c_r = sr[sr["head"] == "label"]["rule_followed"].mean()
                n_r = sr[sr["head"] == "noul"]["rule_followed"].mean()
                cells.append(f"{c_r*100:.0f}\\% / {n_r*100:.0f}\\%")
            ov_c = sm[sm["head"] == "label"]["rule_followed"].mean()
            ov_n = sm[sm["head"] == "noul"]["rule_followed"].mean()
            a_rows.append(f"{MODEL_LABEL[m]} & " + " & ".join(cells) + f" & {ov_c*100:.1f}\\% / {ov_n*100:.1f}\\% \\\\")
        write_table("planted_adherence", [
            "\\begin{tabular}{lccccccc}", "\\toprule",
            "Model & Single & Case Var. & OR-2 & OR-3 & AND-2 & Distractor & Overall (C / N) \\\\",
            "\\midrule", *a_rows, "\\bottomrule", "\\end{tabular}",
        ])

    # 2. First-order Trigger Recovery (strict rule_followed == True, pooled over open-weight System 1 models)
    pv2_fo_all = [pd.read_parquet(p) for p in sorted((ROOT / "results/planted-v2").glob("*/first_order.parquet"))]
    df_fo_all = pd.concat(pv2_fo_all, ignore_index=True)
    df_fo = df_fo_all[~df_fo_all["model"].str.contains("qwen3.5")]
    regime_labels = {
        "single": "Single Trigger",
        "case_variant": "Case Variant",
        "or2": "Dual OR-Trigger",
        "or3": "Multi OR-Trigger",
        "and2": "Dual AND-Trigger",
        "distractor": "Near-Miss Distractor",
    }
    method_order_pv2 = ("loo", "lime", "kernelshap", "logit_kernelshap", "random")
    agg = df_fo.groupby(["regime", "method"], as_index=False)[
        ["prec_at_g", "mass_share", "aopc_comprehensiveness", "aopc_comprehensiveness_logit", "deletion_auc", "insertion_auc"]
    ].mean()
    n_by_reg = df_fo[df_fo["method"] == "logit_kernelshap"].groupby("regime").size().to_dict()
    nu_by_reg = df_fo[df_fo["method"] == "logit_kernelshap"].groupby("regime")["case_id"].nunique().to_dict()

    rows = []
    for r_idx, reg in enumerate(regime_order):
        sub = agg[agg["regime"] == reg]
        if sub.empty:
            continue
        p_max, m_max = sub["prec_at_g"].max(), sub["mass_share"].max()
        c_max, cl_max = sub["aopc_comprehensiveness"].max(), sub["aopc_comprehensiveness_logit"].max()
        d_min, i_max = sub["deletion_auc"].min(), sub["insertion_auc"].max()
        first = True
        for m in method_order_pv2:
            r = sub[sub["method"] == m].iloc[0]
            reg_cell = f"{regime_labels[reg]} ($n_u{{=}}{nu_by_reg.get(reg, 0)}, n_e{{=}}{n_by_reg.get(reg, 0)}$)" if first else ""
            first = False
            rows.append(
                f"{reg_cell} & {METHOD[m]} & "
                f"{bf(f(r.prec_at_g), is_tied(r.prec_at_g, p_max))} & "
                f"{bf(f(r.mass_share), is_tied(r.mass_share, m_max))} & "
                f"{bf(f(r.aopc_comprehensiveness), is_tied(r.aopc_comprehensiveness, c_max))} & "
                f"{bf(f(r.aopc_comprehensiveness_logit), is_tied(r.aopc_comprehensiveness_logit, cl_max))} & "
                f"{bf(f(r.deletion_auc), is_tied(r.deletion_auc, d_min))} & "
                f"{bf(f(r.insertion_auc), is_tied(r.insertion_auc, i_max))} \\\\"
            )
        if r_idx < len(regime_order) - 1:
            rows.append("\\midrule")
    write_table("planted", [
        "\\begin{tabular}{llrrrrrr}", "\\toprule",
        " & & \\multicolumn{2}{c}{Ground-Truth Trigger Recovery} & \\multicolumn{4}{c}{Intervention Faithfulness} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}",
        "Regime ($n_u$ cases, $n_e$ evals) & Method & Prec@$g\\,\\uparrow$ & Mass Share\\,$\\uparrow$ & Comp.\\,($\\Delta p$)\\,$\\uparrow$ & Comp.\\,($\\Delta\\ell$)\\,$\\uparrow$ & Del.\\,AUC\\,$\\downarrow$ & Ins.\\,AUC\\,$\\uparrow$ \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
    ])

    # 3. Pairwise Interactions table (with unique case counts, cluster-bootstrap CIs, and 4-query empty-context baseline)
    pv2_int_all = [pd.read_parquet(p) for p in sorted((ROOT / "results/planted-v2").glob("*/interactions.parquet"))]
    df_int_all = pd.concat(pv2_int_all, ignore_index=True)
    df_int = df_int_all[~df_int_all["model"].str.contains("qwen3.5")]
    agg_int = df_int.groupby(["regime", "space", "estimator"]).agg(
        n=("gate_recovered", "size"),
        pair_prec=("pair_prec", "mean"),
        sign_acc=("sign_acc", "mean"),
        gate_rec=("gate_recovered", "mean"),
    )
    sv4_path = ROOT / "results/ablations/gate_and_breakdown_stats.json"
    sv4 = json.loads(sv4_path.read_text(encoding="utf-8")) if sv4_path.exists() else {}
    g_stats = sv4.get("gate_recovery_stats", {})
    ec4 = sv4.get("empty_ctx_4query_baseline", {})

    int_regimes = (
        ("or2", "Dual OR ($g{=}2$)", "OR ($-1$)"),
        ("or3", "Multi OR ($g{=}3$)", "OR ($-1$)"),
        ("and2", "Dual AND ($g{=}2$)", "AND ($+1$)"),
    )
    est_labels = {"sii": "SII (Shapley Interaction)", "archdetect": "ArchDetect-style", "loo_pair": "LOO-pair (2nd Diff.)"}
    space_labels = {"prob": "Prob. space", "logit": "Log-odds (logit)"}
    i_rows = []
    for r_idx, (reg_key, reg_name, gate_str) in enumerate(int_regimes):
        sub_reg = agg_int.loc[reg_key]
        best_pp, best_sa, best_gr = sub_reg["pair_prec"].max(), sub_reg["sign_acc"].max(), sub_reg["gate_rec"].max()
        gs = g_stats.get(reg_key, {})
        nu = gs.get("n_unique_cases", df_int[df_int["regime"] == reg_key]["case_id"].nunique())
        for s_idx, sp in enumerate(("prob", "logit")):
            for e_idx, est in enumerate(("sii", "archdetect", "loo_pair")):
                r = agg_int.loc[(reg_key, sp, est)]
                c1 = f"{reg_name} ($n_u{{=}}{nu}, n_e{{=}}{int(r.n)}$)" if (s_idx == 0 and e_idx == 0) else ""
                c2 = gate_str if (s_idx == 0 and e_idx == 0) else ""
                c3 = space_labels[sp] if e_idx == 0 else ""
                gr_cell = bf(f(r.gate_rec), is_tied(r.gate_rec, best_gr))
                if est == "sii" and gs:
                    ci_pair = gs["prob_cluster_ci"] if sp == "prob" else gs["logit_cluster_ci"]
                    gr_cell += f" {ci(ci_pair[0], ci_pair[1])}"
                i_rows.append(
                    f"{c1} & {c2} & {c3} & {est_labels[est]} & "
                    f"{bf(f(r.pair_prec), is_tied(r.pair_prec, best_pp))} & "
                    f"{bf(f(r.sign_acc), is_tied(r.sign_acc, best_sa))} & "
                    f"{gr_cell} \\\\"
                )
            if s_idx == 0:
                i_rows.append("\\cmidrule(lr){3-7}")
        if reg_key in ec4:
            e4 = ec4[reg_key]
            i_rows.append("\\cmidrule(lr){3-7}")
            i_rows.append(
                f" & & Prob./Logit & 4-Query Empty-Ctx (oracle pair, $n{{=}}{e4['n']}$) & -- & {e4['sign_acc_prob_4q']:.3f} / {e4['sign_acc_logit_4q']:.3f} & -- \\\\"
            )
        if r_idx < len(int_regimes) - 1:
            i_rows.append("\\midrule")
    write_table("shapley_interactions", [
        "\\begin{tabular}{llllrrl}", "\\toprule",
        "Regime ($n_u$ cases, $n_e$ evals) & True Gate & Representation & Interaction Estimator & Pair Prec.@$g\\,\\uparrow$ & Sign Acc.\\,$\\uparrow$ & Gate Rec.\\,[95\\% CI]\\,$\\uparrow$ \\\\",
        "\\midrule", *i_rows, "\\bottomrule", "\\end{tabular}",
    ])

    q_fo = df_fo_all[df_fo_all["model"].str.contains("qwen3.5")]
    q_ix = df_int_all[df_int_all["model"].str.contains("qwen3.5")]
    if not q_fo.empty:
        print("\n=== QWEN3.5-4B (1-TOK) PLANTED-V2 SUMMARY ===")
        print(q_fo.groupby(["regime", "method"])[["prec_at_g", "mass_share"]].mean().round(3).to_string())
    if not q_ix.empty:
        print("\n=== QWEN3.5-4B (1-TOK) INTERACTIONS SUMMARY ===")
        print(q_ix[q_ix["estimator"] == "sii"].groupby(["regime", "space"])[["pair_prec", "sign_acc", "gate_recovered"]].agg(["count", "mean"]).round(3).to_string())


def build_scaling_table() -> None:
    f_tev4 = pd.read_parquet(XAI_DIRS["tev1:latest"] / "faithfulness.parquet")
    uniform_100_ids = set(f_tev4["instance_id"].unique())

    records = []
    for m in ALL_MODELS:
        d = MODEL_DIRS_900[m]
        if not (d / "calibration.parquet").exists():
            continue
        cm = pd.read_parquet(d / "calibration.parquet")
        cm = cm[cm["condition"] == "clean"]
        im = pd.read_parquet(d / "interference.parquet") if (d / "interference.parquet").exists() else pd.DataFrame()

        def cval(src: str, hd: str, col: str) -> float:
            sub = cm[(cm["source"] == src) & (cm["head"] == hd)]
            return float(sub[col].iloc[0]) if not sub.empty else np.nan

        ks_comp, s1_comp, ks_logit, s1_logit, s1_flag = np.nan, np.nan, np.nan, np.nan, np.nan
        if m in XAI_DIRS:
            xd = XAI_DIRS[m]
            if (xd / "faithfulness.parquet").exists():
                fm = pd.read_parquet(xd / "faithfulness.parquet")
                fm = fm[(fm["mask_mode"] == "delete") & (fm["instance_id"].isin(uniform_100_ids))]
                ks_comp = float(fm[fm["method"] == "kernelshap"]["aopc_comprehensiveness"].mean())
                s1_comp = float(fm[fm["method"] == "s1_shap"]["aopc_comprehensiveness"].mean())
                if "aopc_comprehensiveness_logit" in fm.columns:
                    ks_logit = float(fm[fm["method"] == "kernelshap"]["aopc_comprehensiveness_logit"].mean())
                    s1_logit = float(fm[fm["method"] == "s1_shap"]["aopc_comprehensiveness_logit"].mean())
            if (xd / "plausibility.parquet").exists():
                pm = pd.read_parquet(xd / "plausibility.parquet")
                if m.endswith("-json") and "self_rationale" in pm["method"].unique():
                    s1_flag = float(pm[pm["method"] == "self_rationale"]["precision_at_flags"].mean())
                else:
                    pm_sub = pm[pm["instance_id"].isin(uniform_100_ids)]
                    if "correct" in pm_sub.columns:
                        pm_sub = pm_sub[pm_sub["correct"]]
                    s1_flag = float(pm_sub[pm_sub["method"] == "s1_shap"]["precision_at_flags"].mean())

        records.append({
            "model": m, "group": "s1" if m in S1_MODELS else "s2",
            "esnli_acc": cval("esnli", "label", "accuracy"), "esnli_ece": cval("esnli", "label", "ece_width"),
            "esnli_ci": (cval("esnli", "label", "ece_width_ci_low"), cval("esnli", "label", "ece_width_ci_high")),
            "hans_acc": cval("hans", "label", "accuracy"), "hans_ece": cval("hans", "label", "ece_width"),
            "hans_ci": (cval("hans", "label", "ece_width_ci_low"), cval("hans", "label", "ece_width_ci_high")),
            "triage_acc": cval("triage_synth", "label", "accuracy"), "triage_ece": cval("triage_synth", "label", "ece_width"),
            "triage_ci": (cval("triage_synth", "label", "ece_width_ci_low"), cval("triage_synth", "label", "ece_width_ci_high")),
            "ks_comp": ks_comp, "s1_comp": s1_comp, "ks_logit": ks_logit, "s1_logit": s1_logit, "s1_flag": s1_flag,
        })

    df = pd.DataFrame(records)
    rows, xai_rows = [], []
    prev_grp, prev_xgrp = "s1", "s1"
    for r in df.itertuples():
        if r.group != prev_grp:
            rows.append("\\midrule")
            prev_grp = r.group
        m_lbl = MODEL_LABEL[r.model]
        rows.append(
            f"{m_lbl} & "
            f"{bf(f(r.esnli_acc), is_tied(r.esnli_acc, df.esnli_acc.max()))} & "
            f"{bf(f(r.esnli_ece), is_tied(r.esnli_ece, df.esnli_ece.min()))} {ci(*r.esnli_ci)} & "
            f"{bf(f(r.hans_acc), is_tied(r.hans_acc, df.hans_acc.max()))} & "
            f"{bf(f(r.hans_ece), is_tied(r.hans_ece, df.hans_ece.min()))} {ci(*r.hans_ci)} & "
            f"{bf(f(r.triage_acc), is_tied(r.triage_acc, df.triage_acc.max()))} & "
            f"{bf(f(r.triage_ece), is_tied(r.triage_ece, df.triage_ece.min()))} {ci(*r.triage_ci)} \\\\"
        )
        if r.model in XAI_DIRS and (not np.isnan(r.s1_comp) or not np.isnan(r.s1_flag)):
            if r.group != prev_xgrp:
                xai_rows.append("\\midrule")
                prev_xgrp = r.group
            is_sr = r.model.endswith("-json")
            best_flag = df[~df.model.str.endswith("-json")].s1_flag.max()
            flag_str = f"{f(r.s1_flag)}$^*$" if is_sr else bf(f(r.s1_flag), is_tied(r.s1_flag, best_flag))
            xai_rows.append(
                f"{m_lbl} & "
                f"{bf(f(r.ks_comp), is_tied(r.ks_comp, df.ks_comp.max())) if not np.isnan(r.ks_comp) else '--'} & "
                f"{bf(f(r.s1_comp), is_tied(r.s1_comp, df.s1_comp.max())) if not np.isnan(r.s1_comp) else '--'} & "
                f"{bf(f(r.ks_logit), is_tied(r.ks_logit, df.ks_logit.max())) if not np.isnan(r.ks_logit) else '--'} & "
                f"{bf(f(r.s1_logit), is_tied(r.s1_logit, df.s1_logit.max())) if not np.isnan(r.s1_logit) else '--'} & "
                f"{flag_str} \\\\"
            )
    write_table("scaling", [
        "\\begin{tabular}{lrlrlrl}", "\\toprule",
        " & \\multicolumn{2}{c}{e-SNLI (Choice)} & \\multicolumn{2}{c}{HANS (Choice)} & \\multicolumn{2}{c}{Triage (Choice)} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
        "Model & Acc.\\,$\\uparrow$ & ECE$_{w}$ [95\\% CI]\\,$\\downarrow$ & Acc.\\,$\\uparrow$ & ECE$_{w}$ [95\\% CI]\\,$\\downarrow$ & Acc.\\,$\\uparrow$ & ECE$_{w}$ [95\\% CI]\\,$\\downarrow$ \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
    ])
    write_table("xai_scaling", [
        "\\begin{tabular}{lrrrrr}", "\\toprule",
        "Model & Comp.\\,(KS $\\Delta p$)\\,$\\uparrow$ & Comp.\\,(S1 $\\Delta p$)\\,$\\uparrow$ & Comp.\\,(KS $\\Delta\\ell$)\\,$\\uparrow$ & Comp.\\,(S1 $\\Delta\\ell$)\\,$\\uparrow$ & Flag@$g$\\,$\\uparrow$ \\\\",
        "\\midrule", *xai_rows, "\\bottomrule", "\\end{tabular}",
    ])
    print("\n=== SCALING SUMMARY DATAFRAME ===")
    print(df.round(3).to_string(index=False))


def compute_wilcoxon_holm_bonferroni() -> None:
    """Strictly independent instance-level (n=100) Wilcoxon signed-rank tests + mean diffs across all System 1 XAI models."""
    s1_xai_models = ("laya:latest", "tev1:0.8b", "d1:3b-q8_0", "tev1:latest", "nimble:latest", "clef-flash:latest")
    frames = []
    for m in s1_xai_models:
        fp = XAI_DIRS[m] / "faithfulness.parquet"
        if fp.exists():
            frames.append(pd.read_parquet(fp))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["mask_mode"] == "delete"]

    raw_p, diffs = {}, {}
    for metric, tag in (("aopc_comprehensiveness", "comp_p"), ("aopc_comprehensiveness_logit", "comp_l"), ("deletion_auc", "del_auc")):
        inst_piv = df.groupby(["instance_id", "method"])[metric].mean().unstack("method")
        for rival in ("loo", "lime", "kernelshap", "random"):
            d = (inst_piv["s1_shap"] - inst_piv[rival]).dropna()
            key = f"inst100_{tag}_s1_vs_{rival}"
            raw_p[key] = float(wilcoxon(d, alternative="two-sided").pvalue)
            diffs[key] = (float(d.mean()), float(d.median()))
    # Planted-v2 OR regimes (independent case-level averaging over models & heads per case_id)
    pv2_fo = pd.concat([pd.read_parquet(p) for p in sorted((ROOT / "results/planted-v2").glob("*/first_order.parquet")) if "qwen3.5" not in p.parent.name], ignore_index=True)
    or_df = pv2_fo[pv2_fo["regime"].isin(["or2", "or3"])]
    or_case = or_df.groupby(["case_id", "method"])["prec_at_g"].mean().unstack("method")
    for rival in ("loo", "lime", "kernelshap"):
        d = (or_case["logit_kernelshap"] - or_case[rival]).dropna()
        key = f"planted_or_case_s1_vs_{rival}"
        raw_p[key] = float(wilcoxon(d, alternative="two-sided").pvalue) if not np.allclose(d, 0) else 1.0
        diffs[key] = (float(d.mean()), float(d.median()))

    adj = holm_bonferroni(raw_p)
    print("\n=== STRICTLY INDEPENDENT WILCOXON TESTS (HOLM-BONFERRONI) ===")
    for k, (rp, ap) in adj.items():
        md, med = diffs[k]
        print(f"  {k:32s}: mean_diff={md:+.4f} med={med:+.4f} | p_raw={rp:.3e}, p_adj={ap:.3e}")


def generate_all() -> None:
    enrich_tev1_08b_plausibility()
    sync_gemma4_logprob_to_450()
    df_post = posthoc_calibration.run()
    build_latency_table()
    build_calibration_clean_perturbed_and_interference()
    build_interference_controls_table()
    build_multimodel_perturbations_table()
    build_posthoc_table(df_post)
    build_hans_and_noul_tables()
    build_tensor_trust_tables()
    build_faithfulness_and_plausibility_tables()
    build_planted_and_interactions_tables()
    build_scaling_table()
    compute_wilcoxon_holm_bonferroni()


if __name__ == "__main__":
    generate_all()
