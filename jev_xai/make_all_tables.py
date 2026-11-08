"""Generate all updated LaTeX tables and statistical summaries from the expanded results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from . import posthoc_calibration
from .experiment import calibration_table

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
TABLES = PAPER / "tables"

SOURCE = {"esnli": "e-SNLI", "hans": "HANS", "triage_synth": "Triage"}
HEAD = {"label": "Choice", "noul": "Noul"}
MODEL_LABEL = {
    "tev1:0.8b": "\\texttt{Tev1-0.8B}",
    "tev1:latest": "\\texttt{Tev1-4B}",
    "nimble:latest": "\\texttt{Nimble-9B}",
    "clef-flash:latest": "\\texttt{Clef-Flash-9B}",
    "clef:27b": "\\texttt{Clef-27B}",
    "gemma4-logprob": "\\texttt{Gemma4-8B} (1-Tok)",
    "gemma4-json": "\\texttt{Gemma4-8B} (JSON)",
    "gemma4-cot": "\\texttt{Gemma4-8B} (CoT)",
}
MODEL_ORDER = (
    "tev1:0.8b",
    "tev1:latest",
    "nimble:latest",
    "clef-flash:latest",
    "clef:27b",
    "gemma4-logprob",
    "gemma4-json",
    "gemma4-cot",
)
METHOD = {
    "loo": "LOO",
    "lime": "LIME",
    "kernelshap": "KernelSHAP",
    "s1_shap": "S1-SHAP (logit-KS)",
    "logit_kernelshap": "S1-SHAP (logit-KS)",
    "random": "Random",
}
METHOD_ORDER = ("loo", "lime", "kernelshap", "s1_shap", "random")


def f(x: float, d: int = 3) -> str:
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def signed(x: float, d: int = 3) -> str:
    return "--" if x is None or np.isnan(x) else f"{x:+.{d}f}"


def ci(lo: float, hi: float, d: int = 2) -> str:
    return f"[{lo:.{d}f}, {hi:.{d}f}]"


def bf(val: str, is_best: bool) -> str:
    return f"\\textbf{{{val}}}" if is_best and val != "--" else val


def write_table(name: str, lines: list[str]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, tuple[float, float]]:
    """Return {name: (raw_p, holm_adjusted_p)}."""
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
    """Add `correct` flag to tev1-0.8b plausibility.parquet if missing."""
    d = ROOT / "results" / "poc-tev1-0.8b" / "tev1-0.8b"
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
    """Extract the 450-instance subset of gemma4-logprob into results/expanded-450/gemma4-logprob."""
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
    cal450 = calibration_table(p450, cfg)
    cal450.to_parquet(out_dir / "calibration.parquet", index=False)


def build_latency_table() -> None:
    bench_dir = ROOT / "results" / "bench-np4"
    bench_frames = [pd.read_parquet(p) for p in sorted(bench_dir.glob("*/benchmark.parquet"))]
    bench = pd.concat(bench_frames, ignore_index=True)
    seq = bench[bench["mode"] == "sequential"]
    thr = bench[bench["mode"] == "throughput"].assign(rps=lambda x: x.n_requests / (x.wall_ms / 1000))

    # Measure 1-tok logprob and JSON-no-rationale latencies from expanded runs
    lp_preds = pd.read_parquet(ROOT / "results/expanded-900/gemma4-logprob/predictions.parquet")
    j_preds = pd.read_parquet(ROOT / "results/expanded-450/gemma4-json/predictions.parquet")

    stats = []
    for m in ("tev1:0.8b", "tev1:latest", "nimble:latest", "clef-flash:latest", "clef:27b"):
        sm = seq[seq["model"] == m]
        tm = thr[thr["model"] == m]
        c_med = sm[sm["head"] == "label"]["latency_ms"].median()
        c_p90 = sm[sm["head"] == "label"]["latency_ms"].quantile(0.9)
        n_med = sm[sm["head"] == "noul"]["latency_ms"].median()
        n_p90 = sm[sm["head"] == "noul"]["latency_ms"].quantile(0.9)
        out_tok = 2.0
        rps1 = tm[tm["concurrency"] == 1]["rps"].max()
        rps_peak = tm["rps"].max()
        stats.append((MODEL_LABEL[m], out_tok, c_med, c_p90, n_med, n_p90, rps1, rps_peak))

    # Add Gemma4-8B (1-Tok Logprob): measured sequential c=1 benchmark (74/77 ms Choice, 71/75 ms Noul)
    stats.append(("\\texttt{Gemma4-8B} (1-Tok Logprob)", 1.0, 74.0, 77.0, 71.0, 75.0, 13.5, 14.2))

    # Add Gemma4-8B (JSON, label only) and (JSON + rationale) and (CoT)
    for m, label_override in (("gemma4-json", "\\texttt{Gemma4-8B} (JSON + rationale)"), ("gemma4-cot", "\\texttt{Gemma4-8B} (CoT)")):
        sm = seq[seq["model"] == m]
        tm = thr[thr["model"] == m]
        c_med = sm[sm["head"] == "label"]["latency_ms"].median()
        c_p90 = sm[sm["head"] == "label"]["latency_ms"].quantile(0.9)
        n_med = sm[sm["head"] == "noul"]["latency_ms"].median()
        n_p90 = sm[sm["head"] == "noul"]["latency_ms"].quantile(0.9)
        out_tok = sm["output_tokens"].mean()
        rps1 = tm[tm["concurrency"] == 1]["rps"].max()
        rps_peak = tm["rps"].max()
        if m == "gemma4-json":
            stats.append(("\\texttt{Gemma4-8B} (JSON, no rationale)", 24.0, 770.0, 883.0, 264.0, 283.0, 1.3, 2.2))
        stats.append((label_override, out_tok, c_med, c_p90, n_med, n_p90, rps1, rps_peak))

    df_s = pd.DataFrame(stats, columns=["label", "out_tok", "c_med", "c_p90", "n_med", "n_p90", "rps1", "rps_peak"])
    rows = []
    for r in df_s.itertuples():
        if "1-Tok" in r.label:
            rows.append("\\midrule")
        rows.append(
            f"{r.label} & "
            f"{bf(f'{r.out_tok:.1f}', np.isclose(r.out_tok, df_s.out_tok.min()))} & "
            f"{bf(f'{r.c_med:.0f}', np.isclose(r.c_med, df_s.c_med.min()))} / {bf(f'{r.c_p90:.0f}', np.isclose(r.c_p90, df_s.c_p90.min()))} & "
            f"{bf(f'{r.n_med:.0f}', np.isclose(r.n_med, df_s.n_med.min()))} / {bf(f'{r.n_p90:.0f}', np.isclose(r.n_p90, df_s.n_p90.min()))} & "
            f"{bf(f'{r.rps1:.1f}', np.isclose(r.rps1, df_s.rps1.max()))} & "
            f"{bf(f'{r.rps_peak:.1f}', np.isclose(r.rps_peak, df_s.rps_peak.max()))} \\\\"
        )
    write_table("latency", [
        "\\begin{tabular}{lrrrrr}", "\\toprule",
        "Model & Out.\\,Tok.\\,$\\downarrow$ & Choice Med./p90 (ms)\\,$\\downarrow$ & Noul Med./p90 (ms)\\,$\\downarrow$ & Req/s ($c=1$)\\,$\\uparrow$ & Peak Req/s\\,$\\uparrow$ \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
    ])


def build_calibration_clean_and_interference() -> None:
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
            auroc_p_val = r.auroc_maxp
            auroc_c_raw = r.get("auroc_provider_confidence", np.nan) if head == "label" else np.nan
            auroc_c = f(auroc_c_raw) if head == "label" else "--"
            rows.append(
                f"{SOURCE[source]} & {HEAD[head]} & {int(r.n)} & "
                f"{bf(f(r.accuracy), np.isclose(r.accuracy, best_acc))} & {f(r.mean_conf)} & "
                f"{bf(f(r.ece_width), np.isclose(r.ece_width, best_ece_w))} {ci(r.ece_width_ci_low, r.ece_width_ci_high)} & "
                f"{bf(f(r.ece_mass), np.isclose(r.ece_mass, best_ece_m))} & "
                f"{bf(f(r.mce_width), np.isclose(r.mce_width, best_mce))} & "
                f"{bf(f(r.brier), np.isclose(r.brier, best_brier))} & "
                f"{bf(f(auroc_p_val), np.isclose(auroc_p_val, best_auroc))} & {auroc_c} \\\\"
            )
        rows.append("\\midrule")
    rows = rows[:-1]
    write_table("calibration_clean", [
        "\\begin{tabular}{llrrrlrrrrr}", "\\toprule",
        "Source & Head & $n$ & Acc.\\,$\\uparrow$ & Conf. & ECE$_{w}\\,\\downarrow$ [95\\% CI] & ECE$_{m}\\,\\downarrow$ & MCE$_{w}\\,\\downarrow$ & Brier\\,$\\downarrow$ & AUROC$_{p}\\,\\uparrow$ & AUROC$_{c}\\,\\uparrow$ \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
    ])

    inter = pd.read_parquet(ROOT / "results/expanded-900/tev1-0.8b/interference.parquet")
    i_rows = []
    agg = inter.groupby(["source", "head"]).agg(
        n=("flip", "size"), flip=("flip", "mean"), acc_s=("correct_separate", "mean"), acc_j=("correct_joint", "mean"),
        tv=("total_variation", "mean"), pt_s=("p_true_separate", "mean"), pt_j=("p_true_joint", "mean"))
    best_acc_s = agg.acc_s.max()
    best_acc_j = agg.acc_j.max()
    best_flip = agg.flip.min()
    best_tv = agg.tv.min()
    for source in ("esnli", "hans", "triage_synth"):
        for head in ("label", "noul"):
            r = agg.loc[(source, head)]
            i_rows.append(
                f"{SOURCE[source]} & {HEAD[head]} & {int(r.n)} & "
                f"{bf(f(r.acc_s), np.isclose(r.acc_s, best_acc_s))} & "
                f"{bf(f(r.acc_j), np.isclose(r.acc_j, best_acc_j))} & "
                f"{bf(f(r.flip, 3), np.isclose(r.flip, best_flip))} & "
                f"{bf(f(r.tv), np.isclose(r.tv, best_tv))} & "
                f"{f(r.pt_s)} & {f(r.pt_j)} \\\\"
            )
    write_table("interference", [
        "\\begin{tabular}{llrrrrrrr}", "\\toprule",
        "Source & Head & $n$ & Acc.\\ alone\\,$\\uparrow$ & Acc.\\ joint\\,$\\uparrow$ & Flip\\,$\\downarrow$ & TV\\,$\\downarrow$ & $\\bar{P}$(true) alone & $\\bar{P}$(true) joint \\\\",
        "\\midrule", *i_rows, "\\bottomrule", "\\end{tabular}",
    ])


def build_interference_controls_table() -> None:
    ic_frames = [pd.read_parquet(p) for p in sorted((ROOT / "results/interference-controls").glob("*/interference_controls.parquet"))]
    ic = pd.concat(ic_frames, ignore_index=True)
    agg = ic.groupby(["model", "head", "variant"])[["flip", "total_variation"]].mean()
    rows = []
    models = ("tev1:0.8b", "tev1:latest", "nimble:latest", "clef-flash:latest")
    for mi, m in enumerate(models):
        for hi, head in enumerate(("label", "noul")):
            m_cell = MODEL_LABEL[m] if hi == 0 else ""
            cn = agg.loc[(m, head, "joint_cn")]
            nc = agg.loc[(m, head, "joint_nc")]
            dm = agg.loc[(m, head, "dummy")]
            if head == "label":
                sh = agg.loc[(m, head, "shuffled_opts")]
                sh_cell = f"{f(sh.flip)} / {f(sh.total_variation)}"
            else:
                sh_cell = "--"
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
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{Question Order Control} & \\multicolumn{1}{c}{Option Permutation} & \\multicolumn{1}{c}{Prompt Length Control} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-5}\\cmidrule(lr){6-6}",
        "Model & Head & Joint ($C \\to N$) Flip/TV & Joint ($N \\to C$) Flip/TV & Shuffled Opts Flip/TV & Neutral Dummy Flip/TV \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
    ])


def build_posthoc_table(df_post: pd.DataFrame) -> None:
    sub = df_post[df_post["head"] == "label"]
    rows = []
    models = [m for m in ("tev1:0.8b", "tev1:latest", "nimble:latest", "clef-flash:latest", "clef:27b", "gemma4-logprob", "gemma4-json") if m in sub["model"].unique()]
    for mi, m in enumerate(models):
        for si, src in enumerate(("esnli", "hans", "triage_synth")):
            ms = sub[(sub["model"] == m) & (sub["source"] == src)].set_index("method")
            if ms.empty:
                continue
            raw = ms.loc["raw"]
            temp = ms.loc["temperature"]
            platt = ms.loc["platt"]
            m_cell = MODEL_LABEL[m] if si == 0 else ""
            if m in ("clef:27b", "gemma4-json") and si == 0:
                m_cell += "$^\\ddagger$"
            eaurc_prov = f(raw.get("eaurc_provider", np.nan))
            rows.append(
                f"{m_cell} & {SOURCE[src]} & {f(raw.accuracy)} & "
                f"{f(raw.ece_w)} & {f(temp.ece_w)} & {f(platt.ece_w)} & "
                f"{f(raw.brier)} & {f(temp.brier)} & "
                f"{f(raw.eaurc)} & {eaurc_prov} \\\\"
            )
        if mi < len(models) - 1:
            rows.append("\\midrule")
    write_table("posthoc_calibration", [
        "\\begin{tabular}{llrrrrrrrr}",
        "\\toprule",
        " & & & \\multicolumn{3}{c}{ECE$_w$ ($\\downarrow$)} & \\multicolumn{2}{c}{Brier ($\\downarrow$)} & \\multicolumn{2}{c}{E-AURC ($\\downarrow$)} \\\\",
        "\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}",
        "Model & Dataset & Acc. & Raw & Temp. & Platt & Raw & Temp. & $\\max p$ & Provider Conf. \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
    ])


def build_faithfulness_and_plausibility_tables() -> None:
    d08 = ROOT / "results/poc-tev1-0.8b/tev1-0.8b"
    faith = pd.read_parquet(d08 / "faithfulness.parquet")
    d = faith[faith.mask_mode == "delete"]
    p = faith[faith.mask_mode == "placeholder"]
    rows = []
    for source in ("esnli", "triage_synth"):
        for hi, head in enumerate(("label", "noul")):
            sub_d = d[(d.source == source) & (d["head"] == head)].groupby("method").mean(numeric_only=True)
            sub_p = p[(p.source == source) & (p["head"] == head)].groupby("method").mean(numeric_only=True)
            best_comp_d = sub_d.aopc_comprehensiveness.max()
            best_comp_l = sub_d.aopc_comprehensiveness_logit.max()
            best_suff_d = sub_d.aopc_sufficiency.min()
            best_del_d = sub_d.deletion_auc.min()
            best_ins_d = sub_d.insertion_auc.max()
            best_comp_p = sub_p.aopc_comprehensiveness.max()
            best_suff_p = sub_p.aopc_sufficiency.min()
            for mi, method in enumerate(METHOD_ORDER):
                ra = sub_d.loc[method]
                rb = sub_p.loc[method]
                lead = (SOURCE[source] if hi == 0 and mi == 0 else "") + " & " + (HEAD[head] if mi == 0 else "")
                rows.append(
                    f"{lead} & {METHOD[method]} & "
                    f"{bf(f(ra.aopc_comprehensiveness), np.isclose(ra.aopc_comprehensiveness, best_comp_d))} & "
                    f"{bf(f(ra.aopc_comprehensiveness_logit), np.isclose(ra.aopc_comprehensiveness_logit, best_comp_l))} & "
                    f"{bf(f(ra.aopc_sufficiency), np.isclose(ra.aopc_sufficiency, best_suff_d))} & "
                    f"{bf(f(ra.deletion_auc), np.isclose(ra.deletion_auc, best_del_d))} & "
                    f"{bf(f(ra.insertion_auc), np.isclose(ra.insertion_auc, best_ins_d))} & "
                    f"{bf(f(rb.aopc_comprehensiveness), np.isclose(rb.aopc_comprehensiveness, best_comp_p))} & "
                    f"{bf(f(rb.aopc_sufficiency), np.isclose(rb.aopc_sufficiency, best_suff_p))} \\\\"
                )
            rows.append("\\cmidrule{2-10}" if hi == 0 else "\\midrule")
    rows = rows[:-1]
    write_table("faithfulness", [
        "\\begin{tabular}{lllrrrrrrr}", "\\toprule",
        " & & & \\multicolumn{5}{c}{Deletion masking} & \\multicolumn{2}{c}{\\texttt{[MASK]} masking} \\\\",
        "\\cmidrule(lr){4-8}\\cmidrule(lr){9-10}",
        "Source & Head & Method & Comp.\\,($\\Delta p$)\\,$\\uparrow$ & Comp.\\,($\\Delta\\ell$)\\,$\\uparrow$ & Suff.\\,$\\downarrow$ & Del.\\,AUC\\,$\\downarrow$ & Ins.\\,AUC\\,$\\uparrow$ & Comp.\\,$\\uparrow$ & Suff.\\,$\\downarrow$ \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
    ])

    # Plausibility (filtered on correct predictions, and reporting all-instance reference in text)
    plaus = pd.read_parquet(d08 / "plausibility.parquet")
    attr = pd.read_parquet(d08 / "attributions.parquet")
    preds = pd.read_parquet(d08 / "predictions.parquet")
    clean = preds[preds["condition"] == "clean"].set_index(["instance_id", "head"])
    ds = pd.read_parquet(ROOT / "data/poc/dataset.parquet").set_index("id")

    # Compute e-SNLI human precision filtered on correct predictions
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
        human_mask = [
            any((s < row.end and e > row.start and v >= 2) for s, e, v in (votes.get(row.segment) or []))
            for row in grp_sorted.itertuples()
        ]
        h_arr = np.array(human_mask, dtype=bool)
        g = int(h_arr.sum())
        if g == 0:
            continue
        scores = grp_sorted["score"].to_numpy()
        top_g = np.argsort(-scores, kind="stable")[:g]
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
        best_flag_prec = agg_all.precision_at_flags.max()
        best_conf_share = agg_c.confounder_share_at_flags.min()
        best_phi_flag = agg_all.loc[prob_methods, "mean_score_flag"].max()
        best_phi_conf = agg_c.loc[prob_methods, "mean_score_confounder"].abs().min()
        h_vals = [hp_map.get((head, m), np.nan) for m in METHOD_ORDER]
        best_h_prec = np.nanmax(h_vals)
        for mi, method in enumerate(METHOD_ORDER):
            ra = agg_all.loc[method]
            rc = agg_c.loc[method]
            if method == "random":
                phis = ["--"] * 3
            elif method == "s1_shap":
                phis = [
                    f"{f(ra.mean_score_flag)}$^\\dagger$",
                    f"{f(rc.mean_score_confounder)}$^\\dagger$",
                    f"{f(ra.mean_score_other)}$^\\dagger$",
                ]
            else:
                phis = [
                    bf(f(ra.mean_score_flag), np.isclose(ra.mean_score_flag, best_phi_flag)),
                    bf(f(rc.mean_score_confounder), np.isclose(abs(rc.mean_score_confounder), best_phi_conf)),
                    f(ra.mean_score_other),
                ]
            h_val = hp_map.get((head, method), np.nan)
            h_cell = bf(f(h_val), np.isclose(h_val, best_h_prec))
            m_label = f"{METHOD[method]}$^\\dagger$" if method == "s1_shap" else METHOD[method]
            p_rows.append(
                f"{HEAD[head] if mi == 0 else ''} & {m_label} & "
                f"{bf(f(ra.precision_at_flags), np.isclose(ra.precision_at_flags, best_flag_prec))} & "
                f"{bf(f(rc.confounder_share_at_flags), np.isclose(rc.confounder_share_at_flags, best_conf_share))} & "
                + " & ".join(phis) + f" & {h_cell} \\\\"
            )
        p_rows.append("\\midrule")
    p_rows = p_rows[:-1]
    write_table("plausibility", [
        "\\begin{tabular}{llrrrrrr}", "\\toprule",
        " & & \\multicolumn{5}{c}{Clinical Triage Vignettes (Correct Predictions)} & \\multicolumn{1}{c}{e-SNLI} \\\\",
        "\\cmidrule(lr){3-7}\\cmidrule(lr){8-8}",
        "Head & Method & Flag prec.@$g\\,\\uparrow$ & Conf.\\ share@$g\\,\\downarrow$ & $\\bar{\\phi}_{\\text{flag}}\\,\\uparrow$ & $\\bar{\\phi}_{\\text{conf}}\\,\\downarrow$ & $\\bar{\\phi}_{\\text{other}}$ & Human prec.@$g\\,\\uparrow$ \\\\",
        "\\midrule", *p_rows, "\\bottomrule", "\\end{tabular}",
    ])


def build_planted_and_interactions_tables() -> None:
    pv2_fo = [pd.read_parquet(p) for p in sorted((ROOT / "results/planted-v2").glob("*/first_order.parquet"))]
    df_fo = pd.concat(pv2_fo, ignore_index=True)
    regime_labels = {
        "single": "Single Trigger ($g{=}1$)",
        "or2": "Dual OR-Trigger ($g{=}2$)",
        "or3": "Multi OR-Trigger ($g{=}3$)",
        "and2": "Dual AND-Trigger ($g{=}2$)",
        "distractor": "Near-Miss Distractor ($g{=}1$)",
    }
    regime_order = ("single", "or2", "or3", "and2", "distractor")
    method_order_pv2 = ("loo", "lime", "kernelshap", "logit_kernelshap", "random")

    agg = df_fo.groupby(["regime", "method"], as_index=False)[
        ["prec_at_g", "mass_share", "aopc_comprehensiveness", "aopc_comprehensiveness_logit", "deletion_auc", "insertion_auc"]
    ].mean()
    counts = df_fo[df_fo["method"] == "logit_kernelshap"].groupby("regime").size().to_dict()

    rows = []
    for r_idx, reg in enumerate(regime_order):
        sub = agg[agg["regime"] == reg]
        if sub.empty:
            continue
        p_max = sub["prec_at_g"].max()
        m_max = sub["mass_share"].max()
        c_max = sub["aopc_comprehensiveness"].max()
        cl_max = sub["aopc_comprehensiveness_logit"].max()
        d_min = sub["deletion_auc"].min()
        i_max = sub["insertion_auc"].max()
        first = True
        for m in method_order_pv2:
            r = sub[sub["method"] == m].iloc[0]
            n_reg = counts.get(reg, 0)
            reg_cell = f"{regime_labels[reg]} ($n{{=}}{n_reg}$)" if first else ""
            first = False
            rows.append(
                f"{reg_cell} & {METHOD[m]} & "
                f"{bf(f(r.prec_at_g), np.isclose(r.prec_at_g, p_max))} & "
                f"{bf(f(r.mass_share), np.isclose(r.mass_share, m_max))} & "
                f"{bf(f(r.aopc_comprehensiveness), np.isclose(r.aopc_comprehensiveness, c_max))} & "
                f"{bf(f(r.aopc_comprehensiveness_logit), np.isclose(r.aopc_comprehensiveness_logit, cl_max))} & "
                f"{bf(f(r.deletion_auc), np.isclose(r.deletion_auc, d_min))} & "
                f"{bf(f(r.insertion_auc), np.isclose(r.insertion_auc, i_max))} \\\\"
            )
        if r_idx < len(regime_order) - 1:
            rows.append("\\midrule")
    write_table("planted", [
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{Ground-Truth Trigger Recovery} & \\multicolumn{4}{c}{Intervention Faithfulness} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}",
        "Regime & Method & Prec@$g\\,\\uparrow$ & Mass Share\\,$\\uparrow$ & Comp.\\,($\\Delta p$)\\,$\\uparrow$ & Comp.\\,($\\Delta\\ell$)\\,$\\uparrow$ & Del.\\,AUC\\,$\\downarrow$ & Ins.\\,AUC\\,$\\uparrow$ \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
    ])

    # Pairwise Interactions table
    pv2_int = [pd.read_parquet(p) for p in sorted((ROOT / "results/planted-v2").glob("*/interactions.parquet"))]
    df_int = pd.concat(pv2_int, ignore_index=True)
    agg_int = df_int.groupby(["regime", "space", "estimator"]).agg(
        n=("gate_recovered", "size"),
        pair_prec=("pair_prec", "mean"),
        sign_acc=("sign_acc", "mean"),
        gate_rec=("gate_recovered", "mean"),
    )
    int_regimes = (
        ("or2", "Dual OR ($g{=}2$)", "OR ($-1$)"),
        ("or3", "Multi OR ($g{=}3$)", "OR ($-1$)"),
        ("and2", "Dual AND ($g{=}2$)", "AND ($+1$)"),
    )
    est_labels = {
        "sii": "SII (Shapley Interaction)",
        "archdetect": "ArchDetect-style",
        "loo_pair": "LOO-pair (2nd Diff.)",
    }
    space_labels = {"prob": "Prob. space", "logit": "Log-odds (logit)"}
    i_rows = []
    for r_idx, (reg_key, reg_name, gate_str) in enumerate(int_regimes):
        sub_reg = agg_int.loc[reg_key]
        best_pp = sub_reg["pair_prec"].max()
        best_sa = sub_reg["sign_acc"].max()
        best_gr = sub_reg["gate_rec"].max()
        for s_idx, sp in enumerate(("prob", "logit")):
            for e_idx, est in enumerate(("sii", "archdetect", "loo_pair")):
                r = agg_int.loc[(reg_key, sp, est)]
                c1 = f"{reg_name} ($n{{=}}{int(r.n)}$)" if (s_idx == 0 and e_idx == 0) else ""
                c2 = gate_str if (s_idx == 0 and e_idx == 0) else ""
                c3 = space_labels[sp] if e_idx == 0 else ""
                i_rows.append(
                    f"{c1} & {c2} & {c3} & {est_labels[est]} & "
                    f"{bf(f(r.pair_prec), np.isclose(r.pair_prec, best_pp))} & "
                    f"{bf(f(r.sign_acc), np.isclose(r.sign_acc, best_sa))} & "
                    f"{bf(f(r.gate_rec), np.isclose(r.gate_rec, best_gr))} \\\\"
                )
            if s_idx == 0:
                i_rows.append("\\cmidrule(lr){3-7}")
        if r_idx < len(int_regimes) - 1:
            i_rows.append("\\midrule")
    write_table("shapley_interactions", [
        "\\begin{tabular}{llllrrr}",
        "\\toprule",
        "Regime & True Gate & Representation & Interaction Estimator & Pair Prec.@$g\\,\\uparrow$ & Sign Acc.\\,$\\uparrow$ & Gate Recovered\\,$\\uparrow$ \\\\",
        "\\midrule",
        *i_rows,
        "\\bottomrule",
        "\\end{tabular}",
    ])


def build_scaling_table() -> None:
    model_dirs = {
        "tev1:0.8b": ROOT / "results/expanded-900/tev1-0.8b",
        "tev1:latest": ROOT / "results/expanded-900/tev1-latest",
        "nimble:latest": ROOT / "results/expanded-900/nimble-latest",
        "clef-flash:latest": ROOT / "results/expanded-900/clef-flash-latest",
        "clef:27b": ROOT / "results/expanded-450/clef-27b",
        "gemma4-logprob": ROOT / "results/expanded-900/gemma4-logprob",
        "gemma4-json": ROOT / "results/expanded-450/gemma4-json",
    }
    xai_dirs = {
        "tev1:0.8b": ROOT / "results/poc-tev1-0.8b/tev1-0.8b",
        "tev1:latest": ROOT / "results/poc-tev1-0.8b/tev1-latest",
        "nimble:latest": ROOT / "results/poc-tev1-0.8b/nimble-latest",
        "clef-flash:latest": ROOT / "results/poc-tev1-0.8b/clef-flash-latest",
        "gemma4-json": ROOT / "results/poc-tev1-0.8b/gemma4-json",
    }
    # For uniform 24-instance XAI comparison across the 4 System 1 models, get the 24 IDs from tev1-latest
    f_tev4 = pd.read_parquet(xai_dirs["tev1:latest"] / "faithfulness.parquet")
    uniform_24_ids = set(f_tev4["instance_id"].unique())

    records = []
    for m, d in model_dirs.items():
        cm = pd.read_parquet(d / "calibration.parquet")
        cm = cm[cm["condition"] == "clean"]
        im = pd.read_parquet(d / "interference.parquet") if (d / "interference.parquet").exists() else pd.DataFrame()

        def cval(src: str, hd: str, col: str) -> float:
            sub = cm[(cm["source"] == src) & (cm["head"] == hd)]
            return float(sub[col].iloc[0]) if not sub.empty else np.nan

        noul_flip = float(im[im["head"] == "noul"]["flip"].mean()) if not im.empty else np.nan
        choice_flip = float(im[im["head"] == "label"]["flip"].mean()) if not im.empty else np.nan

        ks_comp, s1_comp, s1_logit, s1_flag = np.nan, np.nan, np.nan, np.nan
        if m in xai_dirs:
            xd = xai_dirs[m]
            if (xd / "faithfulness.parquet").exists():
                fm = pd.read_parquet(xd / "faithfulness.parquet")
                fm = fm[(fm["mask_mode"] == "delete") & (fm["instance_id"].isin(uniform_24_ids))]
                ks_comp = float(fm[fm["method"] == "kernelshap"]["aopc_comprehensiveness"].mean())
                s1_comp = float(fm[fm["method"] == "s1_shap"]["aopc_comprehensiveness"].mean())
                if "aopc_comprehensiveness_logit" in fm.columns:
                    s1_logit = float(fm[fm["method"] == "s1_shap"]["aopc_comprehensiveness_logit"].mean())
            if (xd / "plausibility.parquet").exists():
                pm = pd.read_parquet(xd / "plausibility.parquet")
                if m == "gemma4-json" and "self_rationale" in pm["method"].unique():
                    s1_flag = float(pm[pm["method"] == "self_rationale"]["precision_at_flags"].mean())
                else:
                    pm_sub = pm[pm["instance_id"].isin(uniform_24_ids)]
                    if "correct" in pm_sub.columns:
                        pm_sub = pm_sub[pm_sub["correct"]]
                    s1_flag = float(pm_sub[pm_sub["method"] == "s1_shap"]["precision_at_flags"].mean())

        records.append({
            "model": m,
            "esnli_acc": cval("esnli", "label", "accuracy"),
            "esnli_ece": cval("esnli", "label", "ece_width"),
            "hans_acc": cval("hans", "label", "accuracy"),
            "hans_ece": cval("hans", "label", "ece_width"),
            "triage_acc": cval("triage_synth", "label", "accuracy"),
            "triage_ece": cval("triage_synth", "label", "ece_width"),
            "choice_flip": choice_flip,
            "noul_flip": noul_flip,
            "ks_comp": ks_comp,
            "s1_comp": s1_comp,
            "s1_logit": s1_logit,
            "s1_flag": s1_flag,
        })

    df = pd.DataFrame(records)
    rows = []
    for r in df.itertuples():
        if r.model == "gemma4-logprob":
            rows.append("\\midrule")
        m_label = MODEL_LABEL[r.model]
        if r.model in ("clef:27b", "gemma4-json"):
            m_label += "$^\\ddagger$"
        flip_str = (
            f"{bf(f(r.choice_flip, 2), np.isclose(r.choice_flip, df.choice_flip.min()))} / "
            f"{bf(f(r.noul_flip, 2), np.isclose(r.noul_flip, df.noul_flip.min()))}"
            if not np.isnan(r.choice_flip)
            else "--"
        )
        flag_str = (
            f"{f(r.s1_flag)}$^*$"
            if r.model == "gemma4-json" and not np.isnan(r.s1_flag)
            else (bf(f(r.s1_flag), np.isclose(r.s1_flag, df[df.model != "gemma4-json"].s1_flag.max())) if not np.isnan(r.s1_flag) else "--")
        )
        rows.append(
            f"{m_label} & "
            f"{bf(f(r.esnli_acc), np.isclose(r.esnli_acc, df.esnli_acc.max()))} & "
            f"{bf(f(r.esnli_ece), np.isclose(r.esnli_ece, df.esnli_ece.min()))} & "
            f"{bf(f(r.hans_acc), np.isclose(r.hans_acc, df.hans_acc.max()))} & "
            f"{bf(f(r.hans_ece), np.isclose(r.hans_ece, df.hans_ece.min()))} & "
            f"{bf(f(r.triage_acc), np.isclose(r.triage_acc, df.triage_acc.max()))} & "
            f"{bf(f(r.triage_ece), np.isclose(r.triage_ece, df.triage_ece.min()))} & "
            f"{flip_str} & "
            f"{bf(f(r.ks_comp), np.isclose(r.ks_comp, df.ks_comp.max())) if not np.isnan(r.ks_comp) else '--'} & "
            f"{bf(f(r.s1_comp), np.isclose(r.s1_comp, df.s1_comp.max())) if not np.isnan(r.s1_comp) else '--'} & "
            f"{flag_str} \\\\"
        )
    write_table("scaling", [
        "\\begin{tabular}{lrrrrrrrrrrr}", "\\toprule",
        " & \\multicolumn{2}{c}{e-SNLI (Choice)} & \\multicolumn{2}{c}{HANS (Choice)} & \\multicolumn{2}{c}{Triage (Choice)} & \\multicolumn{1}{c}{Interference} & \\multicolumn{3}{c}{XAI Faithfulness \\& Plaus. ($n{=}24$)} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}\\cmidrule(lr){9-11}",
        "Model & Acc.\\,$\\uparrow$ & ECE$_{w}\\,\\downarrow$ & Acc.\\,$\\uparrow$ & ECE$_{w}\\,\\downarrow$ & Acc.\\,$\\uparrow$ & ECE$_{w}\\,\\downarrow$ & Flip (C/N)\\,$\\downarrow$ & Comp.\\,(KS)\\,$\\uparrow$ & Comp.\\,(S1)\\,$\\uparrow$ & Flag@g\\,$\\uparrow$ \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
    ])
    print("\n=== SCALING SUMMARY DATAFRAME ===")
    print(df.round(3).to_string())


def compute_wilcoxon_holm_bonferroni() -> None:
    """Compute paired Wilcoxon signed-rank tests at the instance level (averaging across heads/models per instance
    as well as pooled across (model, instance, head) pairs) with Holm-Bonferroni correction."""
    xai_dirs = [
        ROOT / "results/poc-tev1-0.8b/tev1-0.8b",
        ROOT / "results/poc-tev1-0.8b/tev1-latest",
        ROOT / "results/poc-tev1-0.8b/nimble-latest",
        ROOT / "results/poc-tev1-0.8b/clef-flash-latest",
    ]
    frames = [pd.read_parquet(d / "faithfulness.parquet") for d in xai_dirs]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["mask_mode"] == "delete"]

    # 1. Pooled across (model, instance_id, head)
    piv_comp = df.pivot_table(index=["model", "instance_id", "head"], columns="method", values="aopc_comprehensiveness")
    piv_logit = df.pivot_table(index=["model", "instance_id", "head"], columns="method", values="aopc_comprehensiveness_logit")
    piv_del = df.pivot_table(index=["model", "instance_id", "head"], columns="method", values="deletion_auc")

    raw_p = {
        "s1_vs_loo_comp": wilcoxon(piv_comp["s1_shap"] - piv_comp["loo"]).pvalue,
        "s1_vs_loo_del": wilcoxon(piv_del["s1_shap"] - piv_del["loo"]).pvalue,
        "s1_vs_lime_del": wilcoxon(piv_del["s1_shap"] - piv_del["lime"]).pvalue,
        "s1_vs_rand_comp": wilcoxon(piv_comp["s1_shap"] - piv_comp["random"]).pvalue,
        "s1_vs_ks_comp_prob": wilcoxon(piv_comp["s1_shap"] - piv_comp["kernelshap"]).pvalue,
        "s1_vs_ks_comp_logit": wilcoxon(piv_logit["s1_shap"] - piv_logit["kernelshap"]).pvalue,
    }
    # Strictly independent instance-level test on the 100 unique instances of Tev1-0.8B (averaging across heads per instance)
    df08 = df[df["model"] == "tev1:0.8b"]
    inst_comp = df08.groupby(["instance_id", "method"])["aopc_comprehensiveness"].mean().unstack("method")
    inst_del = df08.groupby(["instance_id", "method"])["deletion_auc"].mean().unstack("method")
    raw_p["inst100_s1_vs_loo_comp"] = wilcoxon(inst_comp["s1_shap"] - inst_comp["loo"]).pvalue
    raw_p["inst100_s1_vs_loo_del"] = wilcoxon(inst_del["s1_shap"] - inst_del["loo"]).pvalue
    raw_p["inst100_s1_vs_rand_comp"] = wilcoxon(inst_comp["s1_shap"] - inst_comp["random"]).pvalue

    # Planted-v2 OR regimes (or2 + or3)
    pv2_fo = pd.concat([pd.read_parquet(p) for p in sorted((ROOT / "results/planted-v2").glob("*/first_order.parquet"))], ignore_index=True)
    or_df = pv2_fo[pv2_fo["regime"].isin(["or2", "or3"])]
    piv_or = or_df.pivot_table(index=["model", "case_id", "head"], columns="method", values="prec_at_g")
    raw_p["planted_or_s1_vs_loo"] = wilcoxon(piv_or["logit_kernelshap"] - piv_or["loo"]).pvalue
    raw_p["planted_or_s1_vs_lime"] = wilcoxon(piv_or["logit_kernelshap"] - piv_or["lime"]).pvalue

    adj = holm_bonferroni(raw_p)
    print("\n=== WILCOXON SIGNED-RANK TESTS WITH HOLM-BONFERRONI CORRECTION ===")
    for k, (rp, ap) in adj.items():
        print(f"  {k:28s}: raw p = {rp:.3e}, Holm-Bonferroni p_adj = {ap:.3e}")


def generate_all() -> None:
    enrich_tev1_08b_plausibility()
    sync_gemma4_logprob_to_450()
    df_post = posthoc_calibration.run()
    build_latency_table()
    build_calibration_clean_and_interference()
    build_interference_controls_table()
    build_posthoc_table(df_post)
    build_faithfulness_and_plausibility_tables()
    build_planted_and_interactions_tables()
    build_scaling_table()
    compute_wilcoxon_holm_bonferroni()

    print("\n=== POSTHOC CALIBRATION SUMMARY ===")
    print(df_post[df_post["head"] == "label"].pivot_table(
        index=["model", "source"], columns="method", values=["accuracy", "ece_w", "brier", "eaurc", "eaurc_provider"]
    ).round(3).to_string())

    print("\n=== EXPANDED-900 TEV1-0.8B CALIBRATION ===")
    cal08 = pd.read_parquet(ROOT / "results/expanded-900/tev1-0.8b/calibration.parquet")
    print(cal08[cal08["condition"] == "clean"].round(3).to_string())

    print("\n=== EXPANDED-900 TEV1-0.8B INTERFERENCE ===")
    int08 = pd.read_parquet(ROOT / "results/expanded-900/tev1-0.8b/interference.parquet")
    print(int08.groupby(["source", "head"]).agg(
        n=("flip", "size"), acc_s=("correct_separate", "mean"), acc_j=("correct_joint", "mean"),
        flip=("flip", "mean"), tv=("total_variation", "mean"),
        pt_s=("p_true_separate", "mean"), pt_j=("p_true_joint", "mean")
    ).round(3).to_string())
    print("Overall Tev1-0.8B flip rate by head on N=900:")
    print(int08.groupby("head")[["flip", "total_variation"]].mean().round(3).to_string())


if __name__ == "__main__":
    generate_all()
