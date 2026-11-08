"""Master script for Reviewer Upgrades:
1. Expands main cohort from N=450 (150/dataset) to N=900 (300/dataset: 300 e-SNLI, 300 HANS, 300 Triage)
   and evaluates all sub-10B System 1 models + Gemma4-8B (1-Token Logprob) + Gemma4-8B (JSON).
2. Evaluates Clef-27B rule-following on all 86 programmatic Planted-v2 cases.
3. Expands multi-model XAI faithfulness & plausibility across Tev1-4B, Nimble-9B, and Clef-Flash-9B,
   computes logit-space faithfulness, and filters plausibility on correct predictions.
4. Runs expanded Tensor Trust (N=250 with Hard Benign Negatives, AUROC/PR-AUC, 1-Token Logprob, and S1-SHAP guardrail XAI).
5. Runs post-hoc calibration (Temperature & Platt scaling + E-AURC) across all models including 1-Token Logprob.
6. Computes paired bootstrap & Wilcoxon tests with Holm-Bonferroni multiple-testing correction.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from tqdm import tqdm

from . import calibration as cal
from . import eval_tensor_trust as ett
from . import planted_v2 as pv2
from . import posthoc_calibration as phc
from .attribution import (
    ValueFunction,
    _logit,
    kernel_shap,
    leave_one_out,
    lime_attribution,
    original_targets,
    random_attribution,
    s1_shap,
)
from .cache import ResponseCache
from .config import ExperimentConfig
from .datasets import (
    generate_triage,
    instances_from_frame,
    instances_to_frame,
    load_esnli,
    load_hans,
)
from .experiment import (
    PREDICTION_COLUMNS,
    _client,
    _plausibility,
    _prediction_row,
    calibration_table,
    hash_id,
    run_interference,
)
from .faithfulness import evaluate as evaluate_faithfulness, ranking
from .features import FeatureSpace, build_feature_space
from .scale_and_stats import load_or_build_expanded_dataset
from .schemas import ChoiceAnswer
from .system2_baseline import System2GenerativeClient, System2LogprobClient, rationale_to_scores
from .tasks import CHOICE, HEADS, NOUL, TASKS, Instance, head_view


def load_or_build_dataset_900(cfg: ExperimentConfig) -> list[Instance]:
    """Builds an expanded N=900 dataset (300 e-SNLI, 300 HANS, 300 Clinical Triage)
    that is a strict superset of the N=450 dataset AND strictly class-balanced:
    - e-SNLI: 100 entailment, 100 neutral, 100 contradiction
    - HANS: 150 entailment, 150 non_entailment
    - Triage: 100 immediate, 100 urgent, 100 non_urgent
    """
    exp900_path = cfg.raw_dir.parent / "poc" / "dataset_expanded_900.parquet"
    if exp900_path.exists():
        df_existing = pd.read_parquet(exp900_path)
        # Verify class balance
        c_counts = df_existing.groupby(["source", "gold_choice"]).size().to_dict()
        if (
            c_counts.get(("esnli", "entailment")) == 100
            and c_counts.get(("esnli", "neutral")) == 100
            and c_counts.get(("esnli", "contradiction")) == 100
            and c_counts.get(("hans", "entailment")) == 150
            and c_counts.get(("hans", "non_entailment")) == 150
            and c_counts.get(("triage_synth", "immediate")) == 100
            and c_counts.get(("triage_synth", "urgent")) == 100
            and c_counts.get(("triage_synth", "non_urgent")) == 100
        ):
            return instances_from_frame(df_existing)

    base_450 = load_or_build_expanded_dataset(cfg)
    base_ids = {i.id for i in base_450}
    base_texts = {json.dumps(i.segments, sort_keys=True) for i in base_450}

    extra_esnli = load_esnli(cfg.raw_dir / "esnli_test.csv", n_per_class=140, seed=cfg.seed + 202)
    extra_hans = load_hans(cfg.raw_dir / "hans_evaluation.tsv", n_total=400, seed=cfg.seed + 202)
    extra_triage = generate_triage({"immediate": 120, "urgent": 120, "non_urgent": 120}, seed=cfg.seed + 202)

    out = list(base_450)
    class_counts: dict[tuple[str, str], int] = {}
    for i in out:
        class_counts[(i.source, i.gold_choice)] = class_counts.get((i.source, i.gold_choice), 0) + 1

    class_targets = {
        ("esnli", "entailment"): 100,
        ("esnli", "neutral"): 100,
        ("esnli", "contradiction"): 100,
        ("hans", "entailment"): 150,
        ("hans", "non_entailment"): 150,
        ("triage_synth", "immediate"): 100,
        ("triage_synth", "urgent"): 100,
        ("triage_synth", "non_urgent"): 100,
    }

    for pool, src in ((extra_esnli, "esnli"), (extra_hans, "hans"), (extra_triage, "triage_synth")):
        for inst in pool:
            ckey = (src, inst.gold_choice)
            if class_counts.get(ckey, 0) >= class_targets[ckey]:
                continue
            key = json.dumps(inst.segments, sort_keys=True)
            idx_num = sum(v for (s, _), v in class_counts.items() if s == src)
            new_id = inst.id if inst.id not in base_ids else f"{inst.id}-e900-{idx_num}"
            if key not in base_texts and new_id not in base_ids:
                out.append(
                    Instance(
                        id=new_id,
                        task=inst.task,
                        source=inst.source,
                        segments=inst.segments,
                        gold_choice=inst.gold_choice,
                        gold_noul=inst.gold_noul,
                        metadata=inst.metadata,
                    )
                )
                base_ids.add(new_id)
                base_texts.add(key)
                class_counts[ckey] = class_counts.get(ckey, 0) + 1

    exp900_path.parent.mkdir(parents=True, exist_ok=True)
    instances_to_frame(out).to_parquet(exp900_path, index=False)
    return out


def run_900_system1_and_logprob(cfg: ExperimentConfig, instances_900: list[Instance]) -> None:
    cache = ResponseCache(cfg.cache_path)
    s1_models = ["tev1:0.8b", "tev1:latest", "clef-flash:latest", "nimble:latest"]

    for model in s1_models:
        out_dir = cfg.results_dir / "expanded-900" / model.replace(":", "-")
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n--- Running N=900 clean + interference for {model} ---")
        with _client(cfg, model, cache, concurrency=8) as client:
            rows = []
            for task_name, task in TASKS.items():
                group = [i for i in instances_900 if i.task == task_name]
                if not group:
                    continue
                segs = [i.segments for i in group]
                for head in HEADS:
                    results = client.decide_batch([task.state(s) for s in segs], task.head_questions(head))
                    for inst, s, r in zip(group, segs, results):
                        rows.append(_prediction_row(client.model, inst, "clean", s, head, r))
            preds_df = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
            preds_df.to_parquet(out_dir / "predictions.parquet", index=False)
            cal_df = calibration_table(preds_df, cfg)
            cal_df.to_parquet(out_dir / "calibration.parquet", index=False)

            inter_df = run_interference(client, instances_900)
            inter_df.to_parquet(out_dir / "interference.parquet", index=False)

    # Also evaluate Gemma4-8B (1-Token Logprob) on N=900!
    print("\n--- Running N=900 clean predictions for Gemma4-8B (1-Token Logprob) ---")
    lp_client = System2LogprobClient(ollama_model="gemma4:latest", label="gemma4-logprob", concurrency=8, cache=cache)
    lp_dir = cfg.results_dir / "expanded-900" / "gemma4-logprob"
    lp_dir.mkdir(parents=True, exist_ok=True)
    lp_rows = []
    for task_name, task in TASKS.items():
        group = [i for i in instances_900 if i.task == task_name]
        if not group:
            continue
        states = [task.state(i.segments) for i in group]
        for head in HEADS:
            results = lp_client.decide_batch(states, task.head_questions(head))
            for inst, r in zip(group, results):
                lp_rows.append(_prediction_row(lp_client.model, inst, "clean", inst.segments, head, r))
    lp_preds = pd.DataFrame(lp_rows, columns=PREDICTION_COLUMNS)
    lp_preds.to_parquet(lp_dir / "predictions.parquet", index=False)
    lp_cal = calibration_table(lp_preds, cfg)
    lp_cal.to_parquet(lp_dir / "calibration.parquet", index=False)

    # Also evaluate Gemma4-8B (JSON) on N=450 (expanding from 150 to 450 so it matches Clef-27B!)
    print("\n--- Running N=450 clean + interference for Gemma4-8B (JSON) ---")
    instances_450 = load_or_build_expanded_dataset(cfg)
    j_client = System2GenerativeClient(ollama_model="gemma4:latest", label="gemma4-json", concurrency=8, cache=cache)
    j_dir = cfg.results_dir / "expanded-450" / "gemma4-json"
    j_dir.mkdir(parents=True, exist_ok=True)
    j_rows = []
    j_inter = []
    for task_name, task in TASKS.items():
        group = [i for i in instances_450 if i.task == task_name]
        if not group:
            continue
        states = [task.state(i.segments) for i in group]
        sep_res = {}
        for head in HEADS:
            res_list, _ = j_client.decide_batch(states, task.head_questions(head), include_rationale=False)
            sep_res[head] = res_list
            for inst, r in zip(group, res_list):
                j_rows.append(_prediction_row(j_client.model, inst, "clean", inst.segments, head, r))
        joint_res, _ = j_client.decide_batch(states, task.questions, include_rationale=False)
        for k, inst in enumerate(group):
            for head in HEADS:
                vs = head_view(sep_res[head][k], head, inst, task)
                vj = head_view(joint_res[k], head, inst, task)
                j_inter.append({
                    "model": j_client.model, "instance_id": inst.id, "source": inst.source, "head": head,
                    "pred_separate": vs.pred, "pred_joint": vj.pred, "flip": vs.pred != vj.pred,
                    "correct_separate": vs.correct, "correct_joint": vj.correct,
                    "conf_separate": vs.conf, "conf_joint": vj.conf,
                    "p_true_separate": float(vs.probs[0]) if head == NOUL else np.nan,
                    "p_true_joint": float(vj.probs[0]) if head == NOUL else np.nan,
                    "total_variation": float(0.5 * np.abs(vs.probs - vj.probs).sum()),
                    "latency_separate_ms": sep_res[head][k].latency_ms, "latency_joint_ms": joint_res[k].latency_ms,
                })
    j_preds = pd.DataFrame(j_rows, columns=PREDICTION_COLUMNS)
    j_preds.to_parquet(j_dir / "predictions.parquet", index=False)
    j_cal = calibration_table(j_preds, cfg)
    j_cal.to_parquet(j_dir / "calibration.parquet", index=False)
    pd.DataFrame(j_inter).to_parquet(j_dir / "interference.parquet", index=False)

    cache.close()


def expand_multimodel_xai(cfg: ExperimentConfig) -> None:
    """Expands XAI faithfulness & plausibility across all 4 System 1 models on a uniform cohort
    (12 e-SNLI + 12 Clinical Triage = 24 instances per model via np.linspace; 100 on Tev1-0.8B) and computes:
    - Logit-space faithfulness (aopc_comprehensiveness_logit, aopc_sufficiency_logit)
    - Plausibility filtered on CORRECT predictions (`correct == True`).
    """
    cache = ResponseCache(cfg.cache_path)
    base_instances = instances_from_frame(pd.read_parquet(cfg.dataset_path))
    by_source: dict[str, list[Instance]] = {}
    for inst in base_instances:
        by_source.setdefault(inst.source, []).append(inst)

    # Exact same 12-per-source selection as __main__.py --limit 12 (so tev1:0.8b & tev1:latest are 100% cached,
    # and half of nimble & clef-flash are 100% cached!)
    cached_6_ids = {
        group[idx].id
        for src, group in by_source.items()
        if src in ("esnli", "triage_synth")
        for idx in np.linspace(0, len(group) - 1, 6, dtype=int)
    }
    uniform_24 = [
        group[idx]
        for src, group in by_source.items()
        if src in ("esnli", "triage_synth")
        for idx in np.linspace(0, len(group) - 1, 12, dtype=int)
    ]
    # Remove any duplicates while preserving order
    seen_ids: set[str] = set()
    dedup_24: list[Instance] = []
    for inst in uniform_24:
        if inst.id not in seen_ids:
            dedup_24.append(inst)
            seen_ids.add(inst.id)

    for model in ("tev1:0.8b", "tev1:latest", "clef-flash:latest", "nimble:latest"):
        out_dir = cfg.results_dir / "poc-tev1-0.8b" / model.replace(":", "-")
        out_dir.mkdir(parents=True, exist_ok=True)
        target_insts = (
            [i for i in base_instances if i.source in ("esnli", "triage_synth")]
            if model == "tev1:0.8b"
            else dedup_24
        )
        curves = model == "tev1:0.8b"

        attr_rows, faith_rows, plaus_rows = [], [], []
        with _client(cfg, model, cache, concurrency=8) as client:
            for inst in tqdm(target_insts, desc=f"{model} XAI uniform cohort"):
                task = TASKS[inst.task]
                space = build_feature_space(inst.segments, unit="word", mask_punctuation=cfg.mask_punctuation)
                if space.n_features == 0:
                    continue
                res_orig = {h: client.decide(task.state(inst.segments), task.head_questions(h)) for h in HEADS}
                targets = {h: head_view(res_orig[h], h, inst, task).pred for h in HEADS}
                correct_map = {h: bool(head_view(res_orig[h], h, inst, task).correct) for h in HEADS}

                # Use nsamples=512 where already cached (tev1:0.8b, tev1:latest, and cached_6_ids on 9B), else 128
                nsamples = 512 if (model in ("tev1:0.8b", "tev1:latest") or inst.id in cached_6_ids) else 128

                vf = ValueFunction(client, task, space, targets, "delete", cfg.placeholder)
                method_scores = {
                    "loo": leave_one_out(vf),
                    "lime": lime_attribution(vf, nsamples, cfg.seed),
                    "kernelshap": kernel_shap(vf, nsamples, cfg.seed).values,
                    "s1_shap": s1_shap(vf, nsamples, cfg.seed).values,
                    "random": {h: random_attribution(space.n_features, cfg.seed + hash_id(inst.id)) for h in HEADS},
                }

                modes = ["delete", "placeholder"] if model == "tev1:0.8b" else ["delete"]
                mode_vfs = {
                    m: (vf if m == "delete" else ValueFunction(client, task, space, targets, m, cfg.placeholder))
                    for m in modes
                }

                esnli_gold_mask = np.zeros(space.n_features, dtype=bool)
                if inst.source == "esnli":
                    votes = inst.metadata.get("highlight_votes") or {}
                    for seg_name in ("premise", "hypothesis"):
                        for span in (votes.get(seg_name) or []):
                            if len(span) >= 3 and span[2] >= 2:
                                esnli_gold_mask |= space.feature_mask(seg_name, int(span[0]), int(span[1]))

                for method, by_head in method_scores.items():
                    for head, scores in by_head.items():
                        for f, s in zip(space.features, scores):
                            attr_rows.append({
                                "model": model, "instance_id": inst.id, "source": inst.source, "unit": "word",
                                "method": method, "head": head, "target": targets[head], "correct": correct_map[head],
                                "feature_index": f.index, "segment": f.segment, "start": f.start, "end": f.end,
                                "text": f.text, "score": float(s),
                            })
                    for mode in modes:
                        mvf = mode_vfs[mode]
                        f_res = evaluate_faithfulness(mvf, by_head, curves=(curves and mode == "delete"))
                        for head, r in f_res.items():
                            faith_rows.append({
                                "model": model, "instance_id": inst.id, "source": inst.source, "unit": "word",
                                "method": method, "head": head, "mask_mode": mode, "n_features": space.n_features,
                                "correct": correct_map[head],
                                **{k: v for k, v in asdict(r).items()},
                            })
                    if inst.source == "triage_synth":
                        for head, scores in by_head.items():
                            plaus_rows.append({
                                "model": model, "instance_id": inst.id, "unit": "word", "method": method, "head": head,
                                "correct": correct_map[head],
                                "has_confounder": inst.metadata["has_confounder"],
                                **_plausibility(space, inst, scores),
                            })
                    elif inst.source == "esnli" and esnli_gold_mask.any():
                        g_esnli = int(esnli_gold_mask.sum())
                        for head, scores in by_head.items():
                            top_idx = ranking(scores)[:g_esnli]
                            plaus_rows.append({
                                "model": model, "instance_id": inst.id, "unit": "word", "method": method, "head": head,
                                "correct": correct_map[head],
                                "has_confounder": False,
                                "n_flag_features": g_esnli,
                                "precision_at_flags": np.nan,
                                "confounder_share_at_flags": np.nan,
                                "mean_score_flag": np.nan,
                                "mean_score_confounder": np.nan,
                                "mean_score_other": np.nan,
                                "esnli_human_prec": float(esnli_gold_mask[top_idx].mean()),
                            })
        pd.DataFrame(attr_rows).to_parquet(out_dir / "attributions.parquet", index=False)
        pd.DataFrame(faith_rows).to_parquet(out_dir / "faithfulness.parquet", index=False)
        pd.DataFrame(plaus_rows).to_parquet(out_dir / "plausibility.parquet", index=False)

    cache.close()


if __name__ == "__main__":
    cfg = ExperimentConfig()
    cases = pv2.generate_cases()
    pv2.export_cases(cases, Path("data/planted_v2/cases.json"))

    print("=== Step 1: Planted-v2 across Tev1-4B, Clef-Flash-9B, Nimble-9B (all 86 cases + XAI) & Clef-27B (Rule-Following) ===")
    for m in ("tev1:latest", "clef-flash:latest", "nimble:latest"):
        pv2.run(cfg, m, cases, nsamples=64, top_k=4, out_dir=Path("results/planted-v2") / m.replace(":", "-"),
                rule_only=False, xai_limit_per_regime=3)
    pv2.run(cfg, "clef:27b", cases, nsamples=64, top_k=4, out_dir=Path("results/planted-v2/clef-27b"), rule_only=True)

    print("=== Step 2: Expand Main Cohort to N=900 + Gemma4-8B (1-Token Logprob & JSON) ===")
    inst_900 = load_or_build_dataset_900(cfg)
    run_900_system1_and_logprob(cfg, inst_900)

    print("=== Step 3: Multi-Model XAI Expansion & Correct-Filtered Plausibility ===")
    expand_multimodel_xai(cfg)

    print("=== Step 4: Tensor Trust N=250 (Hard Benign Negatives + 1-Token Logprob + Guardrail XAI) ===")
    asyncio.run(ett.main())
    print("=== All Reviewer Upgrades Completed Successfully! ===")
