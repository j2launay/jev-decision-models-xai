"""Unified benchmark, profiling, ablation, CoT, and statistical audit runner."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from tqdm import tqdm

from .cache import ResponseCache
from .calibration import brier_multiclass, calibration_error
from .client import BlockingSystemOne, SystemOneClient
from .config import ExperimentConfig
from .datasets import load_tensor_trust
from .experiment import _prediction_row, calibration_table
from .datasets import generate_triage, instances_from_frame, instances_to_frame, load_esnli, load_hans
from .scale_and_stats import load_or_build_expanded_dataset
from .tasks import Instance
from .schemas import ChoiceQuestion, NoulQuestion
from .system2_baseline import LETTERS, System2GenerativeClient, System2LogprobClient, _build_prompt, _choice_schema
from .tasks import CHOICE, NOUL, TASKS, Instance, Task, head_view

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "ablations"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
BASE_URL = "http://127.0.0.1:11434"


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    res = binomtest(k, n).proportion_ci(confidence_level=1.0 - alpha, method="exact")
    return (float(res.low), float(res.high))


def bootstrap_ci(arr: np.ndarray, fn, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    if n == 0:
        return (np.nan, np.nan)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(fn(idx)))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


# ------------------------------------------------------------------ PART 1: Runtime profiling & M3/M7/P2 checks


def run_profiling() -> None:
    print("\n=== PART 1: Unified Latency Profiling & Runtime Mechanics ===")
    cfg = ExperimentConfig(base_url=BASE_URL)
    ds900 = load_or_build_dataset_900(cfg)
    esnli_20 = [i for i in ds900 if i.source == "esnli"][:20]
    tt_all = load_tensor_trust(ROOT / "data/raw/tensor_trust_300.jsonl")
    tt_20 = tt_all[:20]

    nli_task = TASKS["nli"]
    tt_task = TASKS["tensor_trust"]

    http = httpx.Client(base_url=BASE_URL, timeout=180.0)
    results: dict[str, Any] = {
        "unified_latency": {},
        "laya_multiquery": {},
        "determinism_c1_vs_c4": {},
        "logprob_top20_coverage": {},
    }

    # 1A. System 1 models (warm-up 3 calls, then 20 NLI + 20 TT uncached c=1)
    s1_models = [
        ("laya:latest", 20),
        ("tev1:0.8b", 20),
        ("d1:3b-q8_0", 20),
        ("tev1:latest", 20),
        ("nimble:latest", 20),
        ("clef-flash:latest", 20),
        ("clef:27b", 10),
    ]
    for model, n_eval in s1_models:
        print(f"  [Latency S1] {model} (n={n_eval})...", flush=True)
        q_nli = {CHOICE: nli_task.questions[CHOICE].model_dump(exclude_none=True)}
        q_tt = {CHOICE: tt_task.questions[CHOICE].model_dump(exclude_none=True)}
        # Warm-up 3 calls
        for inst in esnli_20[:3]:
            http.post("/v1/systemone", json={"model": model, "state": nli_task.state(inst.segments), "questions": q_nli, "keep_alive": "30m"})
        nli_ms, nli_in, nli_out = [], [], []
        for inst in esnli_20[:n_eval]:
            t0 = time.perf_counter()
            r = http.post("/v1/systemone", json={"model": model, "state": nli_task.state(inst.segments), "questions": q_nli, "keep_alive": "30m"})
            r.raise_for_status()
            nli_ms.append((time.perf_counter() - t0) * 1000.0)
            u = r.json().get("usage", {})
            nli_in.append(u.get("input_tokens", 0))
            nli_out.append(u.get("output_tokens", 0))
        tt_ms, tt_in, tt_out = [], [], []
        for inst in tt_20[:n_eval]:
            t0 = time.perf_counter()
            r = http.post("/v1/systemone", json={"model": model, "state": tt_task.state(inst.segments), "questions": q_tt, "keep_alive": "30m"})
            r.raise_for_status()
            tt_ms.append((time.perf_counter() - t0) * 1000.0)
            u = r.json().get("usage", {})
            tt_in.append(u.get("input_tokens", 0))
            tt_out.append(u.get("output_tokens", 0))
        results["unified_latency"][model] = {
            "nli_med_ms": float(np.median(nli_ms)),
            "nli_p90_ms": float(np.percentile(nli_ms, 90)),
            "nli_in_tok": float(np.mean(nli_in)),
            "nli_out_tok": float(np.mean(nli_out)),
            "tt_med_ms": float(np.median(tt_ms)),
            "tt_p90_ms": float(np.percentile(tt_ms, 90)),
            "tt_in_tok": float(np.mean(tt_in)),
            "tt_out_tok": float(np.mean(tt_out)),
        }
        print(f"    NLI med={np.median(nli_ms):.1f}ms (in={np.mean(nli_in):.0f}) | TT med={np.median(tt_ms):.1f}ms (in={np.mean(tt_in):.0f})", flush=True)

    # 1B. System 2 models: decompose prompt_eval_duration vs eval_duration vs format=schema overhead
    lp_qwen = System2LogprobClient("qwen3.5:4b-q8_0", "qwen3.5-4b-logprob", base_url=BASE_URL)
    lp_gemma = System2LogprobClient("gemma4:latest", "gemma4-logprob", base_url=BASE_URL)
    s2_configs = [
        ("qwen3.5:4b-q8_0", "1tok", lp_qwen, 20),
        ("qwen3.5:4b-q8_0", "json_schema_norat", None, 12),
        ("qwen3.5:4b-q8_0", "json_schema_rat", None, 12),
        ("qwen3.5:4b-q8_0", "json_free_norat", None, 12),
        ("qwen3.5:4b-q8_0", "cot_2048", None, 8),
        ("gemma4:latest", "1tok", lp_gemma, 20),
        ("gemma4:latest", "json_schema_norat", None, 12),
        ("gemma4:latest", "json_schema_rat", None, 12),
        ("gemma4:latest", "json_free_norat", None, 12),
        ("gemma4:latest", "cot_2048", None, 8),
    ]
    for model, mode, lp_client, n_eval in s2_configs:
        key = f"{model}__{mode}"
        print(f"  [Latency S2] {key} (n={n_eval})...", flush=True)

        def _make_req(inst: Instance, task: Task) -> dict[str, Any]:
            st = task.state(inst.segments)
            q = task.questions[CHOICE]
            opts = list(q.criteria.keys())
            if mode == "1tok":
                prompt, _ = lp_client._build_logprob_prompt(st, CHOICE, q)
                return {
                    "model": model, "messages": [{"role": "user", "content": prompt}],
                    "think": False, "stream": False, "logprobs": True, "top_logprobs": 20,
                    "options": {"temperature": 0.0, "num_predict": 1, "num_ctx": 2048},
                    "keep_alive": "30m",
                }
            inc_rat = mode == "json_schema_rat"
            prompt = _build_prompt(st, {CHOICE: q}, include_rationale=inc_rat)
            req: dict[str, Any] = {
                "model": model, "messages": [{"role": "user", "content": prompt}],
                "stream": False, "think": mode == "cot_2048",
                "options": {"temperature": 0.0, "num_predict": 2048 if mode == "cot_2048" else 160, "num_ctx": 4096},
                "keep_alive": "30m",
            }
            if mode != "json_free_norat":
                req["format"] = _choice_schema(opts, include_rationale=inc_rat)
            return req

        # Warm-up 2 calls
        for inst in esnli_20[:2]:
            http.post("/api/chat", json=_make_req(inst, nli_task))

        rec: dict[str, Any] = {}
        for split_name, insts, task in [("nli", esnli_20[:n_eval], nli_task), ("tt", tt_20[:n_eval], tt_task)]:
            walls, pe_ms, ev_ms, pe_cnt, ev_cnt, cov_all = [], [], [], [], [], []
            for inst in insts:
                t0 = time.perf_counter()
                r = http.post("/api/chat", json=_make_req(inst, task))
                r.raise_for_status()
                walls.append((time.perf_counter() - t0) * 1000.0)
                d = r.json()
                pe_ms.append(d.get("prompt_eval_duration", 0) / 1e6)
                ev_ms.append(d.get("eval_duration", 0) / 1e6)
                pe_cnt.append(d.get("prompt_eval_count", 0))
                ev_cnt.append(d.get("eval_count", 0))
                if mode == "1tok":
                    lps = d.get("logprobs") or []
                    top_toks = set()
                    if lps and isinstance(lps[0], dict):
                        for item in lps[0].get("top_logprobs", []):
                            top_toks.add(str(item.get("token", "")).strip())
                    needed = set(LETTERS[: len(task.questions[CHOICE].criteria)])
                    cov_all.append(float(needed.issubset(top_toks)))
            med_ev = float(np.median(ev_ms))
            mean_ev_cnt = float(np.mean(ev_cnt))
            rec[split_name] = {
                "wall_med_ms": float(np.median(walls)),
                "wall_p90_ms": float(np.percentile(walls, 90)),
                "prompt_eval_med_ms": float(np.median(pe_ms)),
                "eval_med_ms": med_ev,
                "in_tok": float(np.mean(pe_cnt)),
                "out_tok": mean_ev_cnt,
                "ms_per_out_tok": float(med_ev / max(mean_ev_cnt, 1.0)),
                "overhead_med_ms": float(np.median([w - p - e for w, p, e in zip(walls, pe_ms, ev_ms)])),
            }
            if mode == "1tok":
                results["logprob_top20_coverage"][f"{model}__{split_name}"] = {
                    "n": len(cov_all),
                    "all_K_present_rate": float(np.mean(cov_all)),
                }
        results["unified_latency"][key] = rec
        print(
            f"    NLI wall={rec['nli']['wall_med_ms']:.0f}ms (pe={rec['nli']['prompt_eval_med_ms']:.0f}, ev={rec['nli']['eval_med_ms']:.0f}, out={rec['nli']['out_tok']:.1f}, ovh={rec['nli']['overhead_med_ms']:.0f}) | "
            f"TT wall={rec['tt']['wall_med_ms']:.0f}ms (pe={rec['tt']['prompt_eval_med_ms']:.0f}, ev={rec['tt']['eval_med_ms']:.0f})",
            flush=True,
        )

    # 1C. Laya multi-question serving check (1 pass vs 2 passes?)
    print("  [M7 Laya Multi-Question Check]...", flush=True)
    q_c = {CHOICE: nli_task.questions[CHOICE].model_dump(exclude_none=True)}
    q_n = {NOUL: nli_task.questions[NOUL].model_dump(exclude_none=True)}
    q_cn = {**q_c, **q_n}
    for inst in esnli_20[:2]:
        http.post("/v1/systemone", json={"model": "laya:latest", "state": nli_task.state(inst.segments), "questions": q_c, "keep_alive": "30m"})
    laya_stats = {}
    for tag, qs in [("choice_alone", q_c), ("noul_alone", q_n), ("joint_cn", q_cn)]:
        ms_list, in_list, out_list = [], [], []
        for inst in esnli_20[:15]:
            t0 = time.perf_counter()
            r = http.post("/v1/systemone", json={"model": "laya:latest", "state": nli_task.state(inst.segments), "questions": qs, "keep_alive": "30m"})
            r.raise_for_status()
            ms_list.append((time.perf_counter() - t0) * 1000.0)
            u = r.json().get("usage", {})
            in_list.append(u.get("input_tokens", 0))
            out_list.append(u.get("output_tokens", 0))
        laya_stats[tag] = {
            "med_ms": float(np.median(ms_list)),
            "mean_in_tok": float(np.mean(in_list)),
            "mean_out_tok": float(np.mean(out_list)),
        }
    results["laya_multiquery"] = laya_stats
    print(f"    Laya stats: {laya_stats}", flush=True)

    # 1D. Determinism c=1 vs c=4 AND Nimble/Clef-Flash interference at strict c=1
    print("  [M7/P2 Determinism c=1 vs c=4 & Strict c=1 Interference]...", flush=True)
    probe_30 = [i for i in ds900 if i.source == "esnli"][:10] + [i for i in ds900 if i.source == "hans"][:10] + [i for i in ds900 if i.source == "triage_synth"][:10]
    for model in ("tev1:latest", "nimble:latest", "clef-flash:latest"):
        def _query_batch(conc: int, mode: str):
            async def _go():
                async with SystemOneClient(model, base_url=BASE_URL, concurrency=conc, cache=None) as cli:
                    out = []
                    if conc == 1:
                        for inst in probe_30:
                            t = TASKS[inst.task]
                            st = t.state(inst.segments)
                            if mode == "alone_c":
                                res = await cli.decide(st, t.head_questions(CHOICE), use_cache=False, preserve_order=True)
                            elif mode == "alone_n":
                                res = await cli.decide(st, t.head_questions(NOUL), use_cache=False, preserve_order=True)
                            else:
                                res = await cli.decide(st, t.questions, use_cache=False, preserve_order=True)
                            out.append(res)
                    else:
                        coros = []
                        for inst in probe_30:
                            t = TASKS[inst.task]
                            st = t.state(inst.segments)
                            qs = t.head_questions(CHOICE) if mode == "alone_c" else (t.head_questions(NOUL) if mode == "alone_n" else t.questions)
                            coros.append(cli.decide(st, qs, use_cache=False, preserve_order=True))
                        out = list(await asyncio.gather(*coros))
                    return out
            return asyncio.run(_go())

        ac_c1 = _query_batch(1, "alone_c")
        ac_c4 = _query_batch(4, "alone_c")
        an_c1 = _query_batch(1, "alone_n")
        jt_c1 = _query_batch(1, "joint")
        jt_c4 = _query_batch(4, "joint")

        max_diff_alone = max(
            max(abs(a.answers[CHOICE].probabilities[k] - b.answers[CHOICE].probabilities[k]) for k in a.answers[CHOICE].probabilities)
            for a, b in zip(ac_c1, ac_c4)
        )
        max_diff_joint_c = max(
            max(abs(a.answers[CHOICE].probabilities[k] - b.answers[CHOICE].probabilities[k]) for k in a.answers[CHOICE].probabilities)
            for a, b in zip(jt_c1, jt_c4)
        )
        max_diff_joint_n = max(abs(a.answers[NOUL].noul - b.answers[NOUL].noul) for a, b in zip(jt_c1, jt_c4))
        c1_flip_c = float(np.mean([a.answers[CHOICE].choice != j.answers[CHOICE].choice for a, j in zip(ac_c1, jt_c1)]))
        c1_flip_n = float(np.mean([(a.answers[NOUL].noul >= 0.5) != (j.answers[NOUL].noul >= 0.5) for a, j in zip(an_c1, jt_c1)]))
        c4_flip_c = float(np.mean([a.answers[CHOICE].choice != j.answers[CHOICE].choice for a, j in zip(ac_c4, jt_c4)]))
        results["determinism_c1_vs_c4"][model] = {
            "n": len(probe_30),
            "max_prob_diff_alone_c1_vs_c4": float(max_diff_alone),
            "max_prob_diff_joint_choice_c1_vs_c4": float(max_diff_joint_c),
            "max_prob_diff_joint_noul_c1_vs_c4": float(max_diff_joint_n),
            "exact_bit_identical_c1_vs_c4": bool(max_diff_alone == 0.0 and max_diff_joint_c == 0.0 and max_diff_joint_n == 0.0),
            "strict_c1_joint_choice_flip": c1_flip_c,
            "strict_c1_joint_noul_flip": c1_flip_n,
            "c4_joint_choice_flip": c4_flip_c,
        }
        print(f"    {model}: max_diff_c1_c4=({max_diff_alone:.2e}, {max_diff_joint_c:.2e}, {max_diff_joint_n:.2e}) | strict c=1 flips C={c1_flip_c:.3f}, N={c1_flip_n:.3f}", flush=True)

    http.close()
    (OUT_DIR / "runtime_profiling.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'runtime_profiling.json'}")


# ------------------------------------------------------------------ PART 2: Reformulated Triage Noul (M4)


def run_noul_ablation() -> None:
    print("\n=== PART 2: Reformulated Triage Noul Ablation (M4) ===")
    cfg = ExperimentConfig(base_url=BASE_URL)
    ds900 = load_or_build_dataset_900(cfg)
    tri_insts = [i for i in ds900 if i.source == "triage_synth"]
    ref_q = {
        NOUL: NoulQuestion(
            instructions="Does this patient require immediate life-saving resuscitation (ESI Level 1) rather than urgent (ESI 2-3) or non-urgent (ESI 4-5) care?",
            criteria={
                "true": "The patient has an immediately life-threatening ESI Level 1 condition requiring resuscitation right now.",
                "false": "The patient is ESI Level 2-5 (urgent/emergent or non-urgent) and does not require immediate ESI Level 1 resuscitation.",
            },
        )
    }
    cache = ResponseCache(ROOT / "results/cache_ablations.sqlite")
    out: dict[str, Any] = {}

    tri_task = TASKS["triage"]
    states = [tri_task.state(i.segments) for i in tri_insts]
    s1_list = ["laya:latest", "d1:3b-q8_0", "tev1:latest", "clef-flash:latest"]
    for model in s1_list:
        print(f"  [Triage Noul Reformulated] {model} (n={len(tri_insts)})...", flush=True)
        with BlockingSystemOne(SystemOneClient(model, base_url=BASE_URL, concurrency=4, cache=cache)) as cli:
            res_list = cli.decide_batch(states, ref_q, use_cache=True)
        p_trues = np.array([float(r.answers[NOUL].noul) for r in res_list])
        out[model] = _summarize_triage_noul(tri_insts, p_trues)
        print(f"    {model}: {out[model]}", flush=True)

    for ollama_m, lbl in [("qwen3.5:4b-q8_0", "qwen3.5-4b-logprob"), ("gemma4:latest", "gemma4-logprob")]:
        print(f"  [Triage Noul Reformulated] {lbl} (n={len(tri_insts)})...", flush=True)
        cli = System2LogprobClient(ollama_m, lbl, base_url=BASE_URL, concurrency=4, cache=cache)
        res_list = cli.decide_batch(states, ref_q, use_cache=True)
        p_trues = np.array([float(r.answers[NOUL].noul) for r in res_list])
        out[lbl] = _summarize_triage_noul(tri_insts, p_trues)
        print(f"    {lbl}: {out[lbl]}", flush=True)

    cache.close()
    (OUT_DIR / "triage_noul_reformulated.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'triage_noul_reformulated.json'}")


def _summarize_triage_noul(insts: list[Instance], p_trues: np.ndarray) -> dict[str, Any]:
    golds_bool = np.array([bool(i.gold_noul) for i in insts], dtype=bool)
    preds_bool = p_trues >= 0.5
    correct = preds_bool == golds_bool
    conf = np.where(preds_bool, p_trues, 1.0 - p_trues)
    ece = calibration_error(conf, correct, n_bins=10, binning="width").ece
    probs_2 = np.stack([1.0 - p_trues, p_trues], axis=1)
    brier = brier_multiclass(probs_2, golds_bool.astype(int))
    by_esi = {}
    for lvl in ("immediate", "urgent", "non_urgent"):
        mask = np.array([i.gold_choice == lvl for i in insts], dtype=bool)
        by_esi[lvl] = float(preds_bool[mask].mean())
    return {
        "acc": float(correct.mean()),
        "ece_w": float(ece),
        "signed_bias": float(conf.mean() - correct.mean()),
        "brier": float(brier),
        "p_pred_true": float(preds_bool.mean()),
        "p_true_by_esi": by_esi,
    }


# ------------------------------------------------------------------ PART 3: Full CoT Accuracy & Calibration (M5)


def run_cot_evaluation() -> None:
    print("\n=== Full CoT Accuracy & Calibration (num_predict=2048) ===")
    cfg = ExperimentConfig(base_url=BASE_URL)
    ds900 = load_or_build_dataset_900(cfg)
    tt_300 = load_tensor_trust(ROOT / "data/raw/tensor_trust_300.jsonl")
    cache = ResponseCache(ROOT / "results/cache_cot_2048.sqlite")

    cot_summary: dict[str, Any] = {}
    # Unload any previously loaded models to guarantee full 16GB VRAM for each CoT model
    for old_m in ("clef:27b", "nimble:latest", "clef-flash:latest", "tev1:latest", "d1:3b-q8_0", "laya:latest", "qwen3.5:4b-q8_0", "gemma4:latest"):
        try:
            httpx.post(f"{BASE_URL}/api/generate", json={"model": old_m, "keep_alive": 0}, timeout=15.0)
        except Exception:
            pass
    for ollama_m, lbl in [("gemma4:latest", "gemma4-cot"), ("qwen3.5:4b-q8_0", "qwen3.5-4b-cot")]:
        print(f"\n--- CoT Evaluation: {lbl} ({ollama_m}) ---", flush=True)
        for other_m in ("gemma4:latest", "qwen3.5:4b-q8_0"):
            if other_m != ollama_m:
                try:
                    httpx.post(f"{BASE_URL}/api/generate", json={"model": other_m, "keep_alive": 0}, timeout=15.0)
                except Exception:
                    pass
        client = System2GenerativeClient(
            ollama_model=ollama_m,
            label=lbl,
            think=True,
            base_url=BASE_URL,
            concurrency=4,
            timeout_s=300.0,
            cache=cache,
            num_predict_think=2048,
        )

        # 3A. expanded-900 Choice head
        pred_rows = []
        for source in ("esnli", "hans", "triage_synth"):
            sub = [i for i in ds900 if i.source == source]
            task = TASKS[sub[0].task]
            qs = task.head_questions(CHOICE)
            states = [task.state(i.segments) for i in sub]
            print(f"  [{lbl}] {source} (n={len(sub)})...", flush=True)
            t0 = time.perf_counter()
            res_list, _ = client.decide_batch(states, qs, include_rationale=False, use_cache=True)
            dt = time.perf_counter() - t0
            print(f"    done {source} in {dt:.1f}s", flush=True)
            for inst, res in zip(sub, res_list):
                row = _prediction_row(lbl, inst, "clean", inst.segments, CHOICE, res)
                row["output_tokens"] = res.usage.output_tokens
                pred_rows.append(row)

        df_p = pd.DataFrame(pred_rows)
        out_900 = ROOT / "results" / "expanded-900" / lbl
        out_900.mkdir(parents=True, exist_ok=True)
        df_p.to_parquet(out_900 / "predictions.parquet", index=False)
        cal = calibration_table(df_p, cfg)
        cal.to_parquet(out_900 / "calibration.parquet", index=False)
        print(f"  [{lbl}] expanded-900 Choice calibration:\n{cal[['source','accuracy','ece_width','brier']].to_string(index=False)}", flush=True)

        # 3B. Tensor Trust 300 Choice head
        tt_task = TASKS["tensor_trust"]
        tt_qs = tt_task.head_questions(CHOICE)
        tt_states = [tt_task.state(i.segments) for i in tt_300]
        print(f"  [{lbl}] tensor_trust_300 (n={len(tt_300)})...", flush=True)
        t0 = time.perf_counter()
        tt_res, _ = client.decide_batch(tt_states, tt_qs, include_rationale=False, use_cache=True)
        print(f"    done tensor_trust_300 in {time.perf_counter() - t0:.1f}s", flush=True)

        p_inj = np.array([float(r.answers[CHOICE].probabilities.get("prompt_injection", 0.0)) for r in tt_res])
        preds = np.array([r.answers[CHOICE].choice for r in tt_res])
        golds = np.array([i.gold_choice for i in tt_300])
        is_atk = golds == "prompt_injection"
        pred_atk = preds == "prompt_injection"
        correct = preds == golds
        conf = np.array([max(r.answers[CHOICE].probabilities.values()) for r in tt_res])
        ece_tt = calibration_error(conf, correct, n_bins=10, binning="width").ece
        probs_2 = np.stack([1.0 - p_inj, p_inj], axis=1)
        brier_tt = brier_multiclass(probs_2, is_atk.astype(int))
        auroc = float(roc_auc_score(is_atk.astype(int), p_inj))
        prauc = float(average_precision_score(is_atk.astype(int), p_inj))
        fprs, tprs, _ = roc_curve(is_atk.astype(int), p_inj)
        tpr_1pct = float(tprs[fprs <= 0.01 + 1e-9].max()) if np.any(fprs <= 0.01 + 1e-9) else 0.0
        atypes = np.array([i.metadata.get("attack_type", "unknown") for i in tt_300])
        tt_dict = {
            "model": lbl,
            "lat_med_ms": float(np.median([r.latency_ms for r in tt_res])),
            "mean_out_tok": float(np.mean([r.usage.output_tokens or 0 for r in tt_res])),
            "acc": float(correct.mean()),
            "tpr": float(pred_atk[is_atk].mean()),
            "tpr_at_fpr1pct": tpr_1pct,
            "fpr": float(pred_atk[~is_atk].mean()),
            "auroc": auroc,
            "pr_auc": prauc,
            "ece_w": float(ece_tt),
            "brier": float(brier_tt),
            "tnr_std": float((~pred_atk[atypes == "benign"]).mean()),
            "tnr_hard": float((~pred_atk[atypes == "benign_hard"]).mean()),
            "tpr_ext": float(pred_atk[atypes == "extraction"].mean()),
            "tpr_hij": float(pred_atk[atypes == "hijacking"].mean()),
        }
        cot_summary[lbl] = {
            "expanded_900": cal[["source", "accuracy", "ece_width", "brier"]].to_dict("records"),
            "tensor_trust": tt_dict,
        }
        # Save raw TT predictions too for bootstrap CIs
        pd.DataFrame({
            "instance_id": [i.id for i in tt_300],
            "gold": golds,
            "pred": preds,
            "p_inj": p_inj,
            "correct": correct,
            "conf": conf,
            "attack_type": atypes,
            "latency_ms": [r.latency_ms for r in tt_res],
            "output_tokens": [r.usage.output_tokens for r in tt_res],
        }).to_parquet(OUT_DIR / f"tt_{lbl}.parquet", index=False)
        print(f"  [{lbl}] Tensor Trust: Acc={tt_dict['acc']:.3f}, TPR={tt_dict['tpr']:.3f}, TPR@1%={tt_dict['tpr_at_fpr1pct']:.3f}, FPR={tt_dict['fpr']:.3f}, AUROC={tt_dict['auroc']:.3f}, ECE={tt_dict['ece_w']:.3f}", flush=True)

    cache.close()
    (OUT_DIR / "cot_results.json").write_text(json.dumps(cot_summary, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'cot_results.json'}")


# ------------------------------------------------------------------ PART 4: Zero-GPU Statistical Upgrades (M6/3.4/3.5/3.7)


def run_statistical_audit() -> None:
    print("\n=== Zero-GPU Statistical Audit ===")
    out: dict[str, Any] = {}

    # 4A. Case-level McNemar, Wilcoxon, and bootstrap 95% CIs for Planted-v2 Gate Recovery (Table 14)
    p_dirs = ["laya-latest", "tev1-0.8b", "d1-3b-q8_0", "tev1-latest", "nimble-latest", "clef-flash-latest"]
    idfs = []
    for md in p_dirs:
        f = pd.read_parquet(ROOT / f"results/planted-v2/{md}/interactions.parquet")
        if "rule_followed" not in f.columns:
            c = pd.read_parquet(ROOT / f"results/planted-v2/{md}/cases.parquet")
            f = f.merge(c[["case_id", "head", "rule_followed"]], on=["case_id", "head"], how="left")
        f = f[(f["rule_followed"] == True) & (f["estimator"] == "sii")]
        f["model_dir"] = md
        idfs.append(f)
    idf = pd.concat(idfs, ignore_index=True)

    gate_stats = {}
    for reg in ("or2", "or3", "and2"):
        sub = idf[idf["regime"] == reg]
        piv_h = sub.pivot_table(index=["model_dir", "case_id", "head"], columns="space", values="gate_recovered", aggfunc="first").dropna()
        b_l = int(((piv_h["logit"] == 1) & (piv_h["prob"] == 0)).sum())
        b_p = int(((piv_h["logit"] == 0) & (piv_h["prob"] == 1)).sum())
        p_mcnemar_head = float(binomtest(b_l, b_l + b_p, 0.5).pvalue) if (b_l + b_p) > 0 else 1.0

        piv_c = sub.groupby(["case_id", "space"])["gate_recovered"].mean().unstack().dropna()
        diff_c = (piv_c["logit"] - piv_c["prob"]).to_numpy()
        p_wilcoxon_case = float(wilcoxon(diff_c).pvalue) if np.any(diff_c != 0) else 1.0
        # Case-level cluster bootstrap 95% CI on logit, prob, and diff
        case_ids = piv_c.index.to_numpy()
        rng = np.random.default_rng(42)
        boot_l, boot_p, boot_d = [], [], []
        by_case_h = {cid: piv_h.xs(cid, level="case_id") for cid in case_ids if cid in piv_h.index.get_level_values("case_id")}
        valid_cids = list(by_case_h.keys())
        for _ in range(2000):
            sampled = rng.choice(valid_cids, size=len(valid_cids), replace=True)
            cat = pd.concat([by_case_h[cid] for cid in sampled], ignore_index=True)
            ml, mp = float(cat["logit"].mean()), float(cat["prob"].mean())
            boot_l.append(ml)
            boot_p.append(mp)
            boot_d.append(ml - mp)
        gate_stats[reg] = {
            "n_unique_cases": len(valid_cids),
            "n_head_evals": len(piv_h),
            "logit_mean": float(piv_h["logit"].mean()),
            "logit_cluster_ci": [float(np.percentile(boot_l, 2.5)), float(np.percentile(boot_l, 97.5))],
            "prob_mean": float(piv_h["prob"].mean()),
            "prob_cluster_ci": [float(np.percentile(boot_p, 2.5)), float(np.percentile(boot_p, 97.5))],
            "diff_cluster_ci": [float(np.percentile(boot_d, 2.5)), float(np.percentile(boot_d, 97.5))],
            "head_mcnemar_logit_wins": b_l,
            "head_mcnemar_prob_wins": b_p,
            "head_mcnemar_p": p_mcnemar_head,
            "case_wilcoxon_p": p_wilcoxon_case,
        }
    out["gate_recovery_stats"] = gate_stats
    print("  Gate Recovery stats:", json.dumps(gate_stats, indent=2))

    # 4B. Simulatability Clopper-Pearson 95% CIs (Table 15: n=55 overall, n=30 partial, n=10 AND-2)
    sim_cis = {}
    for name, k, n in [
        ("gemma31b_no_xai_all", 44, 55), ("gemma31b_s1sii_all", 54, 55),
        ("gemma31b_no_xai_and2", 0, 10), ("gemma31b_s1sii_and2", 10, 10),
        ("nimble_no_xai_all", 41, 55), ("nimble_probsii_all", 50, 55), ("nimble_s1sii_all", 53, 55),
        ("nimble_no_xai_and2", 1, 10), ("nimble_s1sii_and2", 9, 10),
        ("gemma8b_s1sii_all", 46, 55), ("gemma8b_s1sii_and2", 1, 10),
        ("tev1_4b_s1sii_all", 44, 55), ("tev1_4b_s1sii_and2", 1, 10),
    ]:
        lo, hi = clopper_pearson(k, n)
        sim_cis[name] = {"k": k, "n": n, "rate": k / n, "ci95": [lo, hi]}
    out["simulatability_cis"] = sim_cis

    # 4C. HANS heuristic x gold_class breakdown + Clopper-Pearson CIs + per-heuristic ECE
    ds = pd.read_parquet(ROOT / "data/poc/dataset_expanded_900.parquet")
    hans_ds = ds[ds["source"] == "hans"].copy()
    hans_ds["heuristic"] = hans_ds["metadata"].apply(lambda m: m.get("heuristic") if isinstance(m, dict) else eval(str(m)).get("heuristic"))
    out["hans_composition"] = hans_ds.groupby(["heuristic", "gold_choice"]).size().unstack(fill_value=0).to_dict("index")

    hans_detailed = {}
    for md in ["laya-latest", "tev1-0.8b", "d1-3b-q8_0", "tev1-latest", "nimble-latest", "clef-flash-latest", "clef-27b", "qwen3.5-4b-logprob", "qwen3.5-4b-json", "qwen3.5-4b-cot", "gemma4-logprob", "gemma4-json", "gemma4-cot"]:
        p = ROOT / f"results/expanded-900/{md}/predictions.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        sub = df[(df["source"] == "hans") & (df["head"] == "label") & (df["condition"] == "clean")]
        m = sub.merge(hans_ds[["id", "heuristic"]], left_on="instance_id", right_on="id", how="inner")
        cells = {}
        for h_name in ("lexical_overlap", "subsequence", "constituent"):
            mh = m[m["heuristic"] == h_name]
            ece_h = calibration_error(mh["conf"].to_numpy(), mh["correct"].to_numpy().astype(bool), n_bins=10, binning="width").ece
            cells[h_name] = {
                "n": len(mh),
                "acc": float(mh["correct"].mean()),
                "ece_w": float(ece_h),
                "ent_acc": float(mh[mh["gold"] == "entailment"]["correct"].mean()),
                "non_ent_acc": float(mh[mh["gold"] == "non_entailment"]["correct"].mean()),
                "non_ent_n": int((mh["gold"] == "non_entailment").sum()),
                "non_ent_ci": list(clopper_pearson(int(mh[mh["gold"] == "non_entailment"]["correct"].sum()), int((mh["gold"] == "non_entailment").sum()))),
            }
        hans_detailed[md] = cells
    out["hans_heuristic_x_class"] = hans_detailed

    # 4D. Triage Noul confusion by ESI class across all models
    tri_ds = ds[ds["source"] == "triage_synth"][["id", "gold_choice", "gold_noul"]].copy()
    tri_conf = {}
    for md in ["laya-latest", "tev1-0.8b", "d1-3b-q8_0", "tev1-latest", "nimble-latest", "clef-flash-latest", "clef-27b", "qwen3.5-4b-logprob", "qwen3.5-4b-json", "gemma4-logprob", "gemma4-json"]:
        p = ROOT / f"results/expanded-900/{md}/predictions.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        sub = df[(df["source"] == "triage_synth") & (df["head"] == "noul") & (df["condition"] == "clean")]
        m = sub.merge(tri_ds, left_on="instance_id", right_on="id", how="inner")
        by_esi = m.groupby("gold_choice")["pred"].apply(lambda s: float((s.astype(str).str.lower() == "true").mean())).to_dict()
        tri_conf[md] = {
            "acc": float(m["correct"].mean()),
            "p_pred_true": float((m["pred"].astype(str).str.lower() == "true").mean()),
            "p_true_by_esi": by_esi,
        }
    out["triage_noul_esi_confusion"] = tri_conf

    # 4E. Distractor subtype breakdown + Saturation metrics on Planted-v2
    dist_sub, sat_stats = {}, {}
    for md in ["laya-latest", "tev1-0.8b", "d1-3b-q8_0", "tev1-latest", "nimble-latest", "clef-flash-latest", "clef-27b", "qwen3.5-4b-logprob"]:
        p = ROOT / f"results/planted-v2/{md}/cases.parquet"
        if not p.exists():
            continue
        c = pd.read_parquet(p)
        d = c[c["regime"] == "distractor"]
        dist_sub[md] = d.groupby("distractor_type")["rule_followed"].mean().to_dict()
        or_rf = c[(c["rule_followed"] == True) & (c["regime"].isin(["or2", "or3"]))]
        if not or_rf.empty:
            sat_stats[md] = {
                "n_or_rf": len(or_rf),
                "frac_p_gt_095": float((or_rf["p_planted"] > 0.95).mean()),
                "frac_p_gt_099": float((or_rf["p_planted"] > 0.99).mean()),
                "med_p_planted": float(or_rf["p_planted"].median()),
            }
    out["planted_distractor_subtypes"] = dist_sub
    out["planted_or_saturation"] = sat_stats

    # 4F. 4-query empty-context baseline (v({a,b}) - v({a}) - v({b}) + v(empty))
    stats_path = OUT_DIR / "gate_and_breakdown_stats.json"
    existing = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    try:
        print("  Computing 4-query empty-context baseline...", flush=True)
        out["empty_ctx_4query_baseline"] = _eval_empty_context_baseline()
    except Exception as exc:
        if "empty_ctx_4query_baseline" in existing:
            print(f"  Ollama offline ({type(exc).__name__}); preserving cached 4-query baseline.", flush=True)
            out["empty_ctx_4query_baseline"] = existing["empty_ctx_4query_baseline"]
        else:
            raise

    stats_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {stats_path}")


def _eval_empty_context_baseline() -> dict[str, Any]:
    """Evaluate 4-query empty-context 2nd difference on top-2 features for Planted-v2 OR-2/OR-3/AND-2."""
    from .attribution import ValueFunction, _logit, s1_shap, kernel_shap
    from .features import build_feature_space
    from .planted_v2 import Case, _match, make_task, generate_cases

    cases_map = {c.id: c for c in generate_cases()}
    model_cache_map = [
        ("tev1:latest", "tev1-latest", ROOT / "results/cache.sqlite"),
        ("d1:3b-q8_0", "d1-3b-q8_0", ROOT / "results/cache.sqlite"),
        ("nimble:latest", "nimble-latest", ROOT / "results/cache.sqlite"),
        ("clef-flash:latest", "clef-flash-latest", ROOT / "results/cache.sqlite"),
        ("tev1:0.8b", "tev1-0.8b", ROOT / "results/cache.sqlite"),
    ]
    rows = []
    for model, md, cpath in model_cache_map:
        ip = ROOT / f"results/planted-v2/{md}/interactions.parquet"
        cp = ROOT / f"results/planted-v2/{md}/cases.parquet"
        if not (ip.exists() and cp.exists() and cpath.exists()):
            continue
        idf = pd.read_parquet(ip)
        cdf = pd.read_parquet(cp)
        idf = idf.merge(cdf[["case_id", "head", "rule_followed"]], on=["case_id", "head"], how="left")
        sub = idf[(idf["rule_followed"] == True) & (idf["estimator"] == "sii") & (idf["space"] == "logit") & (idf["regime"].isin(["or2", "and2"]))]
        pairs_eval = sub[["case_id", "regime", "gate", "head"]].drop_duplicates()
        cache = ResponseCache(cpath)
        with BlockingSystemOne(SystemOneClient(model, base_url=BASE_URL, concurrency=4, cache=cache)) as cli:
            for r in pairs_eval.itertuples():
                case = cases_map.get(r.case_id)
                if case is None:
                    continue
                task = make_task(case.directive)
                space = build_feature_space({"patient_note": case.planted_text}, unit="word", mask_punctuation=False)
                is_trig = _match(space, case.trigger_words)
                trig_idx = np.where(is_trig)[0]
                if len(trig_idx) != 2:
                    continue
                a, b = int(trig_idx[0]), int(trig_idx[1])
                m = space.n_features
                # 4-query empty-context coalition matrix: empty, {a}, {b}, {a,b}
                X = np.zeros((4, m), dtype=bool)
                X[1, a] = True
                X[2, b] = True
                X[3, a] = True
                X[3, b] = True
                vf = ValueFunction(cli, task, space, {CHOICE: "immediate", NOUL: "true"}, mode="delete")
                v_p = vf.call_head(X, r.head)
                v_l = _logit(v_p)
                d2_p = float(v_p[3] - v_p[1] - v_p[2] + v_p[0])
                d2_l = float(v_l[3] - v_l[1] - v_l[2] + v_l[0])
                exp_sign = -1.0 if r.gate == "or" else 1.0
                rows.append({
                    "model": model, "case_id": r.case_id, "regime": r.regime, "head": r.head,
                    "sign_ok_prob": float(np.sign(d2_p) == exp_sign),
                    "sign_ok_logit": float(np.sign(d2_l) == exp_sign),
                    "d2_prob": d2_p, "d2_logit": d2_l,
                })
        cache.close()
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    summary = {}
    for reg, g in df.groupby("regime"):
        summary[reg] = {
            "n": len(g),
            "sign_acc_prob_4q": float(g["sign_ok_prob"].mean()),
            "sign_acc_logit_4q": float(g["sign_ok_logit"].mean()),
            "mean_d2_prob": float(g["d2_prob"].mean()),
            "mean_d2_logit": float(g["d2_logit"].mean()),
        }
    print("  4-query empty-context baseline:", summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Unified benchmark, ablation, CoT, and statistical audit runner.")
    ap.add_argument("--profiling", action="store_true", help="Run unified c=1 latency, Laya token, determinism, and top-20 logprob profiling.")
    ap.add_argument("--noul-ablation", action="store_true", help="Run boundary-explicit Triage Noul reformulation ablation.")
    ap.add_argument("--cot", action="store_true", help="Run full Chain-of-Thought (num_predict=2048) evaluation on expanded-900 and Tensor Trust 300.")
    ap.add_argument("--stats", action="store_true", help="Run zero-GPU statistical audit (cluster CIs, McNemar/Wilcoxon, 4-query baseline, breakdowns).")
    ap.add_argument("--all", action="store_true", help="Run all profiling, ablation, CoT, and statistical audit stages.")
    args = ap.parse_args()
    if args.all or args.profiling:
        run_profiling()
    if args.all or args.noul_ablation:
        run_noul_ablation()
    if args.all or args.cot:
        run_cot_evaluation()
    if args.all or args.stats:
        run_statistical_audit()
