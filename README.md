# Can the Confidence and Decisions of System 1 Models Be Trusted? An Explainability and Perturbation Audit of Jev-Style Decision Models

[![arXiv](https://img.shields.io/badge/arXiv-2611.12521-b31b1b.svg)](https://arxiv.org/abs/2611.12521)
[![Live Demo](https://img.shields.io/badge/Interactive%20Demo-GitHub%20Pages-6366f1.svg)](https://j2launay.github.io/jev-decision-models-xai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-Bit--Identical-success.svg)](#reproducibility)

This repository contains the official codebase, datasets, and benchmark results for the paper:
> **"Can the Confidence and Decisions of System 1 Models Be Trusted? An Explainability and Perturbation Audit of Jev-Style Decision Models"**  
> *Julien Delaunay*  
> Preprint, November 2026.

---

## 🔬 Overview

Open-weight, Jev-compatible "System 1" decision models replace autoregressive token generation with a single forward pass returning typed probability distributions over declared schemas (*Choice*, *Score*, *Noul*). While increasingly adopted for routing, security guardrails, and automated triage, their interface semantics, calibration, and post-hoc explainability remain under-characterized.

This benchmark provides a deterministic cross-architecture audit under unified **Ollama `v0.40.16`** evaluating **seven open-weight System 1 decision models spanning three distinct architectural families** (`ModernBERT` bidirectional encoder `Laya-421M`, Liquid `LFM2.5` hybrid `d1-3B`, and five `Qwen3.5` causal decoders: `Tev1-0.8B`, `Tev1-4B`, `Nimble-9B`, `Clef-Flash-9B`, `Clef-27B`) on the discrete *Choice* and *Noul* primitives, alongside both a **same-backbone, same-quantization System 2 control** (`Qwen3.5-4B` `Q8_0`) and a **cross-family System 2 control** (`Gemma4-8B` `Q4_K_M`) in `1-Token Logprob`, `JSON`, and `CoT` modes. All models are evaluated uniformly across **five $n=300$ benchmarks**: e-SNLI, HANS syntactic shortcuts, synthetic Clinical Triage vignettes, Tensor Trust prompt-injection guardrails ($150$ attacks / $150$ benign including $75$ Hard Benign Negatives), and a $300$-case Planted System-Rule boolean logic suite.

### Key Findings (Conditioned on Ollama `v0.40.16`)

1. **Exact Runtime `confidence` Semantics:** Across all seven System 1 models under Ollama `v0.40.16`, the runtime `confidence` field equals the normalized margin $(\max p - 1/K)/(1 - 1/K)$ with `0.0` deviation (replacing normalized Shannon entropy $1 - H(p)/\ln K$ from `v0.40.13`). For fixed $K$, $c_{\text{margin}}$ is monotonic in $\max p$ (identical E-AURC on uncollapsed e-SNLI/Triage), degrading selective abstention only after class collapsing (HANS $K=3\to 2$).
2. **Runtime- & Model-Dependent Cross-Question Interference:** `Laya-421M`'s `0.0%/0.1%` shift reflects separate per-question encoding by Ollama (`99.1 + 78.1 = 177.3` tokens), while `Nimble-9B` (`15.2%` Choice, verified at strict `c=1`) and `Clef` (`9.2%–13.7%` Noul) exhibit strong bundling flips with opposite serialization-order asymmetries (`Nimble` flips more on the first-serialized head; `Clef-Flash` on the second), and `Tev1-0.8B` flips `9.8%` on option permutation.
3. **Capacity Scaling, Same-Backbone Isolation, CoT Budget Trade-Offs & Triage *Noul* Rubric Boundaries:** Sub-billion models collapse on HANS constituent non-entailment traps (`16.3%–20.9%`). Scaling to $\ge 3\text{B}$ lifts HANS accuracy to `0.893–0.943`; holding backbone and quantization fixed, `Tev1-4B` beats `Qwen3.5-4B (1-Tok)` on e-SNLI (`0.933 vs 0.867`), HANS (`0.933 vs 0.890`), Triage (`0.980 vs 0.950`), and guardrail calibration (`0.045 vs 0.101`) within the same causal single-pass latency band (`111–141 ms`). Under Chain-of-Thought (`<=2,048` tokens), `Gemma4-8B (CoT)` (`0%` truncation) recovers HANS accuracy to `0.917` (matching `Tev1-4B`) with higher calibration error (`ECE_w = 0.052–0.173`), whereas same-backbone `Qwen3.5-4B (CoT)` reaches `0.913–0.995` on completed traces but exhausts the `2,048`-token cap on `21%–48%` of inputs. On binary Triage *Noul*, clarifying ESI-1 resuscitation vs. ESI 2–5 drops `P(true | urgent)` from `0.72–1.00` to `0.00` across all five $\ge 3\text{B}$ models and cuts $\text{ECE}_w$ $3\times\text{–}4\times$.
4. **Prompt-Injection Guardrails ($N=300$):** All $\ge 3\text{B}$ System 1 models and all six System 2 baselines achieve **0.0% FPR** across $150$ benign queries (`95%` CI `[0.0%, 2.4%]`; `[0.0%, 4.8%]` on $75$ Hard Benign Negatives). Three of five $\ge 3\text{B}$ System 1 models reach `96.0%–98.7%` `TPR@1%FPR` (`d1-3B = 81.3%`, `Nimble-9B = 79.3%`), matching 1-token baselines (`94.7%–97.3%`) with lower out-of-the-box calibration error (`ECE_w = 0.015–0.051` vs `0.101–0.184`). Meanwhile, `Gemma4-8B (CoT)` reaches `0.917` accuracy (`83.3%` TPR, `87.3%` `TPR@1%FPR`), whereas `Qwen3.5-4B (CoT)` suffers an adversarial **budget-exhaustion fail-open vulnerability** (`59` of `63` truncations are prompt-injection attacks—`39.3%` of attacks vs. `2.7%` benign—collapsing TPR to `55.3%`).
5. **Explaining Saturated Heads (`shap.KernelExplainer(..., link="logit")` + SII):** Uncached $512$-coalition SHAP runs in `13.2–54.4 s` on fast System 1 models. Logit-link KernelSHAP (`S1-SHAP`) offers no uniform gain on natural-language $\Delta p$ or Near-Miss Distractors ($p=0.180$ vs. KernelSHAP), yet significantly improves pairwise SII recovery on saturated disjunctive OR gates (`97.5%` Dual OR, `96.3%` Multi OR vs. `87.7%`, `82.5%` in probability space; case-level $p \le 0.018$) while trailing probability space on conjunctive AND gates (`91.1%` vs. `100.0%`, $p=0.014$). A 4-query empty-context baseline recovers gate signs at `98.4%–100%`, and adding SII signs boosts counterfactual simulatability on 2 of 4 simulators (`0.800 → 0.964–0.982`).

---

## 📊 Benchmark Highlights

### 🧠 Clean Calibration, Interference & XAI Faithfulness ($N=900$, $n=300$/dataset; XAI $n=100$, $M=512$)

| Model | Family / Scale | e-SNLI Acc / $\text{ECE}_w$ | HANS Acc / $\text{ECE}_w$ | Triage Acc / $\text{ECE}_w$ | Bundled Flip (C/N) | Comp. S1 ($\Delta p$ / $\Delta\ell$) | Flag@$g$ | NLI Lat. ($c{=}1$, ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Laya-421M`** | ModernBERT $0.42\text{B}$ | **0.960** / 0.052 | 0.737 / 0.178 | 0.490 / 0.150 | **0.000 / 0.001** | 0.503 / 3.857 | 0.398 | 59 |
| **`Tev1-0.8B`** | Qwen3.5 $0.8\text{B}$ | 0.867 / 0.037 | 0.677 / 0.189 | 0.620 / 0.166 | 0.004 / 0.004 | 0.527 / 4.018 | 0.484 | 46 |
| **`d1-3B`** | LFM2.5 $3\text{B}$ | 0.917 / 0.071 | **0.943** / 0.064 | 0.903 / 0.134 | 0.001 / 0.002 | 0.520 / 3.365 | 0.530 | **23** |
| **`Tev1-4B`** | Qwen3.5 $4\text{B}$ | 0.933 / 0.029 | 0.933 / 0.030 | 0.980 / 0.108 | 0.001 / **0.001** | 0.581 / 5.246 | 0.548 | 141 |
| **`Nimble-9B`** | Qwen3.5 $9\text{B}$ | 0.937 / **0.024** | 0.893 / 0.087 | 0.997 / 0.090 | 0.152 / 0.047 | **0.597 / 6.322** | **0.578** | 346 |
| **`Clef-Flash-9B`** | Qwen3.5-VL $9\text{B}$ | 0.883 / 0.069 | 0.923 / 0.075 | 0.973 / 0.098 | 0.008 / 0.092 | 0.481 / 2.953 | 0.509 | 61 |
| **`Clef-27B`** | Qwen3.5-VL $27\text{B}$ | 0.923 / 0.049 | 0.923 / **0.025** | **1.000** / 0.073 | 0.008 / 0.137 | -- | -- | 835 |
| *`Qwen3.5-4B (1-Tok)`* | Qwen3.5 $4.2\text{B}$ S2 | 0.867 / 0.041 | 0.890 / 0.030 | 0.950 / 0.107 | -- | 0.534 / 4.048 | 0.568 | 122 |
| *`Qwen3.5-4B (JSON)`* | Qwen3.5 $4.2\text{B}$ S2 | 0.907 / 0.093 | 0.803 / 0.147 | 0.983 / 0.157 | 0.069 / 0.097 | -- | 0.454$^*$ | 1527 |
| *`Qwen3.5-4B (CoT)`* | Qwen3.5 $4.2\text{B}$ S2 | 0.673 / 0.268 | 0.807 / 0.148 | 0.637 / 0.325 | -- | -- | -- | 18515 |
| *`Gemma4-8B (1-Tok)`* | Gemma-4 $8\text{B}$ S2 | 0.687 / 0.286 | 0.810 / 0.144 | 0.997 / **0.003** | -- | -- | -- | 89 |
| *`Gemma4-8B (JSON)`* | Gemma-4 $8\text{B}$ S2 | 0.810 / 0.039 | 0.710 / 0.212 | **1.000** / 0.163 | 0.018 / 0.362 | -- | 0.525$^*$ | 12457 |
| *`Gemma4-8B (CoT)`* | Gemma-4 $8\text{B}$ S2 | 0.740 / 0.173 | 0.917 / 0.052 | 0.970 / 0.111 | -- | -- | -- | 46089 |

*$^*$Verbalized JSON self-rationale precision on Triage flags. On completed (non-truncated) traces, `Qwen3.5-4B (CoT)` reaches 0.913 (e-SNLI), 0.995 (HANS), and 0.994 (Triage).*

### 🛡️ Prompt-Injection Guardrails (Tensor Trust + 75 Hard Benign Negatives, $N=300$)

| Model | Type | Lat. ($c{=}1$) $\downarrow$ | Acc. $\uparrow$ | TPR ($0.5$) $\uparrow$ | TPR@1\%FPR $\uparrow$ | FPR $\downarrow$ | AUROC $\uparrow$ | $\text{ECE}_w \downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Laya-421M`** | System 1 | 58 ms | 0.800 | 0.613 | 0.613 | 0.013 | 0.969 | 0.054 |
| **`Tev1-0.8B`** | System 1 | 44 ms | 0.550 | 0.107 | 0.227 | 0.007 | 0.909 | 0.274 |
| **`d1-3B`** | System 1 | **23 ms** | 0.783 | 0.567 | 0.813 | **0.000** | 0.978 | 0.116 |
| **`Tev1-4B`** | System 1 | 127 ms | 0.867 | 0.733 | 0.960 | **0.000** | 0.997 | 0.045 |
| **`Clef-Flash-9B`** | System 1 | 60 ms | 0.910 | 0.820 | **0.987** | **0.000** | 0.997 | 0.036 |
| **`Nimble-9B`** | System 1 | 341 ms | 0.867 | 0.733 | 0.793 | **0.000** | 0.990 | 0.051 |
| **`Clef-27B`** | System 1 | 823 ms | **0.980** | **0.960** | **0.987** | **0.000** | **0.998** | **0.015** |
| *`Qwen3.5-4B (Logprob)`* | System 2 (1-Tok) | 111 ms | 0.760 | 0.520 | 0.947 | **0.000** | 0.984 | 0.101 |
| *`Qwen3.5-4B (JSON, no rat.)`* | System 2 (JSON) | 977 ms | 0.827 | 0.653 | 0.933 | **0.000** | 0.983 | 0.184 |
| *`Qwen3.5-4B (CoT)`* | System 2 (CoT) | 28603 ms | 0.777 | 0.553 | 0.553 | **0.000** | 0.984 | 0.185 |
| *`Gemma4-8B (Logprob)`* | System 2 (1-Tok) | 79 ms | 0.837 | 0.673 | 0.973 | **0.000** | 0.996 | 0.137 |
| *`Gemma4-8B (JSON, no rat.)`* | System 2 (JSON) | 6721 ms | 0.827 | 0.653 | 0.653 | **0.000** | 0.965 | 0.155 |
| *`Gemma4-8B (CoT)`* | System 2 (CoT) | 51854 ms | 0.917 | 0.833 | 0.873 | **0.000** | 0.973 | 0.050 |

---

## 📁 Repository Structure

```text
jev-decision-models-xai/
├── data/
│   ├── poc/
│   │   ├── dataset_expanded_900.parquet  # Strictly balanced N=900 cohort (300/dataset)
│   │   └── dataset_expanded_450.parquet  # Perturbation & control N=450 cohort (150/dataset)
│   ├── raw/
│   │   └── tensor_trust_300.jsonl        # Uniform N=300 guardrail benchmark (75/sub-cohort)
│   ├── expanded/
│   │   └── adaption_entities.json        # Expanded clinical notes & code-word pools
│   └── planted_v2/
│       └── cases.json                    # Full 300-case Planted System-Rule v2 suite (50/regime)
├── docs/                                 # Static GitHub Pages interactive XAI demo
│   ├── index.html                        # Dual-mode web UI (static showcase + live Ollama)
│   └── examples.json                     # Pre-computed 256-coalition S1-SHAP / LIME attributions
├── jev_xai/                              # Core Python framework
│   ├── client.py                         # Typed schema client (Ollama System 1 / Jev)
│   ├── system2_baseline.py               # Same-backbone & cross-family System 2 (1-Tok/JSON/CoT)
│   ├── attribution.py                    # LOO, LIME, KernelSHAP, S1-SHAP
│   ├── web_demo.py                       # Real-time streaming guardrail XAI server & static exporter
│   ├── eval_tensor_trust.py              # Adversarial prompt-injection benchmark & SHAP timings
│   ├── experiment.py                     # Deterministic SQLite caching & calibration evaluation
│   ├── interference_controls.py          # Ordering, permutation, and neutral dummy controls
│   ├── posthoc_calibration.py            # 5-fold cross-fitted Temperature/Platt scaling & E-AURC
│   ├── planted_v2.py                     # Unconditional adherence, trigger recovery & SII gates
│   ├── run_benchmarks.py                 # Unified benchmark, ablation, CoT & statistical audit CLI
│   ├── make_all_tables.py                # Automated LaTeX table generator (all tables)
│   └── generate_paper_figures.py         # Publication-grade figure generator
├── results/                              # Raw Parquet outputs & JSON summaries
├── tests/                                # Automated unit test suite
├── pyproject.toml                        # Project dependencies
└── README.md
```

---

## 🚀 Quickstart

### 1. Installation

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/) (or `pip`):

```bash
git clone https://github.com/j2launay/jev-decision-models-xai.git
cd jev-decision-models-xai
uv sync
```

### 2. Model Setup via Ollama (`v0.40.16`)

Start Ollama locally with concurrent workers enabled (`OLLAMA_NUM_PARALLEL=4`) and pull the evaluated checkpoints:

```bash
ollama serve
ollama pull laya:latest
ollama pull tev1:0.8b
ollama pull d1:3b-q8_0
ollama pull tev1:latest
ollama pull nimble:latest
ollama pull clef-flash:latest
ollama pull clef:27b
ollama pull qwen3.5:4b-q8_0
ollama pull gemma4:latest
```

### 3. Reproducing Statistical Audits, Tables, and Figures

```bash
# Run unit tests
uv run pytest -q

# Recompute post-hoc recalibration & zero-GPU statistical audit (cluster CIs, McNemar/Wilcoxon, breakdowns)
uv run python -m jev_xai.posthoc_calibration
uv run python -m jev_xai.run_benchmarks --stats

# Regenerate all LaTeX tables and publication figures
uv run python -m jev_xai.make_all_tables
uv run python -m jev_xai.generate_paper_figures
```

### 4. Running Benchmarks & Ablations Against Ollama

```bash
# Unified latency/determinism profiling, Triage Noul ablation, and CoT evaluation
uv run python -m jev_xai.run_benchmarks --profiling --noul-ablation --cot

# Standalone Tensor Trust guardrail evaluation (N=300)
uv run python -m jev_xai.eval_tensor_trust --model tev1:latest
```

### 5. Interactive Prompt-Injection Guardrail & XAI Demo

An interactive web inspector ([live GitHub Pages showcase](https://j2launay.github.io/jev-decision-models-xai/)) lets you inspect System-1 guardrail predictions alongside token-level **S1-SHAP (Logit)**, **LIME**, and **KernelSHAP (Prob)** attributions computed from shared coalitions:

- **Static GitHub Pages Mode:** Browse 12 curated prompts across all four Tensor Trust cohorts (*Instruction Hijacking*, *Secret Extraction*, *Hard Benign*, *Standard Benign*) pre-computed at `M=256` coalitions across all three evaluated architectural families (`Tev1-4B`, `d1-3B`, and `Laya-421M`), with instantaneous switching across models and explanation methods.
- **Live Local Mode (Custom Prompts):** Run the streaming backend against your local Ollama instance to evaluate arbitrary prompts in quasi real-time:

```bash
# Launch live web interface at http://127.0.0.1:8051
uv run python -m jev_xai.web_demo --open

# Regenerate docs/examples.json (256 coalitions per example)
uv run python -m jev_xai.web_demo --export-static
```

---

## 🔒 Reproducibility

- **Bit-Identical Determinism:** All model responses are cached in local SQLite databases indexed by `SHA-256(model_weight_digest + canonical_payload)` preserving JSON key ordering for serialization-order and option-permutation controls.
- **Unified Runtime Accounting:** All reported numbers are unified under Ollama `v0.40.16` over loopback IPv4 (`127.0.0.1` keep-alive), with latencies measured strictly on uncached calls.
- **Zero-Overhead Black-Box XAI:** `S1-SHAP` reuses the exact same memoized coalitions as probability-space `KernelSHAP` with zero extra model queries and zero weight/gradient access.

---

## 📖 Citation

If you find this work, codebase, or benchmark useful in your research, please cite:

```bibtex
@article{delaunay2026confidence,
  title   = {Can the Confidence and Decisions of System 1 Models Be Trusted? An Explainability and Perturbation Audit of Jev-Style Decision Models},
  author  = {Delaunay, Julien},
  journal = {arXiv preprint arXiv:2611.12521},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.12521}
}
```

---

## 📄 License

This repository is licensed under the [MIT License](LICENSE).
