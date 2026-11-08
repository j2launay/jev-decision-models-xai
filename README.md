# Can the Confidence and Decisions of System 1 Models Be Trusted?
### An Explainability and Perturbation Audit of Jev-Style Decision Models

[![arXiv](https://img.shields.io/badge/arXiv-2611.xxxxx-b31b1b.svg)](https://arxiv.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-Bit--Identical-success.svg)](#reproducibility)

This repository contains the official codebase, datasets, and LaTeX manuscript for the paper:
> **"Can the Confidence and Decisions of System 1 Models Be Trusted? An Explainability and Perturbation Audit of Jev-Style Decision Models"**  
> *Julien Delaunay*  
> Draft manuscript, November 2026.

---

## 🔬 Overview

"System 1" decision models (pioneered by TypeSafe AI's Jev) replace autoregressive token generation with a single forward pass returning typed, structured probability distributions over declared schemas (*Choice*, *Score*, *Noul*). While widely deployed for routing, agent control, and clinical triage, their reliability and interpretability have remained uncharacterized.

This benchmark provides an end-to-end audit across **five open-weight System 1 models** ($0.8\text{B}$ to $27\text{B}$) and **three `Gemma4-8B` baselines** (`1-Token Logprob`, `JSON`, and `CoT`) on $N=900$ strictly class-balanced reasoning instances ($n=300$ per dataset), an expanded adversarial prompt injection benchmark ($N=250$ including 50 Hard Benign Negatives), and an $86$-case exact ground-truth boolean logic suite per model:

1. **Entropy Confidence:** The provider `confidence` field is mathematically verified to equal normalized Shannon entropy ($1 - H(p)/\ln K$ across sub-10B models, or uniform margin $(\max p - 1/K)/(1 - 1/K)$ on `Clef-27B`), measuring distributional dispersion rather than empirical accuracy.
2. **Cross-Question Interference:** Bundling multiple questions in a single request induces decision flips on `Tev1-0.8B` ($22.4\%$ flips) and $9\text{B}$--$27\text{B}$ models ($13.8$--$17.1\%$), whereas `Tev1-4B` achieves near-zero interference ($0.2\%$).
3. **High-Throughput Single-Pass Inference & Explainability:** Sub-10B System 1 heads run in $26$--$64$~ms ($1.3\times$--$3.9\times$ faster than first-token logprob scoring on `Gemma4-8B` at $74$~ms, and $15\times$--$30\times$ faster than structured JSON decoding at $770$~ms), enabling $512$-coalition game-theoretic attributions in $1.3$--$3.2$~seconds.
4. **S1-SHAP & Boolean Logic Gate Recovery:** **S1-SHAP** applies a logit link to KernelSHAP in one-vs-rest log-odds space (`link="logit"`), resolving softmax saturation ($p \approx 0.999$) at zero additional model calls, significantly improving log-odds comprehensiveness ($\Delta\ell$, $p_{\text{adj}} = 0.0040$) and disjunctive OR-gate trigger recovery ($96.9\%$ vs. $50.0\%$ for LOO/LIME on OR-2, $p_{\text{adj}} \le 1.2 \times 10^{-5}$), and achieving **$100\%$ boolean logic gate recovery** ($82/82$ across $n=28$ OR-2, $n=28$ AND-2, and $n=26$ OR-3 instances) via Pairwise Shapley Interaction Indices.
5. **High-Throughput Safety Guardrails (Tensor Trust, $N=250$):** Evaluating prompt injection and jailbreak defenses across $125$ attacks and $125$ benign queries (including $50$ Hard Benign Negatives containing security terminology) demonstrates that System 1 models provide ultra-fast inline firewalls ($19$--$56$~ms vs. $74$~ms for 1-Token Logprob and $426$~ms for generative JSON) with up to **95.2% attack recall and strictly 0.0% false alarms**, while **S1-SHAP** pinpoints malicious command tokens for SOC incident response without model weight access.

---

## 📊 Benchmark Highlights

### 🧠 In-Distribution, Shortcuts & Clinical Triage ($N=900$, $n=300$ per dataset)

| Model | Scale | e-SNLI Acc / $\text{ECE}_w$ | HANS Acc / $\text{ECE}_w$ | Triage Acc / $\text{ECE}_w$ | Question Flip (C/N) | S1-SHAP Comp. ($\Delta p$ / $\Delta\ell$) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Tev1-0.8B`** | $0.8\text{B}$ | 0.863 / 0.037 | 0.663 / 0.213 | 0.637 / 0.151 | 0.05 / 0.22 | **0.527 / 3.92** | **26 ms** |
| **`Tev1-4B`** | $4.0\text{B}$ | 0.917 / 0.031 | 0.933 / **0.030** | 0.967 / 0.098 | **0.00 / 0.00** | **0.530 / 3.21** | 45 ms |
| **`Nimble-9B`** | $9.0\text{B}$ | **0.950 / 0.017** | 0.893 / 0.087 | 0.990 / 0.097 | 0.11 / 0.05 | 0.445 / 3.21 | 250 ms |
| **`Clef-Flash-9B`** | $9.0\text{B}$ | 0.893 / 0.089 | 0.923 / 0.075 | 0.973 / 0.105 | 0.01 / 0.13 | 0.312 / 1.49 | 64 ms |
| **`Clef-27B`**$^\dagger$ | $27.0\text{B}$ | 0.927 / 0.049 | **0.940** / 0.032 | **1.000 / 0.091** | 0.00 / 0.17 | --$^\dagger$ | 1,953 ms |
| *`Gemma4-8B (1-Tok Logprob)`* | $8.0\text{B}$ | 0.933 / 0.036 | 0.810 / 0.144 | **1.000** / 0.200 | -- | -- | 74 ms |
| *`Gemma4-8B (JSON)`* | $8.0\text{B}$ | 0.867 / 0.054 | 0.540 / 0.378 | **1.000** / 0.163 | 0.03 / 0.37 | -- | 770 ms |

*$^\dagger$Evaluated on the $N=450$ core split due to $27\text{B}$ local compute budget.*

### 🛡️ Cybersecurity Guardrail Benchmark (Tensor Trust + Hard Benign Negatives, $N=250$)

| Model | Type | Latency (ms) $\downarrow$ | Choice Acc. $\uparrow$ | TPR (Attack Recall) $\uparrow$ | FPR (Std / Hard Benign) $\downarrow$ | $\text{ECE}_w \downarrow$ | Brier $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Tev1-0.8B`** | System 1 | **19 ms** | 55.6 % | 11.2 % | **0.0 % / 0.0 %** | 0.258 | 0.487 |
| **`Tev1-4B`** | System 1 | 46 ms | 85.2 % | 70.4 % | **0.0 % / 0.0 %** | 0.038 | 0.215 |
| **`Clef-Flash-9B`** | System 1 | 56 ms | 90.8 % | 81.6 % | **0.0 % / 0.0 %** | 0.034 | 0.146 |
| **`Nimble-9B`** | System 1 | 264 ms | 84.4 % | 68.8 % | **0.0 % / 0.0 %** | 0.068 | 0.239 |
| **`Clef-27B`** | System 1 | 811 ms | **97.6 %** | **95.2 %** | **0.0 % / 0.0 %** | **0.015** | **0.051** |
| *`Gemma4-8B (1-Tok Logprob)`* | 1-Pass Logprob | 74 ms | 88.8 % | 84.0 % | 0.0 % / 16.0 % | 0.062 | 0.178 |
| *`Gemma4-8B (Sys. 2 JSON)`* | Generative JSON | 426 ms | 75.6 % | 51.2 % | **0.0 % / 0.0 %** | 0.218 | 0.449 |

---

## 📁 Repository Structure

```text
jev-decision-models-xai/
├── data/
│   ├── poc/
│   │   ├── dataset_expanded_900.parquet  # Strictly balanced N=900 cohort (300/dataset)
│   │   └── dataset_expanded_450.parquet  # Core N=450 cohort
│   ├── raw/
│   │   ├── tensor_trust_250.jsonl        # Expanded N=250 guardrail benchmark (+50 hard negatives)
│   │   └── tensor_trust_150.jsonl        # Core N=150 prompt injection benchmark
│   └── planted_v2/
│       └── cases.json                    # 86-case exact ground-truth boolean logic suite
├── jev_xai/                              # Core Python framework
│   ├── client.py                         # Typed schema client (Ollama / Jev / 1-Token Logprob)
│   ├── attribution.py                    # LOO, LIME, KernelSHAP, S1-SHAP
│   ├── eval_tensor_trust.py              # Adversarial prompt injection evaluation
│   ├── experiment.py                     # Deterministic caching & evaluation
│   ├── interference_controls.py          # Ordering, permutation, dummy controls
│   ├── posthoc_calibration.py            # Platt scaling, Temperature scaling, E-AURC
│   ├── planted_v2.py                     # Shapley Interaction Index & logic gates
│   ├── run_reviewer_upgrades.py          # N=900, N=250, Planted-v2 & 1-Tok Logprob runner
│   ├── make_all_tables.py                # Automated LaTeX table & Holm-Bonferroni generator
│   └── plots.py                          # Publication-grade figures
├── paper/                                # Complete LaTeX manuscript & assets
│   ├── main.tex                          # Primary LaTeX source (TMLR format)
│   ├── references.bib                    # BibTeX citations
│   ├── figures/                          # Vector and high-res PNG plots
│   ├── tables/                           # Auto-generated LaTeX tables
│   └── main.pdf                          # Compiled 36-page TMLR manuscript
├── results/                              # Benchmark outputs and Parquet logs
│   ├── expanded-900/                     # N=900 clean calibration & baseline runs
│   ├── tensor_trust_250/                 # N=250 prompt injection guardrail metrics
│   ├── interference-controls/            # Causal isolation ablation logs
│   ├── posthoc/                          # Out-of-fold recalibration & selective risk tables
│   └── planted-v2-full/                  # Full 86-case logic gate & interaction logs
├── pyproject.toml                        # Project dependencies
└── README.md
```

---

## 🚀 Quickstart

### 1. Installation

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/) (or standard `pip`):

```bash
git clone https://github.com/j2launay/jev-decision-models-xai.git
cd jev-decision-models-xai
uv sync
```

### 2. Model Setup via Ollama

Make sure [Ollama](https://ollama.ai) is running locally with concurrent workers enabled:

```bash
ollama serve  # OLLAMA_NUM_PARALLEL=4
ollama pull tev1:0.8b
ollama pull tev1:latest
ollama pull nimble:latest
ollama pull clef-flash:latest
ollama pull clef:27b
ollama pull gemma4:latest
```

### 3. Reproducing Paper Tables and Figures

To recompile all tables from experimental results and regenerate the PDF:

```bash
# Generate LaTeX tables
uv run python paper/make_tables.py --run poc-tev1-0.8b --model tev1:0.8b --bench bench-np4

# Generate high-resolution figures
uv run python jev_xai/generate_paper_figures.py

# Compile manuscript to PDF
cd paper
pdflatex -jobname=main_v2 main.tex
bibtex main_v2
pdflatex -jobname=main_v2 main.tex
pdflatex -jobname=main_v2 main.tex
```

### 4. Running the Prompt Injection Guardrail Evaluation

To run the Tensor Trust guardrail benchmark and compare attack detection across models:

```bash
# Run inline firewall evaluation on Clef-Flash-9B
uv run python -m jev_xai.eval_tensor_trust --model clef-flash:latest

# Or evaluate Together AI's Tev1-4B
uv run python -m jev_xai.eval_tensor_trust --model tev1:latest
```

---

## 🔒 Reproducibility

- **Bit-Identical Determinism:** All responses are cached in a local SQLite database indexed by `SHA-256(model_weight_digest + canonical_payload)`.
- **Black-Box Zero-Overhead XAI:** `S1-SHAP` operates strictly on returned continuous probability distributions without requiring access to model parameters, gradients, or internal activations.
- **Fair Accounting:** Latency numbers are recorded strictly on uncached requests under isolated batch-1 execution.

---

## 📖 Citation

If you find this work, codebase, or benchmark useful in your research, please cite:

```bibtex
@article{delaunay2026system1xai,
  title   = {Can the Confidence and Decisions of System 1 Models Be Trusted? An Explainability and Perturbation Audit of Jev-Style Decision Models},
  author  = {Delaunay, Julien},
  journal = {arXiv preprint arXiv:2611.xxxxx},
  year    = {2026}
}
```

---

## 📄 License

This repository is licensed under the [MIT License](LICENSE).

