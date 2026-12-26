# SGP: Adaptive Concept Drift Detection and Recurring Regime Adaptation with Apache Kafka and Statistical-Gene Model Pooling

Official implementation, reproducible benchmark suite, and IEEE LaTeX manuscript for:

> **Adaptive Concept Drift Detection and Recurring Regime Adaptation in Streaming Pipelines Using Apache Kafka and Statistical-Gene Model Pooling**
> Tran Duy Khai, Vo Duc Luat — School of Data & AI, Duy Tan University, Da Nang, Viet Nam

![Closed-Loop Kafka--River and SGP Pipeline](results/figures/fig0_pipeline.png)

## Overview

Online classifiers deployed behind message brokers such as Apache Kafka face two practical bottlenecks:
1. **Hard-reset forgetting under recurring drift:** Standard supervised detectors (`ADWIN`, `DDM`, `Page-Hinkley`) discard converged learners on every alarm, forcing slow relearning whenever a prior data regime returns.
2. **Delayed supervision:** Real-world label latency postpones error-based drift alarms and degrades predictions across the delay horizon.

This repository introduces **`SGP` (Statistical-Gene Pool)**, a replay-free model pooling mechanism adapted from Continuous Evolution Pool (CEP) to supervised classification streams, evaluated inside a live **Apache Kafka → River** prequential pipeline under the bounded $[0, 1]$ evaluation protocol of Iovine et al. (2026).

### Key Features

- **Replay-Free $O(1)$ Statistical Genes (`cep_pool.py`):** Fingerprints each concept using Welford's $O(1)$ recursive mean/variance for both global marginal feature statistics $P(X)$ and local class-conditional statistics $P(X \mid Y)$ with class priors $P(Y)$, compared via normalized 1D Gaussian Wasserstein-2 distance.
- **Probe, Retrieval, Spawning, and LRU Eviction:** Upon drift detection, `SGP` archives the active `HoeffdingTreeClassifier`, runs an $80$-sample probe window with a shadow tree, retrieves the closest archived specialist if distance $\le \theta_g = 0.12$ (or spawns a new concept), and bounds memory via least-recently-used (LRU) eviction.
- **Reproducible Kafka--River Streaming Architecture (`producer.py`, `consumer.py`, `docker-compose.yml`):** Single-node KRaft Apache Kafka ensures deterministic event ordering across all detectors in parallel, with configurable FIFO label delay ($d \in \{0, 50, 200, 500\}$) and isolated compute-latency tracking ($\mu$s/sample).
- **Principled $[0, 1]$ Evaluation Protocol (`metrics.py`):** Finite detection window ($D_{\max} = 1000$), explicit separation of repeated alarms from false alarms, True Detection Rate ($\text{TDR}$), False Alarm Rate ($\text{FAR}$), normalized Mean Time to Detect ($\text{MTD}_{\text{norm}}$), and composite score $M_1 = \text{TDR} \cdot (1 - \text{FAR}) \cdot (1 - \text{MTD}_{\text{norm}})$.
- **Synthetic & Real-World Benchmarks (`run_benchmark.py`, `plot_results.py`):** Covers four synthetic streams (`Agrawal_Abr`, `SEA_Abr`, `SEA_Grad`, `Sine_Reocc`), component ablations (`Sine_Multi`, extended `SEA_Abr`), delayed-feedback sweeps, Friedman--Nemenyi statistical testing, and four real-world River streams (`Ins_Abr_Bal`, `Ins_Grad_Bal`, `Ins_Reocc_Bal`, `Elec2` — $202{,}296$ real samples).

## Repository Structure

```text
.
├── cep_pool.py           # SGP (Statistical-Gene Pool) core: O(1) genes, probe, LRU pool
├── producer.py           # Kafka stream producer (synthetic + INSECTS/Elec2 real-world streams)
├── consumer.py           # Parallel Kafka -> River prequential evaluator with FIFO label delay
├── metrics.py            # Bounded [0, 1] drift metrics (M1, TDR, FAR, MTD_norm)
├── run_benchmark.py      # End-to-end automated benchmark runner (synthetic, ablation, delay, real)
├── plot_results.py       # Generates publication-grade IEEE figures, tables, and Friedman stats
├── docker-compose.yml    # Single-node Apache Kafka (KRaft mode) broker setup
├── requirements.txt      # Python dependencies
├── paper/
│   └── main.tex          # 6-page IEEEtran conference paper source
└── results/
    ├── summary.csv           # 5-seed synthetic benchmark results
    ├── ablation_summary.csv  # Component ablation results (Full, NoLocal, NoGlobal, NoElim)
    ├── delay_summary.csv     # Delayed feedback sweep results (d in {0, 50, 200, 500})
    ├── real_summary.csv      # Real-world INSECTS & Elec2 results
    ├── log_*.csv             # Step-by-step logs for rolling-error curves
    └── figures/              # Generated PDF/PNG figures, LaTeX/Markdown tables, Friedman stats
```

## Quick Start

### 1. Prerequisites
- **Docker** & **Docker Compose** (for Apache Kafka)
- **Python 3.11+**

### 2. Install Python Environment

```bash
git clone https://github.com/TranKhai19/SGP.git
cd SGP

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Start Apache Kafka (KRaft Mode)

```bash
docker compose up -d
```

Verify that the `kafka-drift` container is healthy and listening on `localhost:9092`:

```bash
docker ps
```

## Reproducing Experiments

### Full Benchmark Suite (Synthetic + Ablation + Delayed Feedback + Real-World)

Run the complete benchmark matrix over live Apache Kafka (matches the paper's 5-seed protocol):

```bash
python run_benchmark.py \
  --datasets SEA_Abr,SEA_Grad,Sine_Reocc,Agrawal_Abr \
  --seeds 42,43,44,45,46 \
  --samples 10000 \
  --ablation \
  --delay-sweep \
  --real-world \
  --fresh
```

### Generate All Figures, Tables, and Statistical Tests

To regenerate all IEEE figures (`fig1`–`fig6`), Markdown/LaTeX result tables, and Friedman--Nemenyi statistics from `results/`:

```bash
python plot_results.py
```

### Single Custom Stream Run (Producer + Consumer)

You can also run an isolated stream manually:

```bash
python producer.py --dataset Sine_Reocc --seed 42 --samples 10000 --delay 0 --topic demo-stream
python consumer.py --topic demo-stream --group-id demo-grp --cep-detector ddm
```

Stop Kafka when finished:

```bash
docker compose down
```

## Key Experimental Findings

### Synthetic Streams (5 Seeds, Mean $\pm$ Std)
- **`Sine_Reocc` (Recurring Drift):** `SGP` achieves the shortest detection delay ($\text{MTD}_{\text{norm}} = 0.019$), highest overall accuracy ($0.944$), and highest post-drift accuracy ($0.896$ vs.\ $0.870$ DDM, $0.850$ ADWIN, $0.820$ Page-Hinkley), while exposing a sensitivity trade-off ($\text{FAR} = 0.618$, $M_1 = 0.374$) caused by post-cooldown alarms during early tree growth.
- **`Agrawal_Abr` (Non-Recurring Fallback):** `SGP` matches DDM identically across all accuracy and detection metrics ($M_1 = 0.468$, Acc $0.826$, Post-Drift Acc $0.639$, $\text{FAR} = 0.000$).
- **Friedman--Nemenyi Test ($N = 20$ blocks, $k = 4$, $\alpha = 0.05$):** $\chi^2 = 29.5131$, $p = 0.000002$, $\text{CD} = 1.0488$. Average ranks (lower is better): `DDM` ($1.450$), `SGP` ($2.200$, statistically tied with DDM), `ADWIN` ($2.825$), `PageHinkley` ($3.525$).
- **Ablation (`Sine_Multi`):** Removing the local class-conditional gene (`SGP_NoLocal`) drops post-drift accuracy from $0.766$ to $0.671$; disabling LRU eviction (`SGP_NoElim`) expands archived pool size from $1.00$ to $2.33$ models.

### Real-World Validation (`INSECTS` & `Elec2`, $202{,}296$ Samples)
- **`Ins_Reocc_Bal`:** `SGP` attains the highest $M_1$ ($0.109$), nearly doubling DDM ($0.057$) and ADWIN ($0.053$) and tripling Page-Hinkley ($0.035$), with $\text{TDR} = 1.000$ and $4$ pool reuses.
- **Alarm Stability:** Across all three `INSECTS` streams, `SGP` triggers the fewest false alarms ($29$ total vs.\ $51$ DDM, $75$ ADWIN, $114$ Page-Hinkley — a **$43.1\%$--$74.6\%$ reduction**). On `Elec2`, it cuts total alarms by **$59.4\%$** relative to DDM ($65$ vs.\ $160$) with $56$ pool reuses across $4$ archived models.

## Compiling the Paper

The camera-ready 6-page IEEE LaTeX manuscript is located at [`paper/main.tex`](paper/main.tex). Upload `paper/main.tex` together with the figures in `results/figures/` to Overleaf (or compile locally with `pdflatex`) using `\documentclass[conference]{IEEEtran}`.

## Authors & Contributors

- **Tran Duy Khai** — School of Data & AI, Duy Tan University (`tranduykhai@dtu.edu.vn`)
- **Vo Duc Luat** — School of Data & AI, Duy Tan University (`voducluat@dtu.edu.vn`, `luatducvo0106@gmail.com`)

## Citation

If you use this codebase or benchmark in your research, please cite:

```bibtex
@inproceedings{tran2027sgp,
  author    = {Tran, Duy Khai and Vo, Duc Luat},
  title     = {Adaptive Concept Drift Detection and Recurring Regime Adaptation in Streaming Pipelines Using Apache Kafka and Statistical-Gene Model Pooling},
  booktitle = {Proc. IEEE-ICCITX.0},
  year      = {2027}
}
```
