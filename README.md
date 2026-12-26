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
- **Two-Stage Safety-Gated Retrieval & Asymmetric Reset:** Upon drift detection, `SGP` archives the active `HoeffdingTreeClassifier`, runs an $80$-sample probe window with a shadow tree, verifies the closest archived specialist via both gene distance ($\le \theta_g = 0.15$) and a probe-error safety gate ($\text{err}(h_{i^*}) \le 0.95 \cdot \text{err}(h_{\text{sh}})$), applies asymmetric DDM reset (shadow warm-start on spawn, clean reset on reuse), and bounds memory via LRU eviction.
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
├── run_benchmark.py      # Core Kafka benchmark runner (synthetic, ablation, delay, real-world)
├── run_level2_benchmarks.py # Level 2 suite (ARF-10 Pareto, theta_g/W_p sensitivity, live Kafka e2e)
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

To also run the Level 2 benchmarks (`ARF-10` ensemble Pareto, $\theta_g$/$W_p$ hyperparameter sensitivity, and live concurrent two-process Kafka end-to-end latency/throughput):

```bash
python run_level2_benchmarks.py
```

To regenerate all IEEE figures (`fig0`–`fig7`), Markdown/LaTeX result tables, and Friedman--Nemenyi statistics from `results/`:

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
- **`Sine_Reocc` (Recurring Drift):** `SGP` matches DDM's top $M_1$ ($0.844$), $\text{FAR}$ ($0.133$), and $\text{MTD}_{\text{norm}}$ ($0.026$) while achieving the highest overall accuracy ($0.946$) and highest post-drift accuracy ($0.882$ vs.\ $0.870$ DDM, $0.850$ ADWIN, $0.820$ Page-Hinkley).
- **`Agrawal_Abr`, `SEA_Abr`, `SEA_Grad`:** `SGP` matches DDM's top $M_1$ on every stream ($0.468$, $0.595$, $0.525$) with $\text{FAR} = 0.000$ and achieves the highest overall accuracy ($0.826$, $0.940$, $0.941$).
- **Friedman--Nemenyi Test ($N = 20$ blocks, $k = 4$, $\alpha = 0.05$):** $\chi^2 = 46.2737$, $p < 10^{-5}$, $\text{CD} = 1.0488$. Average ranks (lower is better): `SGP` ($1.600$, tied \#1 with `DDM` $1.600$), significantly outperforming both `ADWIN` ($3.075$) and `PageHinkley` ($3.725$).
- **Ablation (`Sine_Multi`):** Disabling the probe-error safety gate (`SGP_NoGate`) drops post-drift accuracy by $8.7$ points ($0.810 \rightarrow 0.723$); disabling LRU eviction (`SGP_NoElim`) expands archived pool size from $2.00$ to $4.33$ models.

### Real-World Validation (`INSECTS` & `Elec2`, $202{,}296$ Samples)
- **Top $M_1$ on all three `INSECTS` streams:** `SGP` ranks \#1 in $M_1$ on `Ins_Reocc_Bal` ($0.093$ vs.\ $0.057$ DDM, $0.053$ ADWIN, $0.035$ Page-Hinkley), `Ins_Abr_Bal` ($0.234$ vs.\ $0.233$ DDM), and `Ins_Grad_Bal` ($0.099$ vs.\ $0.071$ DDM).
- **Alarm Stability:** Across all three `INSECTS` streams, `SGP` triggers the fewest false alarms ($34$ total vs.\ $51$ DDM, $75$ ADWIN, $114$ Page-Hinkley — a **$33.3\%$--$70.2\%$ reduction**). On `Elec2`, it cuts total alarms by **$30.0\%$** relative to DDM ($112$ vs.\ $160$) with $22$ pool reuses and $0.838$ accuracy.

### Ensemble Pareto, Sensitivity & Live Kafka Telemetry
- **Accuracy--Latency Pareto (`ARF-10`):** On `Sine_Reocc`, single-tree `SGP` matches `ARF-10`'s post-drift accuracy ($0.882$ vs.\ $0.882$) at **$7.4\times$ lower compute latency** ($12.9$ vs.\ $95.4\;\mu$s/sample); on `Agrawal_Abr`, it edges out `ARF-10` ($0.639$ vs.\ $0.635$) at **$4.5\times$ lower latency**.
- **Live Concurrent Kafka Telemetry:** Running concurrent producer/consumer processes over `kafka-drift`, `SGP` sustains **$18{,}629$ events/s** ($p_{95} = 1.00$\,s) on `Sine_Reocc` and **$10{,}535$ events/s** ($p_{95} = 4.06$\,s) on `Elec2` — **$2.7\times$--$2.8\times$ higher throughput** and **$2.3\times$--$2.9\times$ lower $p_{95}$ queueing latency** than `ARF-10`.
- **Hyperparameter Stability:** $M_1$ stays flat at $0.844$ on `Sine_Reocc` across $\theta_g \in [0.06, 0.30]$ and $W_p \in [40, 120]$, while defaults ($\theta_g = 0.15, W_p = 80$) peak on real-world `Ins_Reocc_Bal` ($M_1 = 0.093$).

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
