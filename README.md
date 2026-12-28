# SGP: Reliable Recurring Concept Reactivation Under Delayed Feedback in Apache Kafka Streams

Reproducible Apache Kafka (KRaft) + River streaming benchmark and **Statistical-Gene Pool (`SGP`)** implementation for the IEEE conference paper:

> **SGP: Replay-Free Statistical-Gene Model Pooling for Recurring Concept Drift in Apache Kafka Streams**
> Tran Duy Khai*, Vo Duc Luat — School of Data & AI, Duy Tan University, Da Nang, Viet Nam (`tranduykhai@dtu.edu.vn`)

## Core Research Thesis

Under strictly bounded memory (no historical sample replay; bounded transient probe/verification buffers $W_p = W_v = 80$ and capped pending-label queue $d_{\max}$), **SGP** reliably reactivates previously learned classification models under delayed feedback when covariate shifts accompany recurrence, escapes the **Reset-Blindness Trap** via **Tentative Proactive Switching with Delayed-Label Verification & Rollback/Spawn** when $P(X)$ recurs with altered $P(Y \mid X)$, and preserves non-degradation when concepts do not recur or $P(X)$ is stationary.

### Key Verified Results (Live Apache Kafka, Python 3.14.7, River 0.27.0)

- **Recurring Reactivation under Delay (`RBF_Reocc`, 15 features, 4 classes, 5 seeds):**
  - `d = 200`: **1.000 Precision / 1.000 Recall**, **0.0 False Proactive Switches**, **115.1-sample pre-label lead time**, lifting delay-window accuracy $[t^*, t^*+d)$ from `0.238` (DDM) / `0.242` (`ErrorPool`) to **`0.591`** (`SGP`) and **`0.602`** (`SGP-ADWIN`; Oracle `0.879`).
  - `d = 500`: **414.7-sample lead time**, lifting delay-window accuracy from `0.235` (DDM) to **`0.680`** (`+44.5` pts; overall Acc `0.787` vs. DDM `0.739`, Oracle `0.802`), with **100% verification confirmation** (`2.6/2.6`).
- **Escaping the Reset-Blindness Trap (`RBF_Trap`, $P_1(X)$ recurs at $t=9000$ with flipped labels):**
  - Unverified proactive switching (`SGP-NoVerify`) collapses to `0.215` (`d=200`) / `0.174` (`d=500`) on Trap $[9\text{k}, 10\text{k})$ (`-11.6` / `-9.0` overall Acc vs. DDM).
  - Verified **`SGP`** catches the trap via *Reject & Spawn*, recovering **`+41.5` pts** (`0.630`) at `d=200` and **`+21.9` pts** (`0.392`) at `d=500`, achieving **top overall accuracy** (`0.823` and `0.765`, beating DDM `0.818 / 0.742` and `SGP-NoProact` `0.809 / 0.739`).
- **Boundary & Non-Degradation Controls:**
  - `Sine_Reocc` (stationary $P(X)$ pure real drift): **0.0 false proactive switches**, `1.000` supervised retrieval precision.
  - `RBF_Virtual` (pure virtual drift): `SGP` (`0.802 / 0.766`) and `SGP-ADWIN` (`0.808 / 0.782`) beat DDM (`0.782 / 0.714`) with zero negative transfer.
  - `Agrawal_NonRec` (`0→2→4→6` strictly non-recurring): **0.0 false reuses** (`0.797` at `d=0`, `0.763` vs. DDM `0.769` at `d=200`; `CentroidPool` drops to `0.697`).
- **Real-World `INSECTS` & `Elec2` (`202,296` samples):**
  - `Ins_Reocc_Bal` (`d=200`): Verified **`SGP-ADWIN`** escapes `SGP-ADWIN-NoVerify`'s Reset-Blindness Trap (`Rec1000` `0.070 → 0.293`, **4.2×**), reaching **0.655 overall accuracy (#1)** across all methods (beating ADWIN `0.640`, DDM `0.610`, `ErrorPool` `0.613`).
  - `d=0`: `SGP` (DDM) leads $M_1$ across all 3 `INSECTS` (`0.093 / 0.234 / 0.099`) with fewest false alarms (`18 / 7 / 9`), while `SGP-ADWIN` leads overall Acc on `Ins_Reocc_Bal` (`0.670`) and `Ins_Abr_Bal` (`0.645`).
- **Strictly Bounded Total Memory ($M_{\text{total}}$):** `18.0 KB` (`Sine_Reocc`), `101.7 / 113.6 KB` (`RBF_Reocc` `d=0/200`), and `237.1 / 264.5 KB` (`Ins_Reocc_Bal` 80k samples, `d=0/200`).

---

## Repository Structure

```text
.
├── cep_pool.py               # SGP (Tentative Proactive Switching + Verification/Rollback), ErrorPool, CentroidPool
├── producer.py               # Kafka producer (RBF_Reocc, RBF_Trap, RBF_Virtual, Agrawal_NonRec, Sine, SEA, INSECTS, Elec2)
├── consumer.py               # Parallel Kafka consumer with bounded pending-label queue & --no-verify / --no-proactive flags
├── metrics.py                # Bounded [0, 1] evaluation protocol (M1, TDR, FAR, MTD_norm)
├── run_benchmark.py          # Core 5-seed synthetic, ablation, delay, and real-world Kafka runner
├── run_level2_benchmarks.py  # ARF-10 Pareto, hyperparameter sensitivity (theta_g, W_p), live 2-process Kafka telemetry
├── run_level3_benchmarks.py  # Single-thesis live Kafka suite (RBF_Reocc, RBF_Trap, RBF_Virtual, Agrawal_NonRec, INSECTS d=200, RAM)
├── plot_results.py           # Generates IEEE figures (.png/.pdf) and LaTeX/Markdown tables
├── docker-compose.yml        # Single-node Apache Kafka (KRaft mode, localhost:9092)
├── paper/main.tex            # 6-page IEEEtran conference manuscript
└── results/                  # Benchmark CSVs and publication figures (results/figures/)
```

---

## Quick Reproduction

```bash
# 1. Start local Apache Kafka (KRaft mode)
docker compose up -d

# 2. Setup Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Run core + single-thesis + deployment benchmarks over live Kafka
python run_benchmark.py
python run_level3_benchmarks.py
python run_level2_benchmarks.py

# 4. Regenerate all IEEE figures and LaTeX tables
python plot_results.py
```

Outputs are written to `results/` and `results/figures/`, ready to compile with `paper/main.tex` on Overleaf (`pdfLaTeX`, `IEEEtran`).
