# SGP: Version-Consistent Recurring Concept Reactivation Under Delayed Feedback in Apache Kafka Streams

Reproducible Apache Kafka (KRaft) + River streaming benchmark, invariant-tested **Statistical-Gene Pool (`SGP`)** implementation, and 6-page IEEE manuscript:

> **SGP: Replay-Free Statistical-Gene Model Pooling for Recurring Concept Drift in Apache Kafka Streams**
> Tran Duy Khai*, Vo Duc Luat — School of Data & AI, Duy Tan University, Da Nang, Viet Nam (`tranduykhai@dtu.edu.vn`)

## Core Research Thesis

Without historical sample replay and under bounded algorithm memory ($M_{\text{algorithm}}$), **SGP** reactivates recurring classification models before delayed labels arrive when covariate shifts accompany recurrence, escapes the **Reset-Blindness Trap** via **Tentative Proactive Switching with Delayed-Label Verification & Rollback/Spawn** when $P(X)$ recurs with altered $P(Y \mid X)$, preserves prediction provenance and historical event-time detector errors ($e_{\text{emit}}$), and avoids false proactive switching under evaluated non-recurring and stationary-$P(X)$ controls.

### Verified Highlights (P0-Fixed Live Kafka, Python 3.14.7, River 0.27.0)

- **Automated Invariant Suite (`tests/test_sgp_invariants.py`, 7 tests covering 8 invariants — `OK`):** Verifies zero label leakage, strict stale-label routing & explicit eviction dropping (`0` misrouted), exact prediction provenance (`cand`, `prev`, `-1` shadow), persistent rejection blocking in `B_blk`, historical `e_emit` into the detector, frozen uncorrupted rollback/spawn, paired McNemar probe significance gate (`z = 1.64`), and bounded internal state.
- **10k → 1,000,000-Sample Bounded-Memory Proof (`run_memory_scaling.py`):** Under `d = 200` and 200 concept drifts (192 LRU evictions), live `M_algorithm` stays flat from 50k to 1M samples (**`977.4 → 1,062.2 KB`**, peak `1.44 MB`), with `pool <= 5`, `blocked <= 4`, `alarms <= 256`, `49,320` stale labels routed, `8,606` dropped cleanly, and `0` misrouted.
- **Recurring Reactivation under Fixed Delay (`RBF_Reocc`, 15 features, 4 classes, 5 seeds / 15 transitions):**
  - `d = 200`: **1.000 Precision / 1.000 Recall (15/15)**, **0.0 False Proactive Switches**, **123.0-sample pre-label lead time**, lifting delay-window accuracy from `0.238` (DDM) / `0.249` (`ErrorPool`) to **`0.550`** (`SGP`, `+31.2` pts; `SGP-ADWIN` `0.560`, Oracle `0.879`) at `14.8 µs/sample` (`-24%` via strided scan).
  - `d = 500`: **417.8-sample lead time**, lifting delay-window accuracy from `0.235` (DDM) to **`0.724`** (`+48.9` pts; overall Acc `0.786` vs. DDM `0.739`, Oracle `0.802`; `M1 = 0.635` vs. DDM `0.405`), with **100% verification confirmation**.
- **Escaping the Reset-Blindness Trap (`RBF_Trap`, $P_1(X)$ recurs at $t=9000$ with flipped labels):**
  - `d = 200`: `SGP-NoVerify` collapses to `0.087` on Trap $[9\text{k}, 10\text{k})$ (`0.674` overall Acc, `-14.4` pts vs. DDM); verified **`SGP`** catches 100% of traps via *Reject & Spawn* (`0` rollbacks), recovering **`+49.4` pts** (`0.580`) and reaching **`0.821`** overall Acc (`DDM 0.818`); verified **`SGP-ADWIN`** eliminates ping-pong (`0` rollbacks) and recovers **`+36.8` pts** (`0.241 → 0.609`).
- **Real-World `INSECTS` & `Elec2` (`202,296` samples):**
  - `Ins_Reocc_Bal` (`d = 200`): Verified **`SGP`** (DDM) achieves top `M1` (`0.065`) and lowest false alarms (`21`), doubles 500-sample recurring recovery (`0.310` vs. `DDM 0.156`) and hits **`0.408`** 1000-sample recovery (`+10.1` pts over `DDM 0.307`) at `32.4 µs/sample` (`-43%` via strided scan), while **`SGP-ADWIN`** achieves top overall accuracy **`0.648`** (`31.1 µs/sample`).
  - `d = 0`: `SGP` (DDM) leads $M_1$ across all 3 `INSECTS` (`0.093 / 0.235 / 0.099`) with fewest false alarms (`18 / 7 / 9`), paired McNemar gate lifts `Ins_Abr_Bal` Acc (`0.601 → 0.617`, reuses `4 → 1`) and cuts `Elec2` alarms by `54.4%` (`73` vs. `160` DDM), while `SGP-ADWIN` reaches top observed Acc on `Ins_Reocc_Bal` (`0.675`).

---

## Repository Structure

```text
.
├── cep_pool.py               # SGP (Tentative Proactive Switching + Verification/Rollback + Provenance + e_emit), ErrorPool, CentroidPool
├── producer.py               # Kafka producer (RBF_Reocc, RBF_Trap, RBF_Virtual, Agrawal_NonRec, Sine, SEA, INSECTS, Elec2)
├── consumer.py               # Parallel Kafka consumer with streaming CSV writer & bounded pending-label queue
├── metrics.py                # Bounded [0, 1] evaluation protocol (M1, TDR, FAR, MTD_norm)
├── tests/
│   └── test_sgp_invariants.py # Automated unit tests for all 7 delayed-feedback & bounded-memory invariants
├── run_memory_scaling.py     # 10k -> 1,000,000-sample bounded algorithm memory proof
├── run_benchmark.py          # Core 5-seed synthetic, ablation, delay, and real-world Kafka runner
├── run_level2_benchmarks.py  # ARF-10 Pareto, hyperparameter sensitivity (theta_g, W_p), live 2-process Kafka telemetry
├── run_level3_benchmarks.py  # Single-thesis live Kafka suite (RBF_Reocc, RBF_Trap, RBF_Virtual, Agrawal_NonRec, INSECTS d=200, RAM)
├── plot_results.py           # Generates IEEE figures (.png/.pdf) and LaTeX/Markdown tables
├── docker-compose.yml        # Single-node Apache Kafka (KRaft mode, localhost:9092)
├── paper/main.tex            # 6-page IEEEtran conference manuscript
└── results/                  # Benchmark CSVs and publication figures (results/figures/)
```

---

## Quick Verification & Reproduction

```bash
# 1. Setup environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run automated 7-invariant unit tests & 1M-sample bounded-memory scaling proof
python -m unittest discover -s tests -v
python run_memory_scaling.py

# 3. Start local Apache Kafka (KRaft) & run full live Kafka benchmarks
docker compose up -d
python run_benchmark.py
python run_level3_benchmarks.py
python run_level2_benchmarks.py

# 4. Regenerate all IEEE figures and LaTeX tables
python plot_results.py
```
