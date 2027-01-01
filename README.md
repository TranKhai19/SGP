# SGP: Replay-Free Statistical-Gene Model Pooling for Recurring Concept Drift in Apache Kafka Streams

Reproducible Apache Kafka (KRaft) + River streaming benchmark, invariant-tested **Statistical-Gene Pool (`SGP`)** implementation, published recurring-drift baselines (**RCD**, **ECPF**, **DDM+CD80**, **ADWIN+CD80**), and 6-page IEEE manuscript:

> **SGP: Replay-Free Statistical-Gene Model Pooling for Recurring Concept Drift in Apache Kafka Streams**
> Tran Duy Khai\*, Vo Duc Luat — School of Data & AI, Duy Tan University, Da Nang, Viet Nam (`tranduykhai@dtu.edu.vn`)

## Core Research Thesis

Without historical sample replay across drift boundaries and under bounded algorithm memory ($M_{\text{algorithm}}$), **SGP** reactivates recurring classification models before delayed labels arrive when covariate shifts accompany recurrence, escapes the **Reset-Blindness Trap** via **Strided Tentative Proactive Switching with Delayed-Label Verification & Rollback/Spawn** when $P(X)$ recurs with altered $P(Y \mid X)$, preserves exact prediction provenance and historical event-time detector errors ($e_{\text{emit}}$), and avoids false proactive switching under evaluated non-recurring, evicted-specialist, and stationary-$P(X)$ controls.

### Verified Highlights (Live Apache Kafka, Python 3.14.7, River 0.27.0)

- **Automated Invariant Suite (`tests/test_sgp_invariants.py`, 7 tests covering 8 invariants — `OK`):** Verifies zero label leakage, strict stale-label isolation (including strict freezing of `h_prev`/`h_cand` during verification and explicit eviction dropping), exact prediction provenance (`cand`, `prev`, `-1` shadow), persistent rejection blocking in `B_blk`, historical `e_emit` into the detector, uncorrupted rollback/spawn, exact-binomial ($n<20$) / Yates-corrected ($n\ge 20$) one-sided McNemar probe gate, and strictly bounded internal state.
- **Recurring Reactivation Under Fixed Delay vs. Published RCD & ECPF (`RBF_Reocc`, 15 features, 4 classes, 5 seeds / 15 transitions):**
  - `d = 200`: **100% total reactivation recall (15/15; 80% [12/15] pre-label proactive recall)** at **1.000 precision**, **0 false proactive switches**, and **123.0 ± 18.5-sample lead time**, lifting delay-window accuracy to **`0.550 ± 0.093`** (`SGP-ADWIN` `0.556 ± 0.062`) vs. DDM (`0.238`, `+31.2` pts, $p=0.0024$), **RCD** (`0.234`, `+31.5` pts, $p=0.0018$), and **ECPF** (`0.241`, `+30.8` pts, $p=0.0025$) at **12.6× less RAM than RCD** (`87.1` vs. `1,096.2 KB`).
  - `d = 500`: **87% (13/15) proactive recall**, **417.8 ± 12.3-sample lead time**, lifting delay-window accuracy to **`0.721 ± 0.063`** (`+48.7` over DDM, `+48.0` over RCD, `+47.4` over ECPF; all $p=0.0003$; overall Acc `0.786` vs. Oracle `0.801`).
- **Adversarial Traps (3 Regimes, `d = 200` & `500`):**
  - **Full Cyclic Flip (`RBF_Trap`):** Verification catches 100% of traps (`5/5` at `d=200`, `2/2` at `d=500`, `0` confirmed false switches), lifting Trap `[9k,10k)` by **`+53.3` pts** (`0.087 → 0.619`, $p<0.0001$; beating RCD `0.452`) and attaining top overall Acc (`0.823` vs. DDM `0.818`, $p=0.0234$; `0.757` vs. `0.742` at `d=500$, $p=0.0267$).
  - **Partial Flip (`RBF_Trap_Partial`, 2/4 classes swapped):** Verification lifts Trap `[9k,10k)` to **`0.652 ± 0.070`** (`+17.4` over `SGP-NoVerify`, `+10.1` over RCD, `+11.5` over ECPF) and leads overall Acc at `d=500` (`0.754` vs. DDM `0.742`).
  - **Evicted Specialist (`RBF_Trap_Evicted`, `K_max = 2`):** Triggers **`0.0` false proactive switches** across all seeds (`d = 200, 500`), matching DDM identically (`0.684` / `0.508`).
- **Real-World `INSECTS` & `Elec2` (`202,296` samples) with Cooldown Controls (`DDM+CD80`, `ADWIN+CD80`):**
  - `Ins_Reocc_Bal` (`d = 200`): Verified **`SGP`** doubles 500-sample recurring recovery (**`Rec500 = 0.310`** vs. DDM `0.156`, ECPF `0.160`, RCD `0.098`) and hits **`Rec1000 = 0.408`** (`+10.1` over DDM, `+7.5` over ECPF, `+15.3` over RCD) at **5.9× less RAM than RCD** (`266.7` vs. `1,575.6 KB`), while **`SGP-ADWIN`** achieves top overall Acc (**`0.647`**) and Post-Acc (**`0.305`**).
  - `d = 0` Cooldown Control: `DDM+CD80` does **not** explain SGP's false-alarm reduction on `Ins_Reocc_Bal` (`31 → 29` vs. SGP `18`), `Ins_Grad_Bal` (`13 → 16` vs. SGP `9`), or `Elec2` (`160 → 152` vs. SGP `75`, `-50.7%` below `DDM+CD80`).
- **Clean Live Kafka Throughput & 1M-Sample Bounded Memory:**
  - Two-process concurrent Kafka burst-drain telemetry (synchronized post-assignment, `confluent-kafka 2.16.2`, 1 partition, JSON, `linger.ms=2`, `flush_every=200`, no `tracemalloc`): **`91,089 events/s`** (`6.5 µs/samp`, `p95 = 205.6 ms` vs. `DDM` `110.6 ms`) on `Elec2` and **`182,284 events/s`** (`2.4 µs/samp`, `p95 = 147.2 ms`) on `Sine_Reocc` — **4.9×–8.3× faster throughput** and **4.6×–10.1× lower `p95`** than `ARF-10` (`18.5k–21.9k ev/s`, `p95 = 674.5–2,079.8 ms`).
  - RAM trade-off: **5.9×–12.6× less RAM than `RCD`** (`87.1` vs. `1,096.2 KB` on `RBF_Reocc d=200`; `266.7` vs. `1,575.6 KB` on `Ins_Reocc_Bal d=200`), while using **4.8×–5.0× more RAM than `ECPF`** (`266.7` vs. `53.7 KB`) due to ~205 KB Python dict/`RunningStat` object overhead across $K_{\max} \cdot C \cdot F$ class-feature genes.
  - `10k → 1,000,000` samples (`d = 200`, 200 drifts, 192 evictions): live `M_algorithm` stays flat (**`977.4 → 1,062.2 KB`**, peak `1.44 MB`), with `49,320` stale labels routed, `8,606` dropped, and `0` misrouted.

---

## Repository Structure

```text
.
├── cep_pool.py                # SGP (Tentative Proactive Switching + Verification/Rollback + Provenance + e_emit + exact/Yates McNemar)
├── baselines_recurring.py     # Faithful published baselines: RCD (KS-test, 2013) & ECPF (Shadow + Copy-on-Reuse, 2019)
├── producer.py                # Kafka producer (RBF_Reocc, RBF_Trap, RBF_Trap_Partial, RBF_Trap_Evicted, RBF_Virtual, Agrawal, Sine, SEA, INSECTS, Elec2)
├── consumer.py                # Parallel Kafka consumer with streaming CSV writer & bounded pending-label queue
├── metrics.py                 # Bounded [0, 1] evaluation protocol (M1, TDR, FAR, MTD_norm)
├── tests/
│   └── test_sgp_invariants.py # Automated unit tests for all 8 delayed-feedback, McNemar & bounded-memory invariants
├── run_memory_scaling.py      # 10k -> 1,000,000-sample bounded algorithm memory proof
├── run_reviewer_ablations.py  # Mechanism ablations (stale-label isolation, S=5 vs S=1, e_emit vs e_arrival, McNemar ON/OFF)
├── run_benchmark.py           # Core 5-seed synthetic, ablation, delay, and real-world Kafka runner
├── run_level2_benchmarks.py   # ARF-10 Pareto, sensitivity (theta_g, W_p), clean 2-process live Kafka E2E telemetry
├── run_level3_benchmarks.py   # Main live Kafka suite (RBF_Reocc, 3 traps, boundary controls, INSECTS/Elec2 w/ RCD, ECPF, CD80, RAM)
├── plot_results.py            # Generates IEEE figures (.png/.pdf) and LaTeX/Markdown tables
├── docker-compose.yml         # Single-node Apache Kafka (KRaft mode, localhost:9092)
├── paper/main.tex             # 6-page IEEEtran conference manuscript
└── results/                   # Benchmark CSVs and publication figures (results/figures/)
```

---

## Quick Verification & Reproduction

```bash
# 1. Setup environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run automated 8-invariant unit tests & 1M-sample bounded-memory scaling proof
python -m unittest discover -s tests -v
python run_memory_scaling.py

# 3. Start local Apache Kafka (KRaft) & run full live Kafka benchmarks + ablations
docker compose up -d
python run_level3_benchmarks.py
python run_level2_benchmarks.py --skip-arf --skip-sensitivity
python run_reviewer_ablations.py

# 4. Regenerate all IEEE figures and LaTeX tables
python plot_results.py
```
