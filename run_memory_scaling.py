"""Bounded-memory scaling test: streams 10k -> 1,000,000 samples under d=200 delay
with continuous concept drift every 5,000 samples (200 concept transitions total) and
measures pure algorithm memory M_algorithm (pool + genes + buffers + bounded pending queue).
"""

from __future__ import annotations

import csv
import gc
import math
import random
import tracemalloc
from collections import deque
from pathlib import Path

from river import drift, tree

from cep_pool import CEPPoolClassifier

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    delay = 200
    total_samples = 1_000_000
    checkpoints = {10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000}

    rng = random.Random(42)
    # 10 distinct 8-feature regimes cycling with shifting P(X) & P(Y|X) every 5,000 samples
    regimes = [
        ([rng.uniform(-2.0, 2.0) for _ in range(8)], [rng.uniform(-1.0, 1.0) for _ in range(8)])
        for _ in range(10)
    ]

    gc.collect()
    tracemalloc.start()

    sgp = CEPPoolClassifier(
        model_factory=lambda: tree.HoeffdingTreeClassifier(max_size=1.0),
        detector_factory=drift.binary.DDM,
        max_pool_size=5,
        proactive_enabled=True,
        verify_proactive=True,
        max_alarm_history=256,
    )
    pending_q: deque = deque(maxlen=delay + 16)

    rows: list[dict] = []
    print(f"{'Samples':>10s} | {'Cur KB':>8s} {'Peak KB':>8s} | {'Pool':>4s} {'Blk':>3s} {'Alm':>3s} {'Q':>4s} | {'Evict':>5s} {'ProSW':>5s} {'StRout':>6s} {'StDrop':>6s}")
    print("-" * 92)

    for t in range(1, total_samples + 1):
        reg_idx = ((t - 1) // 5000) % len(regimes)
        means, weights = regimes[reg_idx]
        x = {f"f{i}": means[i] + rng.gauss(0.0, 0.5) for i in range(8)}
        score = sum(weights[i] * x[f"f{i}"] for i in range(8))
        y = 1 if score > 0.0 else 0

        yp, _, cid = sgp.observe_and_predict(t, x)
        pending_q.append((t, x, y, yp, cid))
        if len(pending_q) > delay:
            et, dx, dy, ep, ecid = pending_q.popleft()
            sgp.update_delayed_label(t, et, dx, dy, ecid, emit_pred=ep)

        if t in checkpoints:
            gc.collect()
            cur_b, peak_b = tracemalloc.get_traced_memory()
            row = {
                "samples": t,
                "current_kb": round(cur_b / 1024.0, 1),
                "peak_kb": round(peak_b / 1024.0, 1),
                "pool_size": len(sgp.pool),
                "blocked_size": len(sgp._pro_blocked_cids),
                "alarms_len": len(sgp.alarms),
                "pending_len": len(pending_q),
                "evictions": sgp.evictions,
                "proactive_switches": sgp.proactive_switches,
                "stale_routed": sgp.stale_labels_routed,
                "stale_dropped": sgp.stale_labels_dropped,
            }
            rows.append(row)
            print(
                f"{t:10d} | {row['current_kb']:8.1f} {row['peak_kb']:8.1f} | "
                f"{row['pool_size']:4d} {row['blocked_size']:3d} {row['alarms_len']:3d} {row['pending_len']:4d} | "
                f"{row['evictions']:5d} {row['proactive_switches']:5d} {row['stale_routed']:6d} {row['stale_dropped']:6d}"
            )

    tracemalloc.stop()

    out_path = RESULTS_DIR / "memory_scaling_1m.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
