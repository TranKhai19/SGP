"""Targeted mechanism ablations requested by IEEE reviewers (5 seeds):
  1. Strided scan (S=5, M=4) vs unstrided scan (S=1, M=20) on RBF_Reocc (d=200)
  2. Event-time error (e_emit) vs arrival-time re-prediction (e_arrival) on RBF_Reocc & RBF_Trap (d=200)
  3. Stale-label isolation ON vs OFF (stale labels leaking into verify/active) on RBF_Trap (d=200)
  4. Exact/Yates McNemar gate ON vs OFF on Ins_Abr_Bal, Ins_Reocc_Bal, Elec2 (d=0)
"""

from __future__ import annotations

import csv
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from river import drift

import metrics
import producer as prod_mod
from cep_pool import CEPPoolClassifier, _UNSET

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _run_sgp_variant(
    dataset: str,
    seed: int,
    delay: int,
    sgp_kwargs: dict[str, Any],
    use_e_emit: bool = True,
    stale_isolation: bool = True,
) -> dict[str, Any]:
    if dataset == "RBF_Reocc":
        dps = [3000, 6000, 9000, 12000, 15000]
        rec_dps = [9000, 12000, 15000]
        stream = prod_mod._iter_synthetic_stream(dataset, 18000, seed, dps)
    elif dataset == "RBF_Trap":
        dps = [3000, 6000, 9000]
        rec_dps = [6000]
        stream = prod_mod._iter_synthetic_stream(dataset, 12000, seed, dps)
    else:
        dps = prod_mod.INSECTS_DEFAULT_DRIFTS.get(dataset, [])
        rec_dps = [53364] if dataset == "Ins_Reocc_Bal" else []
        stream = prod_mod._iter_river_real_stream(dataset, dps, max_samples=None)

    obj = CEPPoolClassifier(detector_factory=drift.binary.DDM, **sgp_kwargs)
    q: deque[tuple[int, dict[str, Any], Any, Any, int]] = deque(maxlen=max(delay + 16, 1000))
    errs: list[int] = []
    tsec = 0.0

    for t, x, y, _, _ in stream:
        t0 = time.perf_counter()
        if delay <= 0:
            _, e, _ = obj.step(t, x, y)
            errs.append(e)
        else:
            yp, _, cid = obj.observe_and_predict(t, x)
            errs.append(0 if yp == y else 1)
            q.append((t, x, y, yp, cid))
            if len(q) > delay:
                et, dx, dy, ep, ecid = q.popleft()
                eff_ep = ep if use_e_emit else _UNSET
                eff_et = et if stale_isolation else t  # bypassing emit_t < last_proactive_switch_t leaks stale labels
                obj.update_delayed_label(t, eff_et, dx, dy, ecid, emit_pred=eff_ep)
        tsec += time.perf_counter() - t0

    n = len(errs)
    acc = 1.0 - float(np.mean(errs))
    dw = (
        1.0 - float(np.mean([errs[i] for dp in rec_dps for i in range(dp - 1, min(dp - 1 + delay, n))]))
        if (delay > 0 and rec_dps)
        else float("nan")
    )
    trap_1k = 1.0 - float(np.mean(errs[8999:9999])) if dataset == "RBF_Trap" else float("nan")
    ev = metrics.evaluate_alarms(dps, obj.alarms) if dps else {"M1": 0.0, "false": len(obj.alarms)}
    return {
        "dataset": dataset,
        "seed": seed,
        "delay": delay,
        "accuracy": round(acc, 4),
        "delay_win_acc": "" if np.isnan(dw) else round(dw, 4),
        "trap_1000_acc": "" if np.isnan(trap_1k) else round(trap_1k, 4),
        "M1": round(ev["M1"], 4),
        "false_alarms": int(ev["false"]),
        "pool_reuses": int(obj.pool_reuses),
        "verify_spawns": int(obj.verify_spawns),
        "avg_latency_us": round((tsec / n) * 1e6, 2),
    }


def main() -> None:
    seeds = [42, 43, 44, 45, 46]
    rows: list[dict[str, Any]] = []

    configs = [
        ("SGP_Full_S5", "RBF_Reocc", 200, {"scan_stride": 5, "proactive_persist": 4}, True, True),
        ("SGP_Stride1", "RBF_Reocc", 200, {"scan_stride": 1, "proactive_persist": 20}, True, True),
        ("SGP_ArrivalErr", "RBF_Reocc", 200, {"scan_stride": 5, "proactive_persist": 4}, False, True),
        ("SGP_NoStaleIso", "RBF_Reocc", 200, {"scan_stride": 5, "proactive_persist": 4}, True, False),
        ("SGP_Full_S5", "RBF_Trap", 200, {"scan_stride": 5, "proactive_persist": 4}, True, True),
        ("SGP_ArrivalErr", "RBF_Trap", 200, {"scan_stride": 5, "proactive_persist": 4}, False, True),
        ("SGP_NoStaleIso", "RBF_Trap", 200, {"scan_stride": 5, "proactive_persist": 4}, True, False),
    ]
    for name, ds, d, kw, e_emit, s_iso in configs:
        for s in seeds:
            r = _run_sgp_variant(ds, s, d, kw, use_e_emit=e_emit, stale_isolation=s_iso)
            r["variant"] = name
            rows.append(r)
        sub = [r for r in rows if r["variant"] == name and r["dataset"] == ds]
        print(
            f"{name:15s} | {ds:9s} d={d} | Acc={np.mean([x['accuracy'] for x in sub]):.4f}+/-{np.std([x['accuracy'] for x in sub]):.4f} | "
            f"DW={np.mean([x['delay_win_acc'] for x in sub]):.4f} | "
            f"Trap1k={(np.mean([x['trap_1000_acc'] for x in sub]) if ds=='RBF_Trap' else float('nan')):.4f} | "
            f"Lat={np.mean([x['avg_latency_us'] for x in sub]):.2f} us"
        )

    for ds in ("Ins_Abr_Bal", "Ins_Reocc_Bal", "Elec2"):
        for name, use_mc in (("SGP_McNemar_ON", True), ("SGP_McNemar_OFF", False)):
            r = _run_sgp_variant(ds, 42, 0, {"use_mcnemar_gate": use_mc}, True, True)
            r["variant"] = name
            rows.append(r)
            print(
                f"{name:15s} | {ds:13s} d=0 | Acc={r['accuracy']:.4f} | M1={r['M1']:.4f} | "
                f"FA={r['false_alarms']:3d} | Reuses={r['pool_reuses']}"
            )

    out = RESULTS_DIR / "reviewer_ablations.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant"] + [k for k in rows[0].keys() if k != "variant"])
        w.writeheader()
        w.writerows(rows)
    print(f"[SAVED] {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
