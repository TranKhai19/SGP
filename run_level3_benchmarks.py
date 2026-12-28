"""Đòn 1–3 Comprehensive Kafka Benchmark Suite:
Runs over live Apache Kafka (localhost:9092) without tracemalloc distortion during latency timing:
  1. results/don1_delay_rbf.csv       : 5-seed RBF_Reocc (15-feat, 4-class, 6 cycles) across d in {0, 50, 200, 500}
                                        comparing DDM, ADWIN, ErrorPool, CentroidPool, SGP (Đòn 1), SGP-ADWIN
  2. results/don2_detector_agnostic.csv: Detector-agnostic SGP-DDM vs DDM and SGP-ADWIN vs ADWIN
                                        on Ins_Reocc_Bal, Ins_Abr_Bal, Ins_Grad_Bal, Elec2, and RBF_Reocc (5 seeds)
  3. results/don3_pool_baselines.csv  : Fair Pool-vs-Pool comparison (DDM, ErrorPool, CentroidPool, SGP)
                                        on Sine_Reocc (5 seeds, d=0,200), RBF_Reocc (5 seeds, d=0,200,500),
                                        Ins_Reocc_Bal (d=0,200), and Ins_Abr_Bal (d=0)
  4. results/don3_memory_profile.csv  : Separate clean tracemalloc peak memory (KB) for Complexity validation
"""

from __future__ import annotations

import csv
import json
import time
import tracemalloc
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from confluent_kafka import Consumer, Producer
from river import drift, tree

import metrics
import producer as prod_mod
from cep_pool import CEPPoolClassifier, CentroidPoolClassifier, ErrorPoolClassifier

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
BOOTSTRAP = "localhost:9092"


def _iter_dataset(dataset: str, seed: int):
    if dataset in prod_mod.INSECTS_DEFAULT_DRIFTS or dataset == "Elec2":
        dps = prod_mod.INSECTS_DEFAULT_DRIFTS.get(dataset, [])
        return prod_mod._iter_river_real_stream(dataset, dps, max_samples=None), dps
    if dataset == "RBF_Reocc":
        dps = [3000, 6000, 9000, 12000, 15000]
        return prod_mod._iter_synthetic_stream(dataset, 18000, seed, dps), dps
    dps = [3000, 7000]
    return prod_mod._iter_synthetic_stream(dataset, 10000, seed, dps), dps


def _stream_to_kafka(topic: str, dataset: str, seed: int, delay: int) -> list[int]:
    stream, dps = _iter_dataset(dataset, seed)
    p = Producer({"bootstrap.servers": BOOTSTRAP, "linger.ms": 2})
    p.produce(
        topic,
        value=json.dumps({"event": "start", "dataset": dataset, "seed": seed, "delay": delay, "dps": dps}).encode("utf-8"),
    )
    p.flush()
    sent = 0
    for t, x, y, is_drift, _ in stream:
        p.produce(
            topic,
            value=json.dumps({"event": "data", "t": t, "x": x, "y": y, "is_drift": is_drift}).encode("utf-8"),
        )
        sent = t
        if t % 1000 == 0:
            p.poll(0)
    p.produce(topic, value=json.dumps({"event": "end", "total": sent}).encode("utf-8"))
    p.flush()
    return dps


def run_kafka_multi(dataset: str, seed: int, delay: int, methods: list[str]) -> list[dict[str, Any]]:
    """Stream dataset once through Kafka and evaluate all requested methods in parallel."""
    uid = uuid.uuid4().hex[:8]
    topic = f"d123-{dataset.lower()}-s{seed}-d{delay}-{uid}"
    group_id = f"grp-d123-{uid}"

    dps = _stream_to_kafka(topic, dataset, seed, delay)

    c = Consumer(
        {
            "bootstrap.servers": BOOTSTRAP,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    c.subscribe([topic])

    # Build runners
    runners: dict[str, dict[str, Any]] = {}
    for m in methods:
        if m == "DDM":
            runners[m] = {"kind": "base", "clf": tree.HoeffdingTreeClassifier(), "det_fn": drift.binary.DDM, "det": drift.binary.DDM(), "alarms": [], "q": deque()}
        elif m == "ADWIN":
            fn = lambda: drift.ADWIN(delta=0.002)
            runners[m] = {"kind": "base", "clf": tree.HoeffdingTreeClassifier(), "det_fn": fn, "det": fn(), "alarms": [], "q": deque()}
        elif m == "ErrorPool":
            runners[m] = {"kind": "pool", "obj": ErrorPoolClassifier(detector_factory=drift.binary.DDM), "q": deque()}
        elif m == "CentroidPool":
            runners[m] = {"kind": "pool", "obj": CentroidPoolClassifier(detector_factory=drift.binary.DDM), "q": deque()}
        elif m == "SGP":
            runners[m] = {"kind": "sgp", "obj": CEPPoolClassifier(detector_factory=drift.binary.DDM, proactive_enabled=True), "q": deque()}
        elif m == "SGP-NoProact":
            runners[m] = {"kind": "pool", "obj": CEPPoolClassifier(detector_factory=drift.binary.DDM, proactive_enabled=False), "q": deque()}
        elif m == "SGP-ADWIN":
            fn = lambda: drift.ADWIN(delta=0.002)
            runners[m] = {"kind": "sgp", "obj": CEPPoolClassifier(detector_factory=fn, proactive_enabled=True), "q": deque()}
        else:
            raise ValueError(f"Unknown method: {m}")

    errs: dict[str, list[int]] = {m: [] for m in methods}
    tsec: dict[str, float] = {m: 0.0 for m in methods}
    idle = time.monotonic()

    try:
        while True:
            msg = c.poll(0.5)
            if msg is None:
                if time.monotonic() - idle > 15.0:
                    break
                continue
            if msg.error():
                continue
            idle = time.monotonic()
            data = json.loads(msg.value().decode("utf-8"))
            ev = data.get("event")
            if ev == "start":
                continue
            if ev == "end":
                break
            t, x, y = int(data["t"]), data["x"], data["y"]

            for m, st in runners.items():
                t0 = time.perf_counter()
                kind = st["kind"]
                if kind == "base":
                    e = 0 if st["clf"].predict_one(x) == y else 1
                    errs[m].append(e)
                    if delay <= 0:
                        st["clf"].learn_one(x, y)
                        st["det"].update(e)
                        if st["det"].drift_detected:
                            st["alarms"].append(t)
                            st["clf"] = tree.HoeffdingTreeClassifier()
                            st["det"] = st["det_fn"]()
                    else:
                        st["q"].append((t, x, y, e))
                        if len(st["q"]) > delay:
                            _, dx, dy, de = st["q"].popleft()
                            st["clf"].learn_one(dx, dy)
                            st["det"].update(de)
                            if st["det"].drift_detected:
                                st["alarms"].append(t)
                                st["clf"] = tree.HoeffdingTreeClassifier()
                                st["det"] = st["det_fn"]()
                elif kind == "pool":
                    obj = st["obj"]
                    if delay <= 0:
                        _, e, _ = obj.step(t, x, y)
                        errs[m].append(e)
                    else:
                        errs[m].append(0 if obj.active_model.predict_one(x) == y else 1)
                        st["q"].append((t, x, y))
                        if len(st["q"]) > delay:
                            _, dx, dy = st["q"].popleft()
                            obj.step(t, dx, dy)
                else:
                    obj = st["obj"]
                    if delay <= 0:
                        _, e, _ = obj.step(t, x, y)
                        errs[m].append(e)
                    else:
                        yp, _, cid = obj.observe_and_predict(t, x)
                        errs[m].append(0 if yp == y else 1)
                        st["q"].append((t, x, y, cid))
                        if len(st["q"]) > delay:
                            et, dx, dy, ecid = st["q"].popleft()
                            obj.update_delayed_label(t, et, dx, dy, ecid)
                tsec[m] += time.perf_counter() - t0
    finally:
        c.close()

    n = len(errs[methods[0]])
    rec_dps = dps[2:] if len(dps) >= 4 else (dps[-1:] if dps else [])
    rows: list[dict[str, Any]] = []
    for m in methods:
        st = runners[m]
        alarms = st["alarms"] if st["kind"] == "base" else st["obj"].alarms
        reuses = 0 if st["kind"] == "base" else st["obj"].pool_reuses
        psize = 0 if st["kind"] == "base" else len(st["obj"].pool)
        pro_sw = 0 if st["kind"] != "sgp" else st["obj"].proactive_switches

        ev = metrics.evaluate_alarms(dps, alarms) if dps else {"M1": 0.0, "TDR": 0.0, "FAR": 1.0, "MTD_norm": 1.0, "false": len(alarms)}
        acc = 1.0 - float(np.mean(errs[m]))
        if dps:
            post = 1.0 - float(np.mean([errs[m][i] for dp in dps for i in range(dp - 1, min(dp - 1 + 500, n))]))
            rpost = 1.0 - float(np.mean([errs[m][i] for dp in rec_dps for i in range(dp - 1, min(dp - 1 + 500, n))]))
        else:
            post = rpost = acc

        rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "delay": delay,
                "method": m,
                "M1": round(ev["M1"], 4),
                "TDR": round(ev["TDR"], 4),
                "FAR": round(ev["FAR"], 4),
                "MTD_norm": round(ev["MTD_norm"], 4),
                "false_alarms": int(ev["false"]),
                "accuracy": round(acc, 4),
                "post_drift_acc": round(post, 4),
                "rec_post_acc": round(rpost, 4),
                "pool_reuses": int(reuses),
                "pool_size": int(psize),
                "proactive_switches": int(pro_sw),
                "avg_latency_us": round((tsec[m] / n) * 1e6, 2),
            }
        )
    return rows


def run_memory_profile() -> list[dict[str, Any]]:
    """Separate clean tracemalloc peak memory measurement (KB) decoupled from latency timing."""
    rows: list[dict[str, Any]] = []
    for ds in ("Sine_Reocc", "RBF_Reocc", "Ins_Reocc_Bal"):
        stream, _ = _iter_dataset(ds, 42)
        data = list(stream)
        for m in ("DDM", "ErrorPool", "CentroidPool", "SGP"):
            tracemalloc.start()
            if m == "DDM":
                clf, det = tree.HoeffdingTreeClassifier(), drift.binary.DDM()
                for t, x, y, _, _ in data:
                    e = 0 if clf.predict_one(x) == y else 1
                    clf.learn_one(x, y)
                    det.update(e)
                    if det.drift_detected:
                        clf = tree.HoeffdingTreeClassifier()
                        det = drift.binary.DDM()
            elif m == "ErrorPool":
                obj = ErrorPoolClassifier()
                for t, x, y, _, _ in data:
                    obj.step(t, x, y)
            elif m == "CentroidPool":
                obj = CentroidPoolClassifier()
                for t, x, y, _, _ in data:
                    obj.step(t, x, y)
            else:
                obj = CEPPoolClassifier()
                for t, x, y, _, _ in data:
                    obj.step(t, x, y)
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rows.append({"dataset": ds, "samples": len(data), "method": m, "peak_memory_kb": round(peak_b / 1024.0, 1)})
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[SAVED] {path} ({len(rows)} rows)")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [42, 43, 44, 45, 46]

    # 1. Đòn 1 + Đòn 3: RBF_Reocc (15-feat, 4-class, 5 seeds) across d in {0, 50, 200, 500}
    print("=== [1/4] RBF_Reocc (5 seeds, d=0,50,200,500) over Live Kafka ===")
    rbf_rows: list[dict[str, Any]] = []
    for d in (0, 50, 200, 500):
        for s in seeds:
            rbf_rows.extend(run_kafka_multi("RBF_Reocc", s, d, ["DDM", "ADWIN", "ErrorPool", "CentroidPool", "SGP-NoProact", "SGP", "SGP-ADWIN"]))
        print(f"  Completed RBF_Reocc d={d}")
    _write_csv(RESULTS_DIR / "don1_delay_rbf.csv", rbf_rows)

    # 2. Đòn 2: Detector-Agnostic SGP-DDM & SGP-ADWIN on Real-World INSECTS + Elec2
    print("=== [2/4] Detector-Agnostic Real-World INSECTS + Elec2 over Live Kafka ===")
    det_rows: list[dict[str, Any]] = []
    for ds in ("Ins_Reocc_Bal", "Ins_Abr_Bal", "Ins_Grad_Bal", "Elec2"):
        det_rows.extend(run_kafka_multi(ds, 42, 0, ["DDM", "SGP", "ADWIN", "SGP-ADWIN", "ErrorPool", "CentroidPool"]))
        print(f"  Completed {ds} d=0")
    # Also Ins_Reocc_Bal at d=200 for delayed real-world comparison
    det_rows.extend(run_kafka_multi("Ins_Reocc_Bal", 42, 200, ["DDM", "SGP", "ADWIN", "SGP-ADWIN", "ErrorPool", "CentroidPool"]))
    print("  Completed Ins_Reocc_Bal d=200")
    _write_csv(RESULTS_DIR / "don2_detector_agnostic.csv", det_rows)

    # 3. Đòn 3: Sine_Reocc Pool-vs-Pool (5 seeds, d=0, 200)
    print("=== [3/4] Sine_Reocc Pool-vs-Pool (5 seeds, d=0,200) over Live Kafka ===")
    sine_rows: list[dict[str, Any]] = []
    for d in (0, 200):
        for s in seeds:
            sine_rows.extend(run_kafka_multi("Sine_Reocc", s, d, ["DDM", "ErrorPool", "CentroidPool", "SGP"]))
    _write_csv(RESULTS_DIR / "don3_pool_sine.csv", sine_rows)

    # 4. Separate Clean Memory Profiling
    print("=== [4/4] Clean Memory Footprint Profile (KB) ===")
    mem_rows = run_memory_profile()
    _write_csv(RESULTS_DIR / "don3_memory_profile.csv", mem_rows)
    for r in mem_rows:
        print(f"  {r['dataset']:13s} | {r['method']:12s} | {r['peak_memory_kb']:6.1f} KB")

    print("\n[LEVEL 3 KAFKA BENCHMARKS COMPLETE]")


if __name__ == "__main__":
    main()
