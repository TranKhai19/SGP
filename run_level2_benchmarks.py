"""Level 2 IEEE Benchmark Suite over Live Apache Kafka:
1. Heavy Ensemble Baseline (ARFClassifier, n_models=10) -> results/ensemble_summary.csv
   Compares Accuracy / Post-Drift Accuracy vs. Compute Latency (us/sample) against SGP.
2. Hyperparameter Sensitivity Analysis (theta_g and W_p) -> results/sensitivity_summary.csv
   Evaluates SGP stability across theta_g in {0.06, 0.10, 0.15, 0.20, 0.30} and W_p in {40, 80, 120, 160}.
3. Live Concurrent Kafka End-to-End Telemetry -> results/kafka_e2e_summary.csv
   Runs producer and consumer concurrently over Apache Kafka (localhost:9092) to measure
   real broker-to-inference latency (p50, p95, mean ms) and sustained throughput (events/s).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
import tracemalloc
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from confluent_kafka import Consumer, Producer
from river import drift, forest, tree

import metrics
import producer as prod_mod
from cep_pool import CEPPoolClassifier

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
BOOTSTRAP = "localhost:9092"


def _iter_dataset(dataset: str, seed: int, samples: int = 10000):
    if dataset in prod_mod.INSECTS_DEFAULT_DRIFTS or dataset == "Elec2":
        dps = prod_mod.INSECTS_DEFAULT_DRIFTS.get(dataset, [])
        return prod_mod._iter_river_real_stream(dataset, dps, max_samples=None), dps
    dps = [3000, 7000]
    return prod_mod._iter_synthetic_stream(dataset, samples, seed, dps), dps


def _produce_stream_to_kafka(
    topic: str,
    dataset: str,
    seed: int,
    samples: int,
    run_id: str,
    flush_every: int = 500,
    bootstrap: str = BOOTSTRAP,
) -> None:
    stream, dps = _iter_dataset(dataset, seed, samples)
    p = Producer({"bootstrap.servers": bootstrap, "linger.ms": 2})
    p.produce(
        topic,
        value=json.dumps(
            {"event": "start", "run_id": run_id, "dataset": dataset, "seed": seed, "drift_points": dps}
        ).encode("utf-8"),
    )
    p.flush()
    sent = 0
    for t, x, y, is_drift, concept in stream:
        payload = {
            "event": "data",
            "t": t,
            "x": x,
            "y": y,
            "is_drift_point": is_drift,
            "sent_ns": time.time_ns(),
        }
        p.produce(topic, value=json.dumps(payload).encode("utf-8"))
        sent = t
        if t % flush_every == 0:
            p.poll(0)
    p.produce(topic, value=json.dumps({"event": "end", "run_id": run_id, "total_samples": sent}).encode("utf-8"))
    p.flush()


def _consume_single_model_from_kafka(
    topic: str,
    group_id: str,
    model_kind: str,
    seed: int,
    sgp_kwargs: dict[str, Any] | None = None,
    bootstrap: str = BOOTSTRAP,
    measure_e2e: bool = False,
    track_memory: bool = False,
    ready_event: Any = None,
) -> dict[str, Any]:
    c = Consumer(
        {
            "bootstrap.servers": bootstrap,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )

    def _on_assign(consumer, partitions):
        if ready_event is not None:
            ready_event.set()

    c.subscribe([topic], on_assign=_on_assign)

    if model_kind == "ARF-10":
        clf = forest.ARFClassifier(n_models=10, seed=seed)
    elif model_kind == "DDM":
        clf = tree.HoeffdingTreeClassifier()
        det = drift.binary.DDM()
        ddm_alarms: list[int] = []
    elif model_kind == "SGP":
        clf = CEPPoolClassifier(**(sgp_kwargs or {}))
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    drift_points: list[int] = []
    total = 0
    correct = 0
    post_total = 0
    post_correct = 0
    compute_sec = 0.0
    e2e_ms: list[float] = []
    wall_start: float | None = None
    wall_end: float | None = None

    if track_memory:
        tracemalloc.start()
    idle_since = time.monotonic()

    try:
        while True:
            msg = c.poll(0.5)
            if msg is None:
                if time.monotonic() - idle_since > 15.0:
                    break
                continue
            if msg.error():
                continue
            idle_since = time.monotonic()
            data = json.loads(msg.value().decode("utf-8"))
            ev = data.get("event")

            if ev == "start":
                drift_points = list(data.get("drift_points", []))
                wall_start = time.perf_counter()
                continue
            if ev == "end":
                wall_end = time.perf_counter()
                break
            if ev != "data":
                continue

            if wall_start is None:
                wall_start = time.perf_counter()

            t = int(data["t"])
            x = data["x"]
            y = data["y"]

            t0 = time.perf_counter()
            if model_kind == "ARF-10":
                y_pred = clf.predict_one(x)
                err = 0 if y_pred == y else 1
                clf.learn_one(x, y)
            elif model_kind == "DDM":
                y_pred = clf.predict_one(x)
                err = 0 if y_pred == y else 1
                clf.learn_one(x, y)
                det.update(err)
                if det.drift_detected:
                    ddm_alarms.append(t)
                    clf = tree.HoeffdingTreeClassifier()
                    det = drift.binary.DDM()
            else:
                _, err, _ = clf.step(t, x, y)
            t1 = time.perf_counter()
            compute_sec += t1 - t0

            if measure_e2e and "sent_ns" in data:
                e2e_ms.append((time.time_ns() - int(data["sent_ns"])) / 1e6)

            total += 1
            correct += 1 - err
            if any(dp <= t < dp + 500 for dp in drift_points):
                post_total += 1
                post_correct += 1 - err
    finally:
        if track_memory:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        else:
            peak_bytes = 0
        c.close()

    wall_sec = max(1e-6, (wall_end or time.perf_counter()) - (wall_start or time.perf_counter()))
    acc = correct / total if total else 0.0
    post_acc = post_correct / post_total if post_total else acc
    avg_us = (compute_sec / total) * 1e6 if total else 0.0
    compute_sps = total / compute_sec if compute_sec > 0 else 0.0
    e2e_sps = total / wall_sec

    out: dict[str, Any] = {
        "samples": total,
        "accuracy": round(acc, 4),
        "post_drift_acc": round(post_acc, 4),
        "avg_latency_us": round(avg_us, 2),
        "compute_sps": round(compute_sps, 1),
        "e2e_throughput_sps": round(e2e_sps, 1),
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
    }
    if model_kind == "SGP":
        m_res = metrics.evaluate_alarms(drift_points, clf.alarms) if drift_points else {"M1": 0.0, "TDR": 0.0, "FAR": 1.0, "MTD_norm": 1.0, "false_alarms": len(clf.alarms)}
        out.update(
            {
                "M1": round(m_res["M1"], 4),
                "TDR": round(m_res["TDR"], 4),
                "FAR": round(m_res["FAR"], 4),
                "MTD_norm": round(m_res["MTD_norm"], 4),
                "false_alarms": int(m_res.get("false_alarms", m_res.get("false", len(clf.alarms)))),
                "pool_reuses": int(clf.pool_reuses),
                "pool_size": int(len(clf.pool)),
            }
        )
    elif model_kind == "DDM":
        m_res = metrics.evaluate_alarms(drift_points, ddm_alarms) if drift_points else {"M1": 0.0, "false_alarms": len(ddm_alarms)}
        out["M1"] = round(m_res["M1"], 4)
        out["false_alarms"] = int(m_res.get("false_alarms", m_res.get("false", len(ddm_alarms))))

    if measure_e2e and e2e_ms:
        arr = np.array(e2e_ms)
        out["e2e_mean_ms"] = round(float(np.mean(arr)), 2)
        out["e2e_p50_ms"] = round(float(np.percentile(arr, 50)), 2)
        out["e2e_p95_ms"] = round(float(np.percentile(arr, 95)), 2)
    return out


def _delayed_produce_worker(
    ready_event: Any,
    topic: str,
    dataset: str,
    seed: int,
    samples: int,
    run_id: str,
    flush_every: int,
    bootstrap: str,
) -> None:
    # Wait until consumer finishes partition assignment so E2E latency reflects steady-state
    # broker + inference latency rather than one-time consumer-group rebalance (~500 ms).
    ready_event.wait(timeout=10.0)
    time.sleep(0.05)
    _produce_stream_to_kafka(topic, dataset, seed, samples, run_id, flush_every, bootstrap)


def run_single_kafka_eval(
    dataset: str,
    seed: int,
    samples: int,
    model_kind: str,
    sgp_kwargs: dict[str, Any] | None = None,
    concurrent: bool = False,
) -> dict[str, Any]:
    uid = uuid.uuid4().hex[:8]
    topic = f"l2-{model_kind.lower()}-{dataset.lower()}-s{seed}-{uid}"
    group_id = f"grp-l2-{uid}"
    run_id = f"{dataset}_s{seed}_{model_kind}_{uid}"

    if concurrent:
        # True real-time streaming across two OS processes: consumer completes partition assignment
        # first, then producer streams concurrently over Apache Kafka!
        ready_ev = mp.Event()
        prod_proc = mp.Process(
            target=_delayed_produce_worker,
            args=(ready_ev, topic, dataset, seed, samples, run_id, 200, BOOTSTRAP),
        )
        prod_proc.start()
        res = _consume_single_model_from_kafka(
            topic,
            group_id,
            model_kind,
            seed,
            sgp_kwargs=sgp_kwargs,
            measure_e2e=True,
            ready_event=ready_ev,
        )
        prod_proc.join()
        return res
    else:
        _produce_stream_to_kafka(topic, dataset, seed, samples, run_id, 500, BOOTSTRAP)
        return _consume_single_model_from_kafka(
            topic, group_id, model_kind, seed, sgp_kwargs=sgp_kwargs, measure_e2e=False
        )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[SAVED] {path} ({len(rows)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 2 IEEE Benchmarks over Apache Kafka.")
    parser.add_argument("--skip-arf", action="store_true")
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--skip-e2e", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [42, 43, 44, 45, 46]

    # 1. ARF-10 Heavy Ensemble Baseline (Synthetic 5 seeds + Real-World Elec2 & Ins_Reocc_Bal)
    if not args.skip_arf:
        print("\n=== [L2-1/3] ARF-10 HEAVY ENSEMBLE BASELINE OVER KAFKA ===")
        arf_rows: list[dict[str, Any]] = []
        for ds in ("Agrawal_Abr", "SEA_Abr", "SEA_Grad", "Sine_Reocc"):
            for seed in seeds:
                r = run_single_kafka_eval(ds, seed, 10000, "ARF-10", concurrent=False)
                row = {"dataset": ds, "seed": seed, "method": "ARF-10", **r}
                arf_rows.append(row)
                print(
                    f"  ARF-10 | {ds:12s} s={seed} | Acc={r['accuracy']:.4f} "
                    f"Post={r['post_drift_acc']:.4f} Lat={r['avg_latency_us']:.1f} us/samp"
                )
        for ds in ("Elec2", "Ins_Reocc_Bal"):
            r = run_single_kafka_eval(ds, 42, 0, "ARF-10", concurrent=False)
            row = {"dataset": ds, "seed": 42, "method": "ARF-10", **r}
            arf_rows.append(row)
            print(
                f"  ARF-10 | {ds:13s} s=42 | Acc={r['accuracy']:.4f} "
                f"Post={r['post_drift_acc']:.4f} Lat={r['avg_latency_us']:.1f} us/samp"
            )
        _write_csv(RESULTS_DIR / "ensemble_summary.csv", arf_rows)

    # 2. Hyperparameter Sensitivity Analysis (theta_g and W_p)
    if not args.skip_sensitivity:
        print("\n=== [L2-2/3] HYPERPARAMETER SENSITIVITY SWEEP (theta_g & W_p) OVER KAFKA ===")
        sens_rows: list[dict[str, Any]] = []
        # 2a. Sweep theta_g (W_p = 80)
        for theta in (0.06, 0.10, 0.15, 0.20, 0.30):
            for seed in seeds:
                r = run_single_kafka_eval(
                    "Sine_Reocc", seed, 10000, "SGP", sgp_kwargs={"gene_threshold": theta, "probe_size": 80}
                )
                sens_rows.append({"sweep": "theta_g", "param_val": theta, "dataset": "Sine_Reocc", "seed": seed, **r})
            r_real = run_single_kafka_eval(
                "Ins_Reocc_Bal", 42, 0, "SGP", sgp_kwargs={"gene_threshold": theta, "probe_size": 80}
            )
            sens_rows.append({"sweep": "theta_g", "param_val": theta, "dataset": "Ins_Reocc_Bal", "seed": 42, **r_real})
            print(f"  theta_g={theta:.2f} | Ins_Reocc M1={r_real['M1']:.4f} Acc={r_real['accuracy']:.4f} Reuses={r_real['pool_reuses']}")

        # 2b. Sweep W_p (theta_g = 0.15)
        for wp in (40, 80, 120, 160):
            for seed in seeds:
                r = run_single_kafka_eval(
                    "Sine_Reocc", seed, 10000, "SGP", sgp_kwargs={"gene_threshold": 0.15, "probe_size": wp}
                )
                sens_rows.append({"sweep": "probe_size", "param_val": wp, "dataset": "Sine_Reocc", "seed": seed, **r})
            r_real = run_single_kafka_eval(
                "Ins_Reocc_Bal", 42, 0, "SGP", sgp_kwargs={"gene_threshold": 0.15, "probe_size": wp}
            )
            sens_rows.append({"sweep": "probe_size", "param_val": wp, "dataset": "Ins_Reocc_Bal", "seed": 42, **r_real})
            print(f"  W_p={wp:3d}     | Ins_Reocc M1={r_real['M1']:.4f} Acc={r_real['accuracy']:.4f} Reuses={r_real['pool_reuses']}")

        _write_csv(RESULTS_DIR / "sensitivity_summary.csv", sens_rows)

    # 3. Live Concurrent Kafka End-to-End Throughput & Broker Latency Telemetry
    if not args.skip_e2e:
        print("\n=== [L2-3/3] CONCURRENT LIVE KAFKA END-TO-END LATENCY & THROUGHPUT ===")
        e2e_rows: list[dict[str, Any]] = []
        for ds, n_samp in (("Sine_Reocc", 10000), ("Elec2", 0)):
            for mk in ("DDM", "SGP", "ARF-10"):
                r = run_single_kafka_eval(ds, 42, n_samp, mk, concurrent=True)
                row = {"dataset": ds, "method": mk, **r}
                e2e_rows.append(row)
                print(
                    f"  LIVE KAFKA | {ds:10s} | {mk:6s} | e2e_tput={r['e2e_throughput_sps']:7.1f} ev/s | "
                    f"p50={r.get('e2e_p50_ms', 0):6.1f} ms | p95={r.get('e2e_p95_ms', 0):6.1f} ms | "
                    f"model={r['avg_latency_us']:6.1f} us/samp"
                )
        _write_csv(RESULTS_DIR / "kafka_e2e_summary.csv", e2e_rows)

    print("\n[LEVEL 2 COMPLETE]")


if __name__ == "__main__":
    main()
