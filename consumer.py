"""Kafka stream consumer for parallel concept drift detection & adaptation.

Runs CEP_Pool (proposed) in parallel with ADWIN, DDM, and PageHinkley on the
exact same Kafka stream, supports simulated delayed feedback, and automatically
exports per-step logs and benchmark summary metrics to results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import tracemalloc
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from confluent_kafka import Consumer
from river import drift, naive_bayes, tree

from cep_pool import CEPPoolClassifier
from metrics import evaluate_alarms

RESULTS_DIR = Path(__file__).resolve().parent / "results"


class BaselineRunner:
    """Wraps a base classifier + drift detector with reset-on-drift adaptation."""

    def __init__(
        self,
        name: str,
        model_factory: Callable[[], Any],
        detector_factory: Callable[[], Any],
        reset_on_drift: bool = True,
    ) -> None:
        self.name = name
        self.model_factory = model_factory
        self.detector_factory = detector_factory
        self.reset_on_drift = reset_on_drift

        self.model = model_factory()
        self.detector = detector_factory()
        self.alarms: list[int] = []

    def predict(self, x: dict[str, Any]) -> Any:
        return self.model.predict_one(x)

    def learn_and_detect(self, t: int, x: dict[str, Any], y: Any, error: int) -> bool:
        self.model.learn_one(x, y)
        self.detector.update(error)
        drifted = bool(self.detector.drift_detected)
        if drifted:
            self.alarms.append(t)
            if self.reset_on_drift:
                self.model = self.model_factory()
                self.detector = self.detector_factory()
        return drifted


def _make_model_factory(observer: str) -> Callable[[], Any]:
    if observer == "hoeffding":
        return tree.HoeffdingTreeClassifier
    if observer == "naive_bayes":
        return naive_bayes.GaussianNB
    raise ValueError(f"Unsupported observer: {observer}")


def _make_detector_factory(detector_name: str) -> Callable[[], Any]:
    if detector_name == "ddm":
        return drift.binary.DDM
    if detector_name == "adwin":
        return lambda: drift.ADWIN(delta=0.002)
    if detector_name == "page_hinkley":
        return drift.PageHinkley
    raise ValueError(f"Unsupported detector: {detector_name}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kafka consumer running CEP_Pool alongside ADWIN, DDM, PageHinkley."
    )
    parser.add_argument(
        "--topic",
        type=str,
        default="drift-stream",
        help="Kafka topic to consume (default: drift-stream).",
    )
    parser.add_argument(
        "--group-id",
        type=str,
        default="drift-eval-group",
        help="Kafka consumer group ID (default: drift-eval-group).",
    )
    parser.add_argument(
        "--bootstrap-servers",
        type=str,
        default="localhost:9092",
        help="Kafka bootstrap servers (default: localhost:9092).",
    )
    parser.add_argument(
        "--max-delay",
        type=int,
        default=1000,
        help="Maximum detection delay window for M1 evaluation (default: 1000).",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=None,
        help="Override simulated label delay in samples (defaults to producer's delay).",
    )
    parser.add_argument(
        "--observer",
        type=str,
        default="hoeffding",
        choices=["hoeffding", "naive_bayes"],
        help="Base online classifier observer (default: hoeffding).",
    )
    parser.add_argument(
        "--cep-detector",
        type=str,
        default="ddm",
        choices=["ddm", "adwin", "page_hinkley"],
        help="Internal drift detector used by CEP_Pool (default: ddm).",
    )
    parser.add_argument(
        "--cep-label",
        type=str,
        default="CEP_Pool",
        help="Method name recorded for CEP_Pool in CSV logs (default: CEP_Pool).",
    )
    parser.add_argument(
        "--cep-only",
        action="store_true",
        help="Run only CEP_Pool (useful for fast ablation runs).",
    )
    parser.add_argument(
        "--summary-file",
        type=str,
        default="summary.csv",
        help="Summary CSV filename inside results-dir (default: summary.csv).",
    )
    parser.add_argument(
        "--no-step-log",
        action="store_true",
        help="Skip writing per-step log CSV to save disk space during large sweeps.",
    )
    parser.add_argument(
        "--probe-size",
        type=int,
        default=80,
        help="CEP_Pool probe window size after drift (default: 80).",
    )
    parser.add_argument(
        "--gene-threshold",
        type=float,
        default=0.15,
        help="SGP statistical gene distance threshold (default: 0.15).",
    )
    parser.add_argument(
        "--safety-ratio",
        type=float,
        default=0.95,
        help="SGP probe-error safety gate ratio tau_safe (default: 0.95).",
    )
    parser.add_argument(
        "--no-safety-gate",
        action="store_true",
        help="Ablation: disable probe-error safety gate in SGP.",
    )
    parser.add_argument(
        "--max-pool-size",
        type=int,
        default=5,
        help="Maximum archived models in SGP (default: 5).",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=0,
        help="Optional post-adaptation cooldown samples (default: 0 with asymmetric warm-start reset).",
    )
    parser.add_argument(
        "--no-global-gene",
        action="store_true",
        help="Ablation: disable global feature gene in CEP_Pool.",
    )
    parser.add_argument(
        "--no-local-gene",
        action="store_true",
        help="Ablation: disable class-conditional local gene in CEP_Pool.",
    )
    parser.add_argument(
        "--no-elimination",
        action="store_true",
        help="Ablation: disable pool elimination (unbounded pool).",
    )
    parser.add_argument(
        "--no-proactive",
        action="store_true",
        help="Disable auto-activated unsupervised global-gene proactive switching under delay.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Ablation: disable delayed-label verification/rollback on proactive switches.",
    )
    parser.add_argument(
        "--max-pending",
        type=int,
        default=5000,
        help="Hard capacity cap on pending-label queue to guarantee bounded M_pending (default: 5000).",
    )
    parser.add_argument(
        "--track-memory",
        action="store_true",
        help="Enable tracemalloc peak memory profiling (off by default to avoid latency overhead).",
    )
    parser.add_argument(
        "--idle-timeout",
        type=int,
        default=8,
        help="Seconds of idle polling before stopping if no end event arrives (default: 8).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(RESULTS_DIR),
        help="Directory to write CSV logs and summary (default: ./results).",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_factory = _make_model_factory(args.observer)

    baselines: dict[str, BaselineRunner] = {}
    if not args.cep_only:
        baselines = {
            "ADWIN": BaselineRunner("ADWIN", model_factory, lambda: drift.ADWIN(delta=0.002)),
            "DDM": BaselineRunner("DDM", model_factory, drift.binary.DDM),
            "PageHinkley": BaselineRunner("PageHinkley", model_factory, drift.PageHinkley),
        }
    cep_label = args.cep_label
    cep = CEPPoolClassifier(
        model_factory=model_factory,
        detector_factory=_make_detector_factory(args.cep_detector),
        max_pool_size=args.max_pool_size,
        enable_elimination=not args.no_elimination,
        probe_size=args.probe_size,
        gene_threshold=args.gene_threshold,
        safety_ratio=args.safety_ratio,
        use_safety_gate=not args.no_safety_gate,
        cooldown_samples=args.cooldown,
        use_global_gene=not args.no_global_gene,
        use_local_gene=not args.no_local_gene,
        proactive_enabled=not args.no_proactive,
        verify_proactive=not args.no_verify,
    )

    method_names = list(baselines.keys()) + [cep_label]
    rolling_window = 200
    rolling_errors: dict[str, deque[int]] = {m: deque(maxlen=rolling_window) for m in method_names}
    total_correct: dict[str, int] = {m: 0 for m in method_names}
    total_seen: dict[str, int] = {m: 0 for m in method_names}
    post_drift_correct: dict[str, int] = {m: 0 for m in method_names}
    post_drift_seen: dict[str, int] = {m: 0 for m in method_names}
    method_time_sec: dict[str, float] = {m: 0.0 for m in method_names}

    # Bounded delayed-feedback FIFO queues per method (explicit M_pending cap)
    delay_queues: dict[str, deque[tuple[Any, ...]]] = {
        m: deque(maxlen=max(args.max_pending, 1)) for m in method_names
    }

    run_meta: dict[str, Any] = {
        "run_id": f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "dataset": "unknown",
        "seed": -1,
        "delay": args.delay if args.delay is not None else 0,
    }
    drift_points: list[int] = []
    log_writer: csv.DictWriter | None = None
    log_file = None
    log_path: Path | None = None
    sample_count = 0
    last_drift_t: int | None = None
    post_drift_window = 500

    consumer = Consumer(
        {
            "bootstrap.servers": args.bootstrap_servers,
            "group.id": args.group_id,
            "auto.offset.reset": "earliest",
        }
    )
    consumer.subscribe([args.topic])

    print(
        f"[CONSUMER] Listening on topic='{args.topic}' (group='{args.group_id}', "
        f"observer='{args.observer}')..."
    )

    if args.track_memory:
        tracemalloc.start()
    try:
        idle_count = 0
        received_any = False

        while True:
            msg = consumer.poll(1.0)
            if msg is None:
                idle_count += 1
                if received_any and idle_count >= args.idle_timeout:
                    print("[CONSUMER] Idle timeout reached; finishing run.")
                    break
                continue

            idle_count = 0
            if msg.error():
                continue

            data = json.loads(msg.value().decode("utf-8"))
            event = data.get("event", "data")

            if event == "start":
                run_meta["run_id"] = data.get("run_id", run_meta["run_id"])
                run_meta["dataset"] = data.get("dataset", "unknown")
                run_meta["seed"] = data.get("seed", -1)
                if args.delay is None:
                    run_meta["delay"] = int(data.get("delay", 0))
                print(
                    f"[CONSUMER] Received START for run_id={run_meta['run_id']} "
                    f"(dataset={run_meta['dataset']}, delay={run_meta['delay']})"
                )
                continue

            if event == "end":
                print(
                    f"[CONSUMER] Received END for run_id={data.get('run_id')} "
                    f"(samples={data.get('total_samples')})."
                )
                break

            # Data event
            received_any = True
            t = int(data["t"])
            x = data["x"]
            y = data["y"]
            is_drift = bool(data.get("is_drift_point", False))
            concept = data.get("concept", -1)
            eff_delay = int(run_meta["delay"])

            if is_drift:
                drift_points.append(t)
                last_drift_t = t

            in_post_drift = (
                last_drift_t is not None and 0 <= (t - last_drift_t) < post_drift_window
            )

            row: dict[str, Any] = {
                "t": t,
                "concept": concept,
                "is_drift_point": int(is_drift),
            }

            # 1. Run baseline methods
            for name, runner in baselines.items():
                t0 = time.perf_counter()
                y_pred = runner.predict(x)
                err = 0 if y_pred == y else 1
                alarm_flag = 0

                if eff_delay <= 0:
                    if runner.learn_and_detect(t, x, y, err):
                        alarm_flag = 1
                else:
                    delay_queues[name].append((t, x, y, err))
                    if len(delay_queues[name]) > eff_delay:
                        dt, dx, dy, derr = delay_queues[name].popleft()
                        if runner.learn_and_detect(t, dx, dy, derr):
                            alarm_flag = 1

                method_time_sec[name] += time.perf_counter() - t0
                total_seen[name] += 1
                total_correct[name] += 1 - err
                if in_post_drift:
                    post_drift_seen[name] += 1
                    post_drift_correct[name] += 1 - err
                rolling_errors[name].append(err)

                row[f"{name}_err"] = err
                row[f"{name}_roll_err"] = round(
                    sum(rolling_errors[name]) / len(rolling_errors[name]), 4
                )
                row[f"{name}_alarm"] = alarm_flag

            # 2. Run CEP_Pool (SGP)
            t0 = time.perf_counter()
            if eff_delay <= 0:
                _, cep_err, cep_drifted = cep.step(t, x, y)
            else:
                cep_pred, pro_drifted, cep_cid = cep.observe_and_predict(t, x)
                cep_err = 0 if cep_pred == y else 1
                cep_drifted = pro_drifted
                delay_queues[cep_label].append((t, x, y, cep_pred, cep_cid))
                if len(delay_queues[cep_label]) > eff_delay:
                    emit_t, dx, dy, emit_pred, emit_cid = delay_queues[cep_label].popleft()
                    sup_drifted = cep.update_delayed_label(
                        t, emit_t, dx, dy, emit_cid, emit_pred=emit_pred
                    )
                    cep_drifted = cep_drifted or sup_drifted

            method_time_sec[cep_label] += time.perf_counter() - t0
            total_seen[cep_label] += 1
            total_correct[cep_label] += 1 - cep_err
            if in_post_drift:
                post_drift_seen[cep_label] += 1
                post_drift_correct[cep_label] += 1 - cep_err
            rolling_errors[cep_label].append(cep_err)

            row[f"{cep_label}_err"] = cep_err
            row[f"{cep_label}_roll_err"] = round(
                sum(rolling_errors[cep_label]) / len(rolling_errors[cep_label]), 4
            )
            row[f"{cep_label}_alarm"] = int(cep_drifted)

            sample_count += 1
            if not args.no_step_log:
                if log_writer is None:
                    log_path = results_dir / f"log_{run_meta['run_id']}.csv"
                    log_file = log_path.open("w", encoding="utf-8", newline="")
                    log_writer = csv.DictWriter(log_file, fieldnames=list(row.keys()))
                    log_writer.writeheader()
                log_writer.writerow(row)

    finally:
        if log_file is not None:
            log_file.close()
        if args.track_memory:
            _, peak_mem_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        else:
            peak_mem_bytes = 0
        consumer.close()

    if sample_count == 0:
        print("[CONSUMER] No data samples received. Exiting without writing CSV.")
        return

    peak_mem_mb = round(peak_mem_bytes / (1024 * 1024), 2)
    if log_path is None:
        log_path = results_dir / f"log_{run_meta['run_id']}.csv"

    # Evaluate and append to summary CSV
    summary_path = results_dir / args.summary_file
    summary_fields = [
        "run_id",
        "dataset",
        "seed",
        "delay",
        "observer",
        "method",
        "M1",
        "TDR",
        "FAR",
        "MTD_norm",
        "true",
        "repeated",
        "false",
        "mean_delay",
        "accuracy",
        "post_drift_acc",
        "pool_reuses",
        "pool_size",
        "avg_latency_ms",
        "peak_memory_mb",
    ]
    write_header = not summary_path.exists()

    all_alarms: dict[str, list[int]] = {
        name: runner.alarms for name, runner in baselines.items()
    }
    all_alarms[cep_label] = cep.alarms

    print(
        f"\n=== EVALUATION RESULTS | run_id={run_meta['run_id']} | "
        f"drifts={drift_points} | max_delay={args.max_delay} ==="
    )
    print(
        f"{'Method':12s} | {'M1':>6s} | {'TDR':>6s} | {'FAR':>6s} | {'MTD_n':>6s} | "
        f"{'Acc':>6s} | {'PostAcc':>7s} | {'ms/samp':>7s} | Notes"
    )
    print("-" * 92)

    summary_rows: list[dict[str, Any]] = []
    for name in method_names:
        res = evaluate_alarms(drift_points, all_alarms[name], max_delay=args.max_delay)
        acc = total_correct[name] / max(total_seen[name], 1)
        post_acc = (
            post_drift_correct[name] / post_drift_seen[name]
            if post_drift_seen[name] > 0
            else acc
        )
        avg_lat_ms = (method_time_sec[name] / max(total_seen[name], 1)) * 1000.0
        pool_reuses = cep.pool_reuses if name == cep_label else 0
        pool_size = len(cep.pool) if name == cep_label else 0

        note = (
            f"T={res['true']} Rep={res['repeated']} F={res['false']}"
            + (f" | reuses={pool_reuses} pool={pool_size}" if name == cep_label else "")
        )
        print(
            f"{name:12s} | {res['M1']:6.3f} | {res['TDR']:6.3f} | {res['FAR']:6.3f} | "
            f"{res['MTD_norm']:6.3f} | {acc:6.3f} | {post_acc:7.3f} | {avg_lat_ms:7.3f} | {note}"
        )

        summary_rows.append(
            {
                "run_id": run_meta["run_id"],
                "dataset": run_meta["dataset"],
                "seed": run_meta["seed"],
                "delay": run_meta["delay"],
                "observer": args.observer,
                "method": name,
                "M1": res["M1"],
                "TDR": res["TDR"],
                "FAR": res["FAR"],
                "MTD_norm": res["MTD_norm"],
                "true": res["true"],
                "repeated": res["repeated"],
                "false": res["false"],
                "mean_delay": res["mean_delay"],
                "accuracy": round(acc, 4),
                "post_drift_acc": round(post_acc, 4),
                "pool_reuses": pool_reuses,
                "pool_size": pool_size,
                "avg_latency_ms": round(avg_lat_ms, 4),
                "peak_memory_mb": peak_mem_mb,
            }
        )

    with summary_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        if write_header:
            writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n[SAVED] Per-step log : {log_path}")
    print(f"[SAVED] Summary CSV  : {summary_path}")


if __name__ == "__main__":
    main()
