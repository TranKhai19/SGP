"""Multi-dataset Kafka stream producer for concept drift experiments.

Supports synthetic River streams (SEA_Abr, SEA_Grad, Sine_Reocc, Agrawal_Abr)
and real-world CSV datasets (e.g., INSECTS variants: Ins_Abr_Bal, Ins_Grad_Bal,
Ins_Reocc_Bal). Emits start/data/end events so consumer.py can automatically
track runs and export CSV results.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from confluent_kafka import Producer
from river import datasets

# Official ground-truth drift points for INSECTS benchmarks (Souza et al., 2020)
INSECTS_DEFAULT_DRIFTS: dict[str, list[int]] = {
    "Ins_Abr_Bal": [14352, 19500, 33240, 38682, 39510],
    "Ins_Grad_Bal": [14028],
    "Ins_Reocc_Bal": [26568, 53364],
}

RIVER_INSECTS_VARIANTS: dict[str, str] = {
    "Ins_Abr_Bal": "abrupt_balanced",
    "Ins_Grad_Bal": "gradual_balanced",
    "Ins_Reocc_Bal": "incremental_reoccurring_balanced",
}


def _parse_drift_points(raw: str | None, default: list[int]) -> list[int]:
    if not raw:
        return default
    return sorted(int(p.strip()) for p in raw.split(",") if p.strip())


def _iter_synthetic_stream(
    dataset: str,
    total_samples: int,
    seed: int,
    drift_points: list[int],
    gradual_width: int = 500,
) -> Iterator[tuple[int, dict[str, Any], int, bool, int]]:
    """Yield (t, x, y, is_drift_point, concept) for synthetic River datasets."""
    rng = random.Random(seed)
    drift_set = set(drift_points)

    if dataset in ("SEA_Abr", "SEA_Grad"):
        streams = [
            iter(datasets.synth.SEA(variant=0, seed=seed)),
            iter(datasets.synth.SEA(variant=1, seed=seed + 1000)),
        ]
    elif dataset == "Sine_Reocc":
        streams = [
            iter(datasets.synth.Sine(classification_function=0, seed=seed)),
            iter(datasets.synth.Sine(classification_function=1, seed=seed + 1000)),
        ]
    elif dataset == "Sine_Multi":
        # 4 distinct Sine concepts cycling (0 -> 1 -> 2 -> 3 -> 0 -> 1) for multi-concept ablation
        streams = [
            iter(datasets.synth.Sine(classification_function=c, seed=seed + c * 1000))
            for c in range(4)
        ]
    elif dataset == "Agrawal_Abr":
        streams = [
            iter(datasets.synth.Agrawal(classification_function=0, seed=seed)),
            iter(datasets.synth.Agrawal(classification_function=2, seed=seed + 1000)),
        ]
    elif dataset == "RBF_Reocc":
        # Hard 15-feature, 4-class, 20-centroid recurring stream cycling 0 -> 1 -> 2 -> 0 -> 1 -> 2
        streams = [
            iter(
                datasets.synth.RandomRBF(
                    seed_model=seed * 10 + c + 1,
                    seed_sample=seed + c * 100,
                    n_classes=4,
                    n_features=15,
                    n_centroids=20,
                )
            )
            for c in range(3)
        ]
    elif dataset == "RBF_Trap":
        # Adversarial P(X)-collision trap:
        # 0..3k: (P0, f0)=C0 | 3k..6k: (P1, f1)=C1 | 6k..9k: (P0, f0)=C0 (true recur)
        # 9k..12k: (P1, (f1+1)%4)=C2 (TRAP: P1(X) recurs but P(Y|X) flipped!)
        s0 = iter(datasets.synth.RandomRBF(seed_model=seed * 10 + 1, seed_sample=seed + 100, n_classes=4, n_features=15, n_centroids=20))
        s1 = iter(datasets.synth.RandomRBF(seed_model=seed * 10 + 2, seed_sample=seed + 200, n_classes=4, n_features=15, n_centroids=20))
        sorted_dps = sorted(drift_points) if len(drift_points) >= 3 else [3000, 6000, 9000]
        d1, d2, d3 = sorted_dps[0], sorted_dps[1], sorted_dps[2]
        for t in range(1, total_samples + 1):
            if t < d1:
                x, y = next(s0)
                concept = 0
            elif t < d2:
                x, y = next(s1)
                concept = 1
            elif t < d3:
                x, y = next(s0)
                concept = 0
            else:
                x, y = next(s1)
                y = (int(y) + 1) % 4
                concept = 2
            yield t, x, int(y), (t in drift_set), concept
        return
    elif dataset == "RBF_Trap_Partial":
        # Harder partial-flip P(X)-collision trap:
        # 0..3k: C0 | 3k..6k: C1 | 6k..9k: C0 (true recur)
        # 9k..12k: P1(X) recurs, ONLY classes 0 <-> 1 swapped (classes 2, 3 unchanged -> ~50% retained acc!)
        s0 = iter(datasets.synth.RandomRBF(seed_model=seed * 10 + 1, seed_sample=seed + 100, n_classes=4, n_features=15, n_centroids=20))
        s1 = iter(datasets.synth.RandomRBF(seed_model=seed * 10 + 2, seed_sample=seed + 200, n_classes=4, n_features=15, n_centroids=20))
        sorted_dps = sorted(drift_points) if len(drift_points) >= 3 else [3000, 6000, 9000]
        d1, d2, d3 = sorted_dps[0], sorted_dps[1], sorted_dps[2]
        for t in range(1, total_samples + 1):
            if t < d1:
                x, y = next(s0)
                concept = 0
            elif t < d2:
                x, y = next(s1)
                concept = 1
            elif t < d3:
                x, y = next(s0)
                concept = 0
            else:
                x, y = next(s1)
                yi = int(y)
                if yi == 0:
                    yi = 1
                elif yi == 1:
                    yi = 0
                y = yi
                concept = 2
            yield t, x, int(y), (t in drift_set), concept
        return
    elif dataset == "RBF_Trap_Evicted":
        # Evicted-specialist trap: 4 distinct RBF concepts cycling 0 -> 1 -> 2 -> 3 -> 0
        # Evaluated with K_max=2 so C0 is evicted before t=12000 when C0 recurs!
        streams = [
            iter(
                datasets.synth.RandomRBF(
                    seed_model=seed * 10 + c + 1,
                    seed_sample=seed + c * 100,
                    n_classes=4,
                    n_features=15,
                    n_centroids=20,
                )
            )
            for c in range(4)
        ]
    elif dataset == "RBF_Virtual":
        # Pure virtual drift: P(X) cycles across 3 15-D Gaussian clusters (0->1->2->0->1->2),
        # while the 4-class linear decision boundary P(Y|X) remains 100% invariant (concept=0).
        np_rng = np.random.default_rng(seed)
        n_features = 15
        W = np_rng.normal(0.0, 1.0, size=(4, n_features))
        means = [np_rng.uniform(-1.5, 1.5, size=n_features) for _ in range(3)]
        stds = [np_rng.uniform(0.5, 1.2, size=n_features) for _ in range(3)]
        px_regime = 0
        for t in range(1, total_samples + 1):
            if t in drift_set:
                px_regime = (px_regime + 1) % 3
            xv = np_rng.normal(means[px_regime], stds[px_regime])
            y = int(np.argmax(W @ xv))
            x = {f"f{i}": float(xv[i]) for i in range(n_features)}
            yield t, x, y, (t in drift_set), 0
        return
    elif dataset == "Agrawal_NonRec":
        # Strictly non-recurring Agrawal cycling 4 distinct functions (0 -> 2 -> 4 -> 6)
        funcs = [0, 2, 4, 6]
        streams = [
            iter(datasets.synth.Agrawal(classification_function=f, seed=seed + i * 1000))
            for i, f in enumerate(funcs)
        ]
    else:
        raise ValueError(f"Unsupported synthetic dataset: {dataset}")

    if dataset == "SEA_Grad":
        # Gradual drift using sigmoid mixing between Concept 0 and Concept 1
        # Transitions centered at each drift point
        sorted_dps = sorted(drift_points)
        for t in range(1, total_samples + 1):
            # Determine probability of Concept 1 across transitions
            prob_c1 = 0.0
            for idx, dp in enumerate(sorted_dps):
                # Alternating transitions: even idx 0->1, odd idx 1->0
                z = (t - dp) / max(gradual_width / 4.0, 1.0)
                z = max(-50.0, min(50.0, z))
                sig = 1.0 / (1.0 + math.exp(-z))
                if idx % 2 == 0:
                    prob_c1 = max(prob_c1, sig) if idx == 0 else prob_c1 + sig
                else:
                    prob_c1 = prob_c1 * (1.0 - sig)
            prob_c1 = max(0.0, min(1.0, prob_c1))
            active_concept = 1 if rng.random() < prob_c1 else 0
            x, y = next(streams[active_concept])
            yield t, x, int(y), (t in drift_set), active_concept
    else:
        n_concepts = len(streams)
        active_concept = 0
        for t in range(1, total_samples + 1):
            if t in drift_set:
                active_concept = (active_concept + 1) % n_concepts
            x, y = next(streams[active_concept])
            yield t, x, int(y), (t in drift_set), active_concept


def _iter_csv_stream(
    csv_path: Path,
    drift_points: list[int],
    max_samples: int | None = None,
    label_col: str | None = None,
) -> Iterator[tuple[int, dict[str, Any], Any, bool, int]]:
    """Yield (t, x, y, is_drift_point, concept) from a CSV file (e.g., INSECTS)."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV dataset not found at {csv_path}. "
            "Place INSECTS CSV files under data/ or pass --csv-path."
        )

    drift_set = set(drift_points)
    concept = 0

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {csv_path}")
        target_col = label_col or reader.fieldnames[-1]
        feature_cols = [c for c in reader.fieldnames if c != target_col]

        for t, row in enumerate(reader, start=1):
            if max_samples is not None and t > max_samples:
                break
            if t in drift_set:
                concept += 1

            x: dict[str, Any] = {}
            for col in feature_cols:
                raw_val = row[col]
                try:
                    x[col] = float(raw_val)
                except (TypeError, ValueError):
                    x[col] = raw_val

            raw_y = row[target_col]
            try:
                y: Any = int(float(raw_y))
            except (TypeError, ValueError):
                y = raw_y

            yield t, x, y, (t in drift_set), concept


def _iter_river_real_stream(
    dataset: str,
    drift_points: list[int],
    max_samples: int | None = None,
) -> Iterator[tuple[int, dict[str, Any], Any, bool, int]]:
    """Yield (t, x, y, is_drift_point, concept) from River's real-world datasets."""
    if dataset in RIVER_INSECTS_VARIANTS:
        stream = datasets.Insects(variant=RIVER_INSECTS_VARIANTS[dataset])
    elif dataset == "Elec2":
        stream = datasets.Elec2()
    else:
        raise ValueError(f"Unsupported River real-world dataset: {dataset}")

    drift_set = set(drift_points)
    concept = 0
    for t, (raw_x, raw_y) in enumerate(stream, start=1):
        if max_samples is not None and t > max_samples:
            break
        if t in drift_set:
            concept += 1

        x: dict[str, Any] = {}
        for k, v in raw_x.items():
            if isinstance(v, bool):
                x[k] = int(v)
            elif isinstance(v, (int, float)):
                x[k] = float(v)
            else:
                try:
                    x[k] = float(v)
                except (TypeError, ValueError):
                    x[k] = v

        if isinstance(raw_y, bool):
            y: Any = int(raw_y)
        else:
            try:
                y = int(float(raw_y))
            except (TypeError, ValueError):
                y = str(raw_y)

        yield t, x, y, (t in drift_set), concept


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kafka producer for concept drift benchmark datasets."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="SEA_Abr",
        choices=[
            "SEA_Abr",
            "SEA_Grad",
            "Sine_Reocc",
            "Sine_Multi",
            "Agrawal_Abr",
            "Agrawal_NonRec",
            "RBF_Reocc",
            "RBF_Trap",
            "RBF_Trap_Partial",
            "RBF_Trap_Evicted",
            "RBF_Virtual",
            "Ins_Abr_Bal",
            "Ins_Grad_Bal",
            "Ins_Reocc_Bal",
            "Elec2",
            "CSV",
        ],
        help="Dataset scenario to stream (default: SEA_Abr).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--samples",
        type=int,
        default=10000,
        help="Number of samples for synthetic streams or max cap for CSV (default: 10000).",
    )
    parser.add_argument(
        "--drift-points",
        type=str,
        default=None,
        help="Comma-separated drift timestamps (default: 3000,7000 for synthetic).",
    )
    parser.add_argument(
        "--gradual-width",
        type=int,
        default=500,
        help="Transition width for gradual drift (default: 500).",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=0,
        help="Simulated label feedback delay in samples (default: 0).",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default=None,
        help="Path to CSV file for INSECTS or custom CSV datasets.",
    )
    parser.add_argument(
        "--label-col",
        type=str,
        default=None,
        help="Target label column name for CSV datasets (default: last column).",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default="drift-stream",
        help="Kafka topic name (default: drift-stream).",
    )
    parser.add_argument(
        "--bootstrap-servers",
        type=str,
        default="localhost:9092",
        help="Kafka bootstrap servers (default: localhost:9092).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Unique run identifier (auto-generated if omitted).",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = args.run_id or f"{args.dataset}_s{args.seed}_d{args.delay}_{ts}"

    is_real_river = args.dataset in ("Ins_Abr_Bal", "Ins_Grad_Bal", "Ins_Reocc_Bal", "Elec2")
    if args.dataset == "CSV":
        drift_points = _parse_drift_points(args.drift_points, [])
        csv_path = Path(args.csv_path) if args.csv_path else Path(__file__).resolve().parent / "data" / "custom.csv"
        stream = _iter_csv_stream(
            csv_path=csv_path,
            drift_points=drift_points,
            max_samples=args.samples,
            label_col=args.label_col,
        )
    elif is_real_river:
        default_dps = INSECTS_DEFAULT_DRIFTS.get(args.dataset, [])
        drift_points = _parse_drift_points(args.drift_points, default_dps)
        csv_path = (
            Path(args.csv_path)
            if args.csv_path
            else Path(__file__).resolve().parent / "data" / f"{args.dataset}.csv"
        )
        if csv_path.exists():
            stream = _iter_csv_stream(
                csv_path=csv_path,
                drift_points=drift_points,
                max_samples=None,
                label_col=args.label_col,
            )
        else:
            stream = _iter_river_real_stream(
                dataset=args.dataset,
                drift_points=drift_points,
                max_samples=None,
            )
    else:
        drift_points = _parse_drift_points(args.drift_points, [3000, 7000])
        stream = _iter_synthetic_stream(
            dataset=args.dataset,
            total_samples=args.samples,
            seed=args.seed,
            drift_points=drift_points,
            gradual_width=args.gradual_width,
        )

    producer = Producer({"bootstrap.servers": args.bootstrap_servers})

    start_msg = {
        "event": "start",
        "run_id": run_id,
        "dataset": args.dataset,
        "seed": args.seed,
        "delay": args.delay,
        "drift_points": drift_points,
    }
    producer.produce(args.topic, value=json.dumps(start_msg).encode("utf-8"))
    producer.flush()

    print(
        f"[PRODUCER] Starting run_id={run_id} | dataset={args.dataset} | "
        f"seed={args.seed} | delay={args.delay} | drifts={drift_points}"
    )

    sent = 0
    for t, x, y, is_drift, concept in stream:
        if is_drift:
            print(f"[PRODUCER] Triggered drift at t={t} -> Concept {concept}")

        payload = {
            "event": "data",
            "run_id": run_id,
            "t": t,
            "x": x,
            "y": y,
            "is_drift_point": is_drift,
            "concept": concept,
        }
        producer.produce(args.topic, value=json.dumps(payload).encode("utf-8"))
        sent = t

        if t % 1000 == 0:
            producer.flush()
            print(f"[PRODUCER] Sent {t} samples")

    end_msg = {
        "event": "end",
        "run_id": run_id,
        "total_samples": sent,
    }
    producer.produce(args.topic, value=json.dumps(end_msg).encode("utf-8"))
    producer.flush()
    print(f"[PRODUCER] Done. Total sent: {sent} samples (run_id={run_id}).")


if __name__ == "__main__":
    main()
