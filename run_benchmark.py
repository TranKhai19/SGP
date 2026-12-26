"""Automated Kafka -> River benchmark runner for Phase 2 experiments.

Runs:
1. Main Benchmark Matrix (datasets x seeds) -> results/summary.csv
2. Ablation Study (Full vs NoLocal / NoGlobal / NoElim) -> results/ablation_summary.csv
3. Delayed Feedback Sweep (delay = 0, 50, 200, 500) -> results/delay_summary.csv

Each run uses an isolated Kafka topic and consumer group so runs never interfere.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
REAL_WORLD_DATASETS = ["Ins_Abr_Bal", "Ins_Grad_Bal", "Ins_Reocc_Bal", "Elec2"]


def run_single(
    dataset: str,
    seed: int,
    samples: int,
    delay: int,
    cep_detector: str,
    summary_file: str,
    keep_step_log: bool = True,
    cep_label: str = "CEP_Pool",
    cep_only: bool = False,
    drift_points: str | None = None,
    extra_consumer_args: list[str] | None = None,
) -> None:
    """Execute one isolated producer -> consumer run over Kafka."""
    uid = uuid.uuid4().hex[:8]
    topic = f"bench-{dataset.lower()}-s{seed}-d{delay}-{uid}"
    group_id = f"grp-{uid}"
    run_id = f"{dataset}_s{seed}_d{delay}_{cep_label}_{uid}"

    prod_cmd = [
        sys.executable,
        str(BASE_DIR / "producer.py"),
        "--dataset",
        dataset,
        "--seed",
        str(seed),
        "--samples",
        str(samples),
        "--delay",
        str(delay),
        "--topic",
        topic,
        "--run-id",
        run_id,
    ]
    if drift_points:
        prod_cmd.extend(["--drift-points", drift_points])

    cons_cmd = [
        sys.executable,
        str(BASE_DIR / "consumer.py"),
        "--topic",
        topic,
        "--group-id",
        group_id,
        "--cep-detector",
        cep_detector,
        "--cep-label",
        cep_label,
        "--summary-file",
        summary_file,
    ]
    if cep_only:
        cons_cmd.append("--cep-only")
    if not keep_step_log:
        cons_cmd.append("--no-step-log")
    if extra_consumer_args:
        cons_cmd.extend(extra_consumer_args)

    print(
        f"\n>>> [BENCH] dataset={dataset} | seed={seed} | delay={delay} | "
        f"label={cep_label} | summary={summary_file}"
    )
    subprocess.run(prod_cmd, check=True)
    subprocess.run(cons_cmd, check=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated Kafka benchmark suite for Concept Drift experiments."
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="SEA_Abr,SEA_Grad,Sine_Reocc,Agrawal_Abr",
        help="Comma-separated synthetic datasets (default: SEA_Abr,SEA_Grad,Sine_Reocc,Agrawal_Abr).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44",
        help="Comma-separated random seeds (default: 42,43,44).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=10000,
        help="Samples per synthetic stream (default: 10000).",
    )
    parser.add_argument(
        "--cep-detector",
        type=str,
        default="ddm",
        choices=["ddm", "adwin", "page_hinkley"],
        help="Internal detector for CEP_Pool (default: ddm).",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Also run CEP_Pool ablation study (Full, NoLocal, NoGlobal, NoElim).",
    )
    parser.add_argument(
        "--delay-sweep",
        action="store_true",
        help="Also run delayed feedback sweep (delay=0,50,200,500) on Sine_Reocc.",
    )
    parser.add_argument(
        "--real-world",
        action="store_true",
        help="Also run real-world River streams (INSECTS variants + Elec2) -> results/real_summary.csv.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Clear previous summary CSVs before running.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.fresh:
        for fname in ("summary.csv", "ablation_summary.csv", "delay_summary.csv", "real_summary.csv"):
            fpath = RESULTS_DIR / fname
            if fpath.exists():
                fpath.unlink()

    # 1. Main Benchmark Matrix (Synthetic)
    print(f"=== [1/4] MAIN BENCHMARK MATRIX: datasets={datasets}, seeds={seeds} ===")
    for ds in datasets:
        for idx, seed in enumerate(seeds):
            run_single(
                dataset=ds,
                seed=seed,
                samples=args.samples,
                delay=0,
                cep_detector=args.cep_detector,
                summary_file="summary.csv",
                keep_step_log=(idx == 0),
            )

    # 2. Ablation Study (24,000 samples, 5 recurring drifts across 4 concepts)
    if args.ablation:
        print("\n=== [2/4] ABLATION STUDY (CEP_Pool variants on Sine_Multi & SEA_Abr) ===")
        ablation_configs = [
            ("CEP_Full", ["--max-pool-size", "2"]),
            ("CEP_NoGate", ["--max-pool-size", "2", "--no-safety-gate"]),
            ("CEP_NoLocal", ["--max-pool-size", "2", "--no-local-gene"]),
            ("CEP_NoElim", ["--max-pool-size", "2", "--no-elimination"]),
        ]
        ablation_scenarios = [
            ("Sine_Multi", 24000, "4000,8000,12000,16000,20000"),
            ("SEA_Abr", 20000, "4000,8000,12000,16000"),
        ]
        for ds, ab_samples, ab_dps in ablation_scenarios:
            for seed in seeds[:3]:
                for label, extra in ablation_configs:
                    run_single(
                        dataset=ds,
                        seed=seed,
                        samples=ab_samples,
                        delay=0,
                        cep_detector=args.cep_detector,
                        summary_file="ablation_summary.csv",
                        keep_step_log=False,
                        cep_label=label,
                        cep_only=True,
                        drift_points=ab_dps,
                        extra_consumer_args=extra,
                    )

    # 3. Delayed Feedback Sweep (all seeds for statistical rigor)
    if args.delay_sweep:
        print("\n=== [3/4] DELAYED FEEDBACK SWEEP (delay = 0, 50, 200, 500) ===")
        delay_ds = "Sine_Reocc" if "Sine_Reocc" in datasets else datasets[0]
        for delay in (0, 50, 200, 500):
            for seed in seeds:
                run_single(
                    dataset=delay_ds,
                    seed=seed,
                    samples=args.samples,
                    delay=delay,
                    cep_detector=args.cep_detector,
                    summary_file="delay_summary.csv",
                    keep_step_log=False,
                )

    # 4. Real-World Streams (INSECTS + Elec2 via River)
    if args.real_world:
        print(f"\n=== [4/4] REAL-WORLD BENCHMARKS: {REAL_WORLD_DATASETS} ===")
        for ds in REAL_WORLD_DATASETS:
            run_single(
                dataset=ds,
                seed=seeds[0],
                samples=args.samples,
                delay=0,
                cep_detector=args.cep_detector,
                summary_file="real_summary.csv",
                keep_step_log=True,
            )

    print("\n[BENCHMARK COMPLETE] Results written to:", RESULTS_DIR)
    print("Next: run `.venv/bin/python plot_results.py` to generate IEEE tables & figures.")


if __name__ == "__main__":
    main()
