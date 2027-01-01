"""Generate IEEE-ready tables, figures, and Friedman-Nemenyi statistical tests.

Reads CSV files from results/ and writes clean, publication-grade outputs to results/figures/:
1. table_main.md & table_main.tex      : Synthetic benchmark table (mean +- std, best bolded)
2. table_real.md & table_real.tex      : Real-world benchmark table (INSECTS + Elec2)
3. fig1_error_rate_<dataset>.png/.pdf  : Zoomed rolling error rate (skips t<100 warm-up spike)
4. fig2_m1_heatmap.png/.pdf            : Clean M1 heatmap (no leaked gridlines)
5. fig3_cd_diagram.png/.pdf            : Friedman-Nemenyi Critical Difference diagram
6. fig4_ablation.png/.pdf              : Ablation bar chart (non-negative error bars, 1 shared legend)
7. fig5_delay_robustness.png/.pdf      : Delayed feedback curves (1 shared legend, 1-col legible font)
8. fig6_real_world.png/.pdf            : Real-world INSECTS + Elec2 summary & error trajectory
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

# Studentized range critical values q_alpha / sqrt(2) for Nemenyi test at alpha=0.05
# Indexed by number of classifiers k = 2..10 (Demsar, 2006)
NEMENYI_Q_005 = {
    2: 1.960,
    3: 2.343,
    4: 2.569,
    5: 2.728,
    6: 2.850,
    7: 2.949,
    8: 3.031,
    9: 3.102,
    10: 3.164,
}

METHOD_ORDER = ["ADWIN", "DDM", "PageHinkley", "CEP_Pool"]
DISPLAY_NAMES = {
    "ADWIN": "ADWIN",
    "DDM": "DDM",
    "PageHinkley": "PageHinkley",
    "CEP_Pool": "SGP",
    "CEP_Full": "SGP_Full",
    "CEP_NoGate": "SGP_NoGate",
    "CEP_NoLocal": "SGP_NoLocal",
    "CEP_NoGlobal": "SGP_NoGlobal",
    "CEP_NoElim": "SGP_NoElim",
}
PALETTE = {
    "ADWIN": "#4C72B0",
    "DDM": "#DD8452",
    "PageHinkley": "#55A868",
    "CEP_Pool": "#C44E52",
    "SGP": "#C44E52",
}


def disp(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


def plot_pipeline_diagram(out_dir: Path) -> None:
    """Draw compact print-legible 4-step closed-loop Kafka-River and SGP workflow diagram."""
    fig, ax = plt.subplots(figsize=(6.4, 3.25))
    ax.set_xlim(-1.35, 11.95)
    ax.set_ylim(0.15, 7.45)
    ax.axis("off")

    cx = 5.3
    ring = patches.Circle(
        (cx, 3.80),
        radius=2.15,
        fill=False,
        edgecolor="#BCC6D4",
        linestyle=(0, (1.5, 3.0)),
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(ring)

    ax.text(cx, 4.18, "Closed-Loop", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#2B3A4A")
    ax.text(cx, 3.42, "Prequential\nStream", ha="center", va="center", fontsize=9.0, style="italic", color="#4A5A6A")

    def draw_box(x: float, y: float, w: float, h: float, title: str, subtitle: str, fc: str, ec: str, tc: str, sc: str) -> None:
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.10,rounding_size=0.22",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=10.0, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.27, subtitle, ha="center", va="center", fontsize=8.9, color=sc, zorder=4)

    draw_box(2.05, 5.75, 6.50, 1.50, "1. Kafka Ingestion", r"Streams + bounded queue ($d \leq d_{\max}$)", "#F0F4F8", "#1B365D", "#102030", "#2B3A4A")
    draw_box(7.35, 2.82, 4.35, 1.92, "2. Predict & Monitor", "Hoeffding Tree\n" + r"Detector + $\mathcal{O}(F)$ Genes", "#F7F8FA", "#2B3A4A", "#102030", "#2B3A4A")
    draw_box(1.55, 0.30, 7.50, 1.50, "3. SGP Tentative Reactivation", r"Switch $\rightarrow$ Verify / Rollback + LRU", "#FDF2F3", "#9B1B30", "#7A0F22", "#5C1B24")
    draw_box(-1.10, 2.82, 4.35, 1.92, "4. Isolate & Update", r"Delayed $y_{t-d}$ Routing" + "\n" + r"$e_{\mathrm{emit}}$, Prec/Rec, RAM", "#F1F8F3", "#246A39", "#154724", "#1E522E")

    arrow_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", lw=1.9, zorder=2)
    ax.annotate("", xy=(9.65, 4.92), xytext=(8.72, 6.38), arrowprops=dict(connectionstyle="arc3,rad=-0.20", color="#1B365D", **arrow_kw))
    ax.text(10.65, 5.95, r"unlabeled $x_t$", ha="center", va="center", fontsize=9.2, color="#1B365D")
    ax.annotate("", xy=(9.22, 1.15), xytext=(9.65, 2.66), arrowprops=dict(connectionstyle="arc3,rad=-0.16", color="#9B1B30", **arrow_kw))
    ax.text(10.82, 1.88, r"$P(X)$ shift /" + "\ndrift alarm", ha="center", va="center", fontsize=9.0, style="italic", color="#7A0F22")
    ax.annotate("", xy=(0.95, 2.66), xytext=(1.38, 1.15), arrowprops=dict(connectionstyle="arc3,rad=-0.16", color="#246A39", **arrow_kw))
    ax.text(-0.28, 1.88, "active\nmodel", ha="center", va="center", fontsize=9.0, style="italic", color="#154724")
    # Direct delayed-label feed from Kafka queue (1) to Isolate & Update (4)
    ax.annotate("", xy=(1.82, 4.92), xytext=(2.60, 5.64), arrowprops=dict(connectionstyle="arc3,rad=0.14", color="#246A39", linestyle=(0, (3.2, 2.0)), **arrow_kw))
    ax.text(
        3.48,
        5.22,
        r"delayed $y_{t-d}$",
        ha="center",
        va="center",
        fontsize=8.6,
        style="italic",
        color="#154724",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.2),
        zorder=4,
    )
    ax.annotate("", xy=(1.88, 6.38), xytext=(0.95, 4.92), arrowprops=dict(connectionstyle="arc3,rad=-0.20", color="#1B365D", **arrow_kw))
    ax.text(-0.08, 5.95, "next step\n" + r"$t + 1$", ha="center", va="center", fontsize=9.2, style="italic", color="#102030")

    out_base = out_dir / "fig0_pipeline"
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{out_base}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_base}.png/.pdf")


def setup_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "cm",
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.8,
            "figure.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _style_open_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)


def generate_main_tables(df: pd.DataFrame, out_dir: Path) -> None:
    """Export Markdown and IEEE LaTeX main comparison tables (mean +- std)."""
    df = df.copy()
    df["avg_latency_us"] = df["avg_latency_ms"] * 1000.0
    metrics = ["M1", "TDR", "FAR", "MTD_norm", "accuracy", "post_drift_acc", "avg_latency_us"]
    lower_is_better = {"FAR", "MTD_norm", "avg_latency_us"}

    grouped = df.groupby(["dataset", "method"])[metrics].agg(["mean", "std"]).reset_index()
    datasets = sorted(df["dataset"].unique())
    methods = [m for m in METHOD_ORDER if m in df["method"].unique()]

    md_lines = [
        "# Main Benchmark Results (Mean ± Std)",
        "",
        "| Dataset | Method | M1 ↑ | TDR ↑ | FAR ↓ | MTD_norm ↓ | Acc ↑ | Post-Drift Acc ↑ | µs/sample ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    tex_lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Main Benchmark Comparison Across Five Seeds (Mean $\pm$ Std). Best Mean Values per Dataset Are in \textbf{Bold}.}",
        r"\label{tab:main_results}",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Dataset & Method & $M_1 \uparrow$ & $\text{TDR} \uparrow$ & $\text{FAR} \downarrow$ & $\text{MTD}_{\text{norm}} \downarrow$ & Acc $\uparrow$ & Post-Drift Acc $\uparrow$ & $\mu$s/sample $\downarrow$ \\",
        r"\midrule",
    ]

    for ds_idx, ds in enumerate(datasets):
        sub = grouped[grouped["dataset"] == ds]
        best_vals: dict[str, float] = {}
        for m in metrics:
            col_means = sub[(m, "mean")]
            best_vals[m] = float(col_means.min() if m in lower_is_better else col_means.max())

        for m_idx, method in enumerate(methods):
            row = sub[sub["method"] == method]
            if row.empty:
                continue
            d_method = disp(method)
            md_cells = [ds if m_idx == 0 else "", d_method]
            tex_cells = [
                f"\\multirow{{{len(methods)}}}{{*}}{{\\texttt{{{ds.replace('_', r'\_')}}}}}"
                if m_idx == 0
                else "",
                f"\\texttt{{{d_method}}}" if method == "CEP_Pool" else d_method,
            ]

            for metric in metrics:
                mean_v = float(row[(metric, "mean")].iloc[0])
                std_v = float(row[(metric, "std")].iloc[0])
                if math.isnan(std_v):
                    std_v = 0.0
                fmt = "{:.1f}" if metric == "avg_latency_us" else "{:.3f}"
                s_md = f"{fmt.format(mean_v)} ± {fmt.format(std_v)}"
                s_tex = f"{fmt.format(mean_v)} $\\pm$ {fmt.format(std_v)}"

                is_best = abs(mean_v - best_vals[metric]) < 1e-6
                md_cells.append(f"**{s_md}**" if is_best else s_md)
                tex_cells.append(f"\\textbf{{{s_tex}}}" if is_best else s_tex)

            md_lines.append("| " + " | ".join(md_cells) + " |")
            tex_lines.append(" & ".join(tex_cells) + r" \\")

        if ds_idx < len(datasets) - 1:
            tex_lines.append(r"\midrule")

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

    (out_dir / "table_main.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "table_main.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {out_dir / 'table_main.md'} and table_main.tex")


def generate_real_tables(real_path: Path, out_dir: Path) -> None:
    """Export Markdown and IEEE LaTeX tables for real-world benchmarks (INSECTS + Elec2)."""
    if not real_path.exists():
        print("[SKIP] No real_summary.csv found for real-world tables.")
        return

    df = pd.read_csv(real_path)
    df["avg_latency_us"] = df["avg_latency_ms"] * 1000.0
    ds_order = [d for d in ["Ins_Reocc_Bal", "Ins_Abr_Bal", "Ins_Grad_Bal", "Elec2"] if d in df["dataset"].unique()]
    methods = [m for m in METHOD_ORDER if m in df["method"].unique()]

    md_lines = [
        "# Real-World Benchmark Results (INSECTS & Elec2 over Apache Kafka)",
        "",
        "| Dataset | Method | M1 ↑ | TDR ↑ | FAR ↓ | False Alarms ↓ | Acc ↑ | Post-Drift Acc ↑ | Reuses / Pool | µs/sample ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Real-World Streaming Benchmark Results (INSECTS and Elec2 over Apache Kafka). \texttt{Elec2} Has No Ground-Truth Drift Timestamps (``--''). Best Values per Dataset Are in \textbf{Bold}.}",
        r"\label{tab:real_results}",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Dataset & Method & $M_1 \uparrow$ & $\text{TDR} \uparrow$ & $\text{FAR} \downarrow$ & False Alarms $\downarrow$ & Acc $\uparrow$ & Post-Acc $\uparrow$ & Reuses/Pool & $\mu$s/samp $\downarrow$ \\",
        r"\midrule",
    ]

    for ds_idx, ds in enumerate(ds_order):
        sub = df[df["dataset"] == ds]
        no_gt = ds == "Elec2"
        best_m1 = float(sub["M1"].max())
        best_tdr = float(sub["TDR"].max())
        best_far = float(sub["FAR"].min())
        best_false = int(sub["false"].min())
        best_acc = float(sub["accuracy"].max())
        best_post = float(sub["post_drift_acc"].max())
        best_lat = float(sub["avg_latency_us"].min())

        for m_idx, method in enumerate(methods):
            r = sub[sub["method"] == method]
            if r.empty:
                continue
            r = r.iloc[0]
            m1_s = "--" if no_gt else (f"**{r['M1']:.4f}**" if abs(r["M1"] - best_m1) < 1e-6 else f"{r['M1']:.4f}")
            tdr_s = "--" if no_gt else (f"**{r['TDR']:.3f}**" if abs(r["TDR"] - best_tdr) < 1e-6 else f"{r['TDR']:.3f}")
            far_s = "--" if no_gt else (f"**{r['FAR']:.3f}**" if abs(r["FAR"] - best_far) < 1e-6 else f"{r['FAR']:.3f}")
            f_cnt = int(r["false"])
            f_s = f"**{f_cnt}**" if f_cnt == best_false else f"{f_cnt}"
            acc_s = f"**{r['accuracy']:.4f}**" if abs(r["accuracy"] - best_acc) < 1e-6 else f"{r['accuracy']:.4f}"
            post_s = "--" if no_gt else (f"**{r['post_drift_acc']:.4f}**" if abs(r["post_drift_acc"] - best_post) < 1e-6 else f"{r['post_drift_acc']:.4f}")
            reuse_s = f"{int(r['pool_reuses'])} / {int(r['pool_size'])}"
            lat_s = f"**{r['avg_latency_us']:.1f}**" if abs(r["avg_latency_us"] - best_lat) < 1e-6 else f"{r['avg_latency_us']:.1f}"

            d_method = disp(method)
            md_lines.append(
                "| "
                + " | ".join([ds if m_idx == 0 else "", d_method, m1_s, tdr_s, far_s, f_s, acc_s, post_s, reuse_s, lat_s])
                + " |"
            )

            def _to_tex(val: str) -> str:
                if val.startswith("**") and val.endswith("**"):
                    return f"\\textbf{{{val[2:-2]}}}"
                return val

            tex_cells = [
                f"\\multirow{{{len(methods)}}}{{*}}{{\\texttt{{{ds.replace('_', r'\_')}}}}}" if m_idx == 0 else "",
                f"\\texttt{{{d_method}}}" if method == "CEP_Pool" else d_method,
                _to_tex(m1_s),
                _to_tex(tdr_s),
                _to_tex(far_s),
                _to_tex(f_s),
                _to_tex(acc_s),
                _to_tex(post_s),
                reuse_s.replace(" / ", "/"),
                _to_tex(lat_s),
            ]
            tex_lines.append(" & ".join(tex_cells) + r" \\")
        if ds_idx < len(ds_order) - 1:
            tex_lines.append(r"\midrule")

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (out_dir / "table_real.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "table_real.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {out_dir / 'table_real.md'} and table_real.tex")


def plot_error_rate_timelines(results_dir: Path, out_dir: Path) -> None:
    """Plot zoomed rolling error rate (skipping t<100 warm-up spike so curves fill the canvas)."""
    synth_prefixes = {"Agrawal_Abr", "SEA_Abr", "SEA_Grad", "Sine_Reocc"}
    log_files = sorted(results_dir.glob("log_*.csv"))
    if not log_files:
        print("[SKIP] No log_*.csv files found for error-rate timelines.")
        return

    by_dataset: dict[str, Path] = {}
    for lf in log_files:
        parts = lf.stem.replace("log_", "").split("_s")
        ds_name = parts[0] if parts else lf.stem
        if ds_name in synth_prefixes:
            by_dataset[ds_name] = lf

    for ds_name, lf in sorted(by_dataset.items()):
        df = pd.read_csv(lf)
        methods = [m for m in METHOD_ORDER if f"{m}_roll_err" in df.columns]
        if not methods:
            continue

        # Skip initial cold-start warm-up (t < 150) when computing y_max so lines are NOT squished to bottom!
        df_plot = df[df["t"] >= 150].copy()
        data_max = float(df_plot[[f"{m}_roll_err" for m in methods]].max().max())
        y_top = min(1.0, max(0.24, data_max * 1.32))

        fig, ax = plt.subplots(figsize=(6.4, 2.85))
        _style_open_axes(ax)

        for m in methods:
            is_ours = m == "CEP_Pool"
            ax.plot(
                df_plot["t"],
                df_plot[f"{m}_roll_err"],
                label=disp(m),
                color=PALETTE.get(m),
                linewidth=1.85 if is_ours else 1.05,
                alpha=0.95 if is_ours else 0.72,
                zorder=4 if is_ours else 3,
            )

        # True drift points
        drift_ts = df.loc[df["is_drift_point"] == 1, "t"].tolist()
        for idx, dt in enumerate(drift_ts):
            ax.axvline(
                dt,
                color="#222222",
                linestyle="--",
                linewidth=1.1,
                alpha=0.75,
                label="True Drift" if idx == 0 else None,
                zorder=2,
            )

        # Compact alarm strip neatly tucked in the top 16% of the zoomed y-band
        ax.set_ylim(0.0, y_top)
        ax.set_xlim(0, int(df["t"].max()))
        for m_idx, m in enumerate(methods):
            alarm_ts = df.loc[df[f"{m}_alarm"] == 1, "t"].tolist()
            if alarm_ts:
                y_pos = y_top * (0.96 - 0.042 * m_idx)
                ax.scatter(
                    alarm_ts,
                    [y_pos] * len(alarm_ts),
                    color=PALETTE.get(m),
                    marker="v",
                    s=28 if m == "CEP_Pool" else 22,
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=6,
                )

        ax.set_xlabel("Stream Time Step (t)")
        ax.set_ylabel("Rolling Error (w=200)")
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=5,
            frameon=False,
            handlelength=1.4,
            columnspacing=0.9,
            fontsize=8.2,
        )

        out_base = out_dir / f"fig1_error_rate_{ds_name}"
        fig.savefig(f"{out_base}.png")
        fig.savefig(f"{out_base}.pdf")
        plt.close(fig)
        print(f"[OK] Saved {out_base}.png/.pdf (zoomed ylim=0..{y_top:.2f})")


def plot_m1_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot clean M1 heatmap without leaked gridlines or redundant title."""
    pivot = df.pivot_table(index="method", columns="dataset", values="M1", aggfunc="mean")
    methods = [m for m in METHOD_ORDER if m in pivot.index]
    sorted_cols = pivot.mean(axis=0).sort_values(ascending=True).index.tolist()
    pivot = pivot.loc[methods, sorted_cols]
    pivot.index = [disp(m) for m in pivot.index]

    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        linewidths=1.2,
        linecolor="white",
        annot_kws={"size": 10},
        cbar_kws={"label": "Mean M1 Score", "shrink": 0.92},
        ax=ax,
    )
    ax.grid(False)
    ax.set_xlabel("Dataset (Hardest to Easiest)")
    ax.set_ylabel("Method")
    plt.xticks(rotation=18, ha="right")
    plt.yticks(rotation=0)

    out_base = out_dir / "fig2_m1_heatmap"
    fig.savefig(f"{out_base}.png")
    fig.savefig(f"{out_base}.pdf")
    plt.close(fig)
    print(f"[OK] Saved {out_base}.png/.pdf")


def plot_friedman_cd_diagram(df: pd.DataFrame, out_dir: Path) -> None:
    """Compute Friedman-Nemenyi test on M1 and draw crisp Critical Difference diagram."""
    pivot = df.pivot_table(
        index=["dataset", "seed"], columns="method", values="M1", aggfunc="mean"
    ).dropna()
    methods = [m for m in METHOD_ORDER if m in pivot.columns]
    pivot = pivot[methods]

    n_blocks, k = pivot.shape
    if n_blocks < 2 or k < 3:
        print(f"[SKIP] Need >=2 blocks and >=3 methods for Friedman test (got N={n_blocks}, k={k}).")
        return

    stat, p_val = stats.friedmanchisquare(*[pivot[m].values for m in methods])
    ranks = pivot.rank(axis=1, ascending=False)
    avg_ranks = ranks.mean(axis=0).sort_values(ascending=True)
    avg_ranks_disp = avg_ranks.rename(index=disp)

    q_alpha = NEMENYI_Q_005.get(k, 2.569)
    cd = q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_blocks))

    report = (
        f"Friedman Test on M1 (N={n_blocks} dataset-seed blocks, k={k} methods)\n"
        f"Chi2 = {stat:.4f}, p-value = {p_val:.6f}\n"
        f"Nemenyi Critical Difference (alpha=0.05): CD = {cd:.4f}\n"
        f"Average Ranks (lower is better):\n{avg_ranks_disp.to_string()}\n"
    )
    (out_dir / "stats_friedman.txt").write_text(report, encoding="utf-8")
    print(f"[OK] Friedman Chi2={stat:.3f}, p={p_val:.6f}, CD={cd:.4f}")

    p_label = r"$p < 10^{-5}$" if p_val < 1e-5 else f"$p = {p_val:.4f}$"

    fig, ax = plt.subplots(figsize=(6.4, 2.35))
    ax.set_xlim(0.45, k + 0.55)
    ax.set_ylim(0.10, 1.06)
    ax.invert_xaxis()
    ax.axis("off")

    axis_y = 0.72
    ax.plot([1, k], [axis_y, axis_y], color="#111111", linewidth=1.2)
    for r in range(1, k + 1):
        ax.plot([r, r], [axis_y - 0.035, axis_y + 0.035], color="#111111", linewidth=1.0)
        ax.text(r, axis_y + 0.06, str(r), ha="center", va="bottom", fontsize=9.5)

    cd_start = k
    cd_end = max(1.0, k - cd)
    ax.plot([cd_start, cd_end], [0.92, 0.92], color="#111111", linewidth=2.0)
    ax.plot([cd_start, cd_start], [0.885, 0.955], color="#111111", linewidth=1.4)
    ax.plot([cd_end, cd_end], [0.885, 0.955], color="#111111", linewidth=1.4)
    ax.text((cd_start + cd_end) / 2, 0.96, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9.0)
    ax.text(1.0, 0.96, f"Friedman {p_label}, $N={n_blocks}$", ha="right", va="bottom", fontsize=8.8, color="#333333")

    sorted_methods = list(avg_ranks.index)
    half = math.ceil(k / 2)
    for idx, m in enumerate(sorted_methods):
        r = float(avg_ranks[m])
        if idx < half:
            y_text = 0.44 - 0.17 * idx
            ax.plot([r, r, 0.88], [axis_y, y_text, y_text], color=PALETTE.get(m, "black"), lw=1.35)
            ax.text(
                0.84,
                y_text,
                f"{disp(m)} ({r:.2f})",
                ha="left",
                va="center",
                fontsize=9.5,
                fontweight="bold" if m == "CEP_Pool" else "normal",
            )
        else:
            j = idx - half
            y_text = 0.44 - 0.17 * j
            ax.plot([r, r, k + 0.12], [axis_y, y_text, y_text], color=PALETTE.get(m, "black"), lw=1.35)
            ax.text(
                k + 0.16,
                y_text,
                f"{disp(m)} ({r:.2f})",
                ha="right",
                va="center",
                fontsize=9.5,
                fontweight="bold" if m == "CEP_Pool" else "normal",
            )

    clique_y = axis_y - 0.09
    drawn_cliques: list[tuple[int, int]] = []
    for i in range(k):
        j = i
        while j + 1 < k and (float(avg_ranks.iloc[j + 1]) - float(avg_ranks.iloc[i])) < cd:
            j += 1
        if j > i:
            if not any(ci <= i and cj >= j for ci, cj in drawn_cliques):
                drawn_cliques.append((i, j))
                ax.plot(
                    [float(avg_ranks.iloc[i]), float(avg_ranks.iloc[j])],
                    [clique_y, clique_y],
                    color="#111111",
                    linewidth=3.0,
                )
                clique_y -= 0.065

    out_base = out_dir / "fig3_cd_diagram"
    fig.savefig(f"{out_base}.png")
    fig.savefig(f"{out_base}.pdf")
    plt.close(fig)
    print(f"[OK] Saved {out_base}.png/.pdf")


def plot_ablation_and_delay(results_dir: Path, out_dir: Path) -> None:
    """Plot clean ablation (clamped >=0 error bars, 1 shared legend) and delay robustness."""
    ab_path = results_dir / "ablation_summary.csv"
    if ab_path.exists():
        df_ab = pd.read_csv(ab_path)
        variants = [
            v
            for v in ["CEP_Full", "CEP_NoGate", "CEP_NoLocal", "CEP_NoGlobal", "CEP_NoElim"]
            if v in df_ab["method"].unique()
        ]
        ds_list = [d for d in ["Sine_Multi", "SEA_Abr"] if d in df_ab["dataset"].unique()]
        ds_colors = {"Sine_Multi": "#3B6998", "SEA_Abr": "#E08E45"}

        fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.0))
        panels = [
            ("post_drift_acc", "Post-Drift Accuracy", "(a) Post-Drift Accuracy", (0.0, 1.05)),
            ("pool_reuses", "Pool Reuses", "(b) Pool Reuses", None),
            ("pool_size", "Archived Models", "(c) Final Pool Size", None),
        ]
        x = np.arange(len(variants))
        w = 0.36

        for ax, (col, ylabel, title, ylim) in zip(axes, panels):
            _style_open_axes(ax)
            for d_idx, ds in enumerate(ds_list):
                means, low_errs, high_errs = [], [], []
                for v in variants:
                    vals = df_ab[(df_ab["dataset"] == ds) & (df_ab["method"] == v)][col].values
                    mu = float(np.mean(vals)) if len(vals) else 0.0
                    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    means.append(mu)
                    # Clamp lower error bar strictly at 0 so archived models / reuses never go negative!
                    low_errs.append(min(sd, mu))
                    high_errs.append(sd)
                offset = (d_idx - 0.5) * w if len(ds_list) == 2 else 0.0
                ax.bar(
                    x + offset,
                    means,
                    width=w,
                    yerr=[low_errs, high_errs],
                    capsize=2.5,
                    error_kw={"elinewidth": 1.1, "ecolor": "#333333"},
                    color=ds_colors.get(ds, "#4C72B0"),
                    edgecolor="white",
                    linewidth=0.5,
                    label=ds,
                )
            ax.set_title(title, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=9.5)
            ax.set_xticks(x)
            ax.set_xticklabels([disp(v) for v in variants], rotation=16, ha="right", fontsize=8.5)
            if ylim is not None:
                ax.set_ylim(*ylim)
            else:
                ax.set_ylim(bottom=0.0)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.05),
            ncol=len(ds_list),
            frameon=False,
            fontsize=9.5,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        out_base = out_dir / "fig4_ablation"
        fig.savefig(f"{out_base}.png")
        fig.savefig(f"{out_base}.pdf")
        plt.close(fig)
        print(f"[OK] Saved {out_base}.png/.pdf")

    d1_path = results_dir / "don1_delay_rbf.csv"
    adv_path = results_dir / "stage3_trap_virtual_nonrec.csv"
    if d1_path.exists() and adv_path.exists():
        df_rbf = pd.read_csv(d1_path)
        df_adv = pd.read_csv(adv_path)
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.15))
        for ax in axes:
            _style_open_axes(ax)
            ax.tick_params(labelsize=8.6)

        # Panel (a): RBF_Reocc Recurring Post-Drift Acc vs Delay d in {0, 50, 200, 500}
        delay_order = [0, 50, 200, 500]
        xd = np.arange(len(delay_order))
        rbf_methods = [
            ("Oracle", "Oracle", "#222222", ":", "D", 1.5),
            ("SGP", "SGP (Verified)", "#C44E52", "-", "o", 2.3),
            ("SGP-ADWIN", "SGP-ADWIN", "#1F4E78", "-", "^", 1.8),
            ("ECPF", "ECPF (2019)", "#55A868", "--", "s", 1.5),
            ("RCD", "RCD (2013)", "#6A4C93", "-.", "P", 1.5),
            ("DDM", "DDM", "#DD8452", ":", "v", 1.4),
            ("CentroidPool", "CentroidPool", "#8C564B", ":", "x", 1.3),
        ]
        for key, lbl, col, ls, mk, lw in rbf_methods:
            grp = df_rbf[df_rbf["method"] == key].groupby("delay")["rec_post_acc"].agg(["mean", "std"]).reindex(delay_order)
            if grp["mean"].isna().all():
                continue
            y_mu = grp["mean"].values
            y_sd = grp["std"].fillna(0.0).values
            axes[0].errorbar(
                xd,
                y_mu,
                yerr=y_sd,
                marker=mk,
                markersize=4.5,
                ls=ls,
                lw=lw,
                capsize=2.2,
                elinewidth=0.9,
                label=lbl,
                color=col,
                alpha=0.95,
            )
        axes[0].set_title(r"(a) RBF_Reocc: Recurring Recovery", fontsize=10.2)
        axes[0].set_xlabel("Label Delay $d$ (samples)", fontsize=9.4)
        axes[0].set_ylabel("Rec. Post-Drift Acc", fontsize=9.4)
        axes[0].set_xticks(xd)
        axes[0].set_xticklabels([str(d) for d in delay_order], fontsize=8.8)
        axes[0].set_ylim(0.14, 0.96)
        axes[0].legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=7.2, ncol=2, handlelength=1.2, columnspacing=0.55, labelspacing=0.18)

        # Panel (b): Adversarial Traps (RBF_Trap Full, RBF_Trap_Partial at d=200 & d=500) with +-std
        trap_groups = [
            ("Full\n(d=200)", "RBF_Trap", 200, "trap_1000_acc"),
            ("Partial\n(d=200)", "RBF_Trap_Partial", 200, "trap_1000_acc"),
            ("Full\n(d=500)", "RBF_Trap", 500, "trap_1000_acc"),
            ("Partial\n(d=500)", "RBF_Trap_Partial", 500, "trap_1000_acc"),
        ]
        trap_bars = [
            ("DDM", "DDM", "#DD8452"),
            ("RCD", "RCD", "#6A4C93"),
            ("ECPF", "ECPF", "#55A868"),
            ("SGP-NoVerify", "NoVerify", "#999999"),
            ("SGP", "SGP", "#C44E52"),
        ]
        xb = np.arange(len(trap_groups))
        wb = 0.16
        offs = (np.arange(len(trap_bars)) - (len(trap_bars) - 1) / 2.0) * wb
        for i, (mkey, mlbl, mcol) in enumerate(trap_bars):
            mus, sds = [], []
            for _, dname, dval, col in trap_groups:
                vals = df_adv[(df_adv["dataset"] == dname) & (df_adv["delay"] == dval) & (df_adv["method"] == mkey)][col].dropna().values
                mus.append(float(np.mean(vals)) if len(vals) else 0.0)
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            axes[1].bar(
                xb + offs[i],
                mus,
                width=wb,
                yerr=sds,
                capsize=1.8,
                error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
                label=mlbl,
                color=mcol,
                edgecolor="white",
                lw=0.4,
            )
        axes[1].set_xticks(xb)
        axes[1].set_xticklabels([g[0] for g in trap_groups], fontsize=8.4)
        axes[1].set_ylabel("Trap Acc [9k, 10k)", fontsize=9.4)
        axes[1].set_ylim(0.0, 0.98)
        axes[1].set_title("(b) Adversarial Traps Escape", fontsize=10.2)
        axes[1].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=7.2, ncol=3, columnspacing=0.55, handlelength=1.1, labelspacing=0.18)

        # Panel (c): Boundary & Eviction Controls at d=200
        ctrl_ds = [
            ("Sine_Reocc", "Sine\n(Real)", "SGP"),
            ("RBF_Virtual", "RBF_Virt\n(Virtual)", "SGP"),
            ("Agrawal_NonRec", "Agrawal\n(NonRec)", "SGP"),
            ("RBF_Trap_Evicted", "RBF_Evict\n(SGP-K2)", "SGP-K2"),
        ]
        xc = np.arange(len(ctrl_ds))
        wc = 0.24
        ddm_vals = [float(df_adv[(df_adv["dataset"] == dkey) & (df_adv["delay"] == 200) & (df_adv["method"] == "DDM")]["accuracy"].mean()) for dkey, _, _ in ctrl_ds]
        sgp_vals = [float(df_adv[(df_adv["dataset"] == dkey) & (df_adv["delay"] == 200) & (df_adv["method"] == sm)]["accuracy"].mean()) for dkey, _, sm in ctrl_ds]
        cp_vals = []
        for dkey, _, _ in ctrl_ds:
            sub_cp = df_adv[(df_adv["dataset"] == dkey) & (df_adv["delay"] == 200) & (df_adv["method"] == "CentroidPool")]["accuracy"]
            cp_vals.append(float(sub_cp.mean()) if not sub_cp.empty else float("nan"))
        axes[2].bar(xc - wc, ddm_vals, width=wc, label="DDM", color="#DD8452", edgecolor="white", lw=0.4)
        axes[2].bar(xc, sgp_vals, width=wc, label="SGP / K2", color="#C44E52", edgecolor="white", lw=0.4)
        cp_x = [xi + wc for xi, v in zip(xc, cp_vals) if not math.isnan(v)]
        cp_y = [v for v in cp_vals if not math.isnan(v)]
        axes[2].bar(cp_x, cp_y, width=wc, label="Centroid", color="#8C564B", edgecolor="white", lw=0.4)
        rcd_sine = float(df_adv[(df_adv["dataset"] == "Sine_Reocc") & (df_adv["delay"] == 200) & (df_adv["method"] == "RCD")]["accuracy"].mean())
        axes[2].scatter([0 + wc], [rcd_sine], color="#6A4C93", marker="P", s=44, zorder=6, label="RCD (Sine)")
        axes[2].set_xticks(xc)
        axes[2].set_xticklabels([lbl for _, lbl, _ in ctrl_ds], fontsize=8.3)
        axes[2].set_ylabel("Overall Acc (d=200)", fontsize=9.4)
        axes[2].set_ylim(0.45, 1.12)
        axes[2].set_title("(c) Boundary & Eviction (d=200)", fontsize=10.2)
        axes[2].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=7.2, ncol=2, handlelength=1.1, columnspacing=0.55)

        fig.tight_layout(pad=0.6, w_pad=1.1)
        out_base = out_dir / "fig5_delay_robustness"
        fig.savefig(f"{out_base}.png")
        fig.savefig(f"{out_base}.pdf")
        plt.close(fig)
        print(f"[OK] Saved {out_base}.png/.pdf")


def plot_real_world_summary(results_dir: Path, out_dir: Path) -> None:
    """Plot clean 3-panel real-world figure directly from don2_detector_agnostic.csv.
    Uses the EXACT same 8 methods across ALL 3 panels (zero dangling legend entries!):
    DDM, DDM+CD80, RCD, ECPF, SGP, ADWIN, ADWIN+CD80, SGP-ADWIN.
    """
    d2_path = results_dir / "don2_detector_agnostic.csv"
    if not d2_path.exists():
        print("[SKIP] No don2_detector_agnostic.csv found for real-world plot.")
        return

    d2 = pd.read_csv(d2_path)
    d0 = d2[d2["delay"] == 0].copy()

    all_methods = ["DDM", "DDM+CD80", "RCD", "ECPF", "SGP", "ADWIN", "ADWIN+CD80", "SGP-ADWIN"]
    pal = {
        "DDM": "#DD8452",
        "DDM+CD80": "#F2B880",
        "RCD": "#6A4C93",
        "ECPF": "#55A868",
        "SGP": "#C44E52",
        "ADWIN": "#4C72B0",
        "ADWIN+CD80": "#9ECAE1",
        "SGP-ADWIN": "#1F4E78",
    }

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.15))
    for ax in axes:
        _style_open_axes(ax)
        ax.tick_params(labelsize=8.6)

    # Panel (a): Ins_Reocc_Bal (d=200) Recurring Recovery (Rec500 & Rec1k)
    r200 = d2[(d2["dataset"] == "Ins_Reocc_Bal") & (d2["delay"] == 200)]
    x0 = np.arange(2)
    w0 = 0.098
    off0 = (np.arange(len(all_methods)) - (len(all_methods) - 1) / 2.0) * w0
    for i, m in enumerate(all_methods):
        row = r200[r200["method"] == m].iloc[0]
        vals = [float(row["rec_post_acc"]), float(row["rec_1000_acc"])]
        axes[0].bar(x0 + off0[i], vals, width=w0, label=m, color=pal[m], edgecolor="white", lw=0.35)
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels(["Rec500\n[53.4k:+500)", "Rec1000\n[53.4k:+1000)"], fontsize=8.4)
    axes[0].set_ylabel("Rec. Post-Drift Acc", fontsize=9.4)
    axes[0].set_title(r"(a) Ins_Reocc ($d=200$): Recovery", fontsize=10.2)
    axes[0].set_ylim(0.0, 0.48)

    # Panel (b): Overall Accuracy across INSECTS (d=0 & d=200)
    acc_groups = [
        ("Ins_Abr_Bal", 0, "Ins_Abr\n(d=0)"),
        ("Ins_Grad_Bal", 0, "Ins_Grad\n(d=0)"),
        ("Ins_Reocc_Bal", 0, "Ins_Reocc\n(d=0)"),
        ("Ins_Reocc_Bal", 200, "Ins_Reocc\n(d=200)"),
    ]
    x1 = np.arange(len(acc_groups))
    w1 = 0.098
    off1 = (np.arange(len(all_methods)) - (len(all_methods) - 1) / 2.0) * w1
    for i, m in enumerate(all_methods):
        vals = [float(d2[(d2["dataset"] == ds_g) & (d2["delay"] == d_g) & (d2["method"] == m)]["accuracy"].iloc[0]) for ds_g, d_g, _ in acc_groups]
        axes[1].bar(x1 + off1[i], vals, width=w1, color=pal[m], edgecolor="white", lw=0.35)
    axes[1].set_xticks(x1)
    axes[1].set_xticklabels([g[2] for g in acc_groups], fontsize=8.2)
    axes[1].set_ylabel("Overall Accuracy", fontsize=9.4)
    axes[1].set_title("(b) INSECTS Accuracy (d=0 & d=200)", fontsize=10.2)
    axes[1].set_ylim(0.45, 0.72)

    # Panel (c): Alarm Stability at d=0 across all 8 methods
    all_ds = ["Ins_Abr_Bal", "Ins_Grad_Bal", "Ins_Reocc_Bal", "Elec2"]
    all_labels = ["Ins_Abr", "Ins_Grad", "Ins_Reocc", "Elec2*"]
    x2 = np.arange(len(all_ds))
    w2 = 0.098
    off2 = (np.arange(len(all_methods)) - (len(all_methods) - 1) / 2.0) * w2
    for i, m in enumerate(all_methods):
        vals = [int(d0[(d0["dataset"] == d) & (d0["method"] == m)]["false_alarms"].iloc[0]) for d in all_ds]
        axes[2].bar(x2 + off2[i], vals, width=w2, color=pal[m], edgecolor="white", lw=0.35)
    axes[2].set_xticks(x2)
    axes[2].set_xticklabels(all_labels, fontsize=8.4)
    axes[2].set_ylabel("False / Spurious Alarms", fontsize=9.4)
    axes[2].set_title(r"(c) Alarm Stability ($d=0$)", fontsize=10.2)
    axes[2].set_ylim(bottom=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=len(all_methods),
        frameon=False,
        fontsize=8.6,
        columnspacing=0.80,
        handlelength=1.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92], pad=0.5, w_pad=1.0)
    out_base = out_dir / "fig6_real_world"
    fig.savefig(f"{out_base}.png")
    fig.savefig(f"{out_base}.pdf")
    plt.close(fig)
    print(f"[OK] Saved {out_base}.png/.pdf")


def plot_level2_analysis(results_dir: Path, out_dir: Path) -> None:
    """Plot compact 3-panel Level 2 figure:
    (a) Accuracy vs. Latency Pareto frontier (including ARF-10 ensemble) + live Kafka throughput callout
    (b) Sensitivity to gene threshold theta_g
    (c) Sensitivity to probe window W_p
    """
    ens_path = results_dir / "ensemble_summary.csv"
    sens_path = results_dir / "sensitivity_summary.csv"
    sum_path = results_dir / "summary.csv"
    if not (ens_path.exists() and sens_path.exists() and sum_path.exists()):
        print("[SKIP] Missing Level 2 CSVs for fig7_level2_analysis.")
        return

    df_sum = pd.read_csv(sum_path)
    df_ens = pd.read_csv(ens_path)
    df_sens = pd.read_csv(sens_path)

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.08))
    for ax in axes:
        _style_open_axes(ax)
        ax.tick_params(labelsize=8.6)

    # --- Panel (a): Post-Drift Accuracy vs Compute Latency Pareto on Sine_Reocc ---
    ax0 = axes[0]
    sr = df_sum[df_sum["dataset"] == "Sine_Reocc"].copy()
    sr["us"] = sr["avg_latency_ms"] * 1000.0
    sr_agg = sr.groupby("method")[["us", "post_drift_acc"]].mean()

    arf_sr = df_ens[df_ens["dataset"] == "Sine_Reocc"]
    arf_us = float(arf_sr["avg_latency_us"].mean())
    arf_post = float(arf_sr["post_drift_acc"].mean())

    pts = [
        ("ADWIN", float(sr_agg.loc["ADWIN", "us"]), float(sr_agg.loc["ADWIN", "post_drift_acc"]), "#4C72B0", "o", (5, -11)),
        ("PageHinkley", float(sr_agg.loc["PageHinkley", "us"]), float(sr_agg.loc["PageHinkley", "post_drift_acc"]), "#55A868", "s", (6, -3)),
        ("DDM", float(sr_agg.loc["DDM", "us"]), float(sr_agg.loc["DDM", "post_drift_acc"]), "#DD8452", "^", (5, -11)),
        ("SGP", float(sr_agg.loc["CEP_Pool", "us"]), float(sr_agg.loc["CEP_Pool", "post_drift_acc"]), "#C44E52", "*", (-11, 8)),
        ("ARF-10", arf_us, arf_post, "#6A4C93", "D", (-20, 8)),
    ]
    for label, x_us, y_acc, col, mk, offset in pts:
        ms = 140 if label == "SGP" else 58
        ax0.scatter(x_us, y_acc, color=col, marker=mk, s=ms, edgecolors="white", linewidths=0.6, zorder=5)
        ax0.annotate(
            label,
            (x_us, y_acc),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold" if label in ("SGP", "ARF-10") else "normal",
            color=col,
        )
    # Dashed horizontal reference showing SGP matches ARF-10 at 7.4x lower latency
    sgp_x = float(sr_agg.loc["CEP_Pool", "us"])
    sgp_y = float(sr_agg.loc["CEP_Pool", "post_drift_acc"])
    ax0.annotate(
        "",
        xy=(sgp_x * 1.15, sgp_y),
        xytext=(arf_us * 0.88, arf_post),
        arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.0, ls="--"),
    )
    ax0.text(
        math.sqrt(sgp_x * arf_us),
        sgp_y - 0.0045,
        f"{arf_us / sgp_x:.1f}x faster",
        ha="center",
        va="top",
        fontsize=8.3,
        style="italic",
        color="#333333",
    )
    ax0.set_xscale("log")
    ax0.set_xlim(1.0, 160)
    ax0.set_ylim(0.805, 0.905)
    ax0.set_xlabel(r"Compute Latency ($\mu$s/sample, log)")
    ax0.set_ylabel("Post-Drift Accuracy")
    ax0.set_title("(a) Pareto Frontier (Sine_Reocc)")

    # --- Panel (b): Sensitivity to theta_g (dual y-axis for Sine_Reocc & Ins_Reocc) ---
    ax1 = axes[1]
    s_th = df_sens[df_sens["sweep"] == "theta_g"]
    th_syn = s_th[s_th["dataset"] == "Sine_Reocc"].groupby("param_val")["M1"].mean().reset_index()
    th_real = s_th[s_th["dataset"] == "Ins_Reocc_Bal"].groupby("param_val")["M1"].mean().reset_index()

    l1 = ax1.plot(th_syn["param_val"], th_syn["M1"], marker="o", lw=1.9, color="#3B6998", label="Sine_Reocc (left)")
    ax1.axvline(0.15, color="#C44E52", ls=":", lw=1.2, alpha=0.85)
    ax1.set_xlabel(r"Gene Threshold $\theta_g$")
    ax1.set_ylabel(r"Sine_Reocc $M_1$", color="#3B6998")
    ax1.tick_params(axis="y", labelcolor="#3B6998")
    ax1.set_ylim(0.55, 0.98)
    ax1.set_xticks([0.06, 0.10, 0.15, 0.20, 0.30])
    ax1.set_title(r"(b) Sensitivity to $\theta_g$ ($W_p=80$)")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    l2 = ax1r.plot(th_real["param_val"], th_real["M1"], marker="s", ls="--", lw=1.7, color="#C44E52", label="Ins_Reocc (right)")
    ax1r.set_ylabel(r"Ins_Reocc $M_1$", color="#C44E52")
    ax1r.tick_params(axis="y", labelcolor="#C44E52")
    ax1r.set_ylim(0.05, 0.11)

    # --- Panel (c): Sensitivity to probe window W_p ---
    ax2 = axes[2]
    s_wp = df_sens[df_sens["sweep"] == "probe_size"]
    wp_syn = s_wp[s_wp["dataset"] == "Sine_Reocc"].groupby("param_val")["M1"].mean().reset_index()
    wp_real = s_wp[s_wp["dataset"] == "Ins_Reocc_Bal"].groupby("param_val")["M1"].mean().reset_index()

    ax2.plot(wp_syn["param_val"], wp_syn["M1"], marker="o", lw=1.9, color="#3B6998", label="Sine_Reocc (left)")
    ax2.axvline(80, color="#C44E52", ls=":", lw=1.2, alpha=0.85)
    ax2.set_xlabel(r"Probe Window $W_p$ (samples)")
    ax2.set_ylabel(r"Sine_Reocc $M_1$", color="#3B6998")
    ax2.tick_params(axis="y", labelcolor="#3B6998")
    ax2.set_ylim(0.55, 0.98)
    ax2.set_xticks([40, 80, 120, 160])
    ax2.set_title(r"(c) Sensitivity to $W_p$ ($\theta_g=0.15$)")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.plot(wp_real["param_val"], wp_real["M1"], marker="s", ls="--", lw=1.7, color="#C44E52", label="Ins_Reocc (right)")
    ax2r.set_ylabel(r"Ins_Reocc $M_1$", color="#C44E52")
    ax2r.tick_params(axis="y", labelcolor="#C44E52")
    ax2r.set_ylim(0.05, 0.11)

    # Shared legend for panels (b)-(c)
    handles = l1 + l2
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.68, 1.08), ncol=2, frameon=False, fontsize=9.0)

    fig.tight_layout(rect=[0, 0, 1, 0.91], pad=0.5, w_pad=1.1)
    out_base = out_dir / "fig7_level2_analysis"
    fig.savefig(f"{out_base}.png")
    fig.savefig(f"{out_base}.pdf")
    plt.close(fig)
    print(f"[OK] Saved {out_base}.png/.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate IEEE tables and figures from results/.")
    parser.add_argument("--results-dir", type=str, default=str(RESULTS_DIR))
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_ieee_style()

    summary_path = results_dir / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}. Run run_benchmark.py or consumer.py first.")

    df = pd.read_csv(summary_path)
    plot_pipeline_diagram(out_dir)
    generate_main_tables(df, out_dir)
    generate_real_tables(results_dir / "real_summary.csv", out_dir)
    plot_error_rate_timelines(results_dir, out_dir)
    plot_m1_heatmap(df, out_dir)
    plot_friedman_cd_diagram(df, out_dir)
    plot_ablation_and_delay(results_dir, out_dir)
    plot_real_world_summary(results_dir, out_dir)
    plot_level2_analysis(results_dir, out_dir)
    print(f"\n[DONE] All tables & figures exported to: {out_dir}")


if __name__ == "__main__":
    main()
