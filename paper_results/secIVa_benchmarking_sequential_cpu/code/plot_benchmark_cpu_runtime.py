#!/usr/bin/env python3
"""Plot sequential CPU simulation throughput for all three backends."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent))
from paper_style import PAPER_COLORS, PAPER_STYLE_PATH


def throughput_summary(samples_seconds, simulation_duration_s):
    """Summarize simulated seconds per wall second for a single environment."""
    samples = np.asarray(samples_seconds, dtype=float)
    if (
        samples.ndim != 1
        or samples.size == 0
        or not np.all(np.isfinite(samples) & (samples > 0))
        or not np.isfinite(simulation_duration_s)
        or simulation_duration_s <= 0
    ):
        raise ValueError("Duration and timing samples must be finite and positive.")
    throughput = simulation_duration_s / samples
    return {
        "median": float(np.median(throughput)),
        "min": float(throughput.min()),
        "max": float(throughput.max()),
    }


def plot_benchmark_cpu_runtime(data: dict) -> plt.Figure:
    """Show median throughput with the measured minimum-to-maximum range."""
    cases = data["cases"]
    if not cases:
        raise ValueError("At least one benchmark case is required.")
    summaries = [
        {
            backend: throughput_summary(
                case["measurements"][backend]["samples_seconds"],
                data["simulation_duration_s"],
            )
            for backend in ("sorosim", "pyelastica", "soromox")
        }
        for case in cases
    ]

    plt.style.use(PAPER_STYLE_PATH)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.transparent": True,
            "legend.facecolor": "none",
            "text.usetex": True,
            "svg.fonttype": "path",
        }
    )
    fig, ax = plt.subplots(figsize=(7.8, 3.5), layout="constrained")
    x = np.arange(len(cases))
    width = 0.23
    styles = (
        ("sorosim", "SoRoSim", PAPER_COLORS["pre_opt_1"]),
        ("pyelastica", "PyElastica", PAPER_COLORS["x_t"]),
        ("soromox", "SoRoMoX", PAPER_COLORS["post_opt_1"]),
    )
    for index, (backend, label, color) in enumerate(styles):
        values = np.array([summary[backend]["median"] for summary in summaries])
        ranges = np.array(
            [
                [summary[backend]["min"], summary[backend]["max"]]
                for summary in summaries
            ]
        )
        errors = np.stack((values - ranges[:, 0], ranges[:, 1] - values))
        bars = ax.bar(
            x + (index - 1) * (width + 0.025),
            values,
            width,
            label=label,
            yerr=errors,
            capsize=3,
            error_kw={"linewidth": 0.8},
            color=color,
            edgecolor="white",
            zorder=3,
        )
        ax.bar_label(bars, fmt=r"$%.2f$", padding=4, fontsize=9)

    max_throughput = max(
        summary[backend]["max"] for summary in summaries for backend, _, _ in styles
    )
    ax.set_title(
        f"Median of {data['repetitions']} warm runs; whiskers show the measured range",
        fontsize=9,
        pad=38,
    )

    labels = [
        case["label"].replace(" PCS", "\nPCS").replace(" GVS", "\nGVS")
        for case in cases
    ]
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_ylabel(r"Simulation throughput $\Gamma_\mathrm{sim}$")
    ax.set_ylim(0, max(1.0, max_throughput) * 1.17)
    ax.axhline(1.0, color="0.45", linestyle=":", linewidth=0.9, zorder=2)
    ax.annotate(
        "Real time",
        xy=(0.99, 1.0),
        xycoords=ax.get_yaxis_transform(),
        xytext=(0, 18),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8,
        color="0.35",
    )
    ax.set_xlim(-0.55, len(cases) - 0.45)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=CASE_DIR / "data" / "benchmark_cpu_runtime.json"
    )
    parser.add_argument("--output-dir", type=Path, default=CASE_DIR / "outputs")
    parser.add_argument(
        "--force", action="store_true", help="Replace existing figures."
    )
    args = parser.parse_args()
    outputs = [
        args.output_dir / f"benchmark_cpu_runtime.{ext}"
        for ext in ("pdf", "svg", "png")
    ]
    existing = [path for path in outputs if path.exists()]
    if existing and not args.force:
        parser.error("Outputs already exist; pass --force to replace them.")
    data = json.loads(args.data.read_text())
    fig = plot_benchmark_cpu_runtime(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in outputs:
        fig.savefig(path, bbox_inches="tight", pad_inches=0.04, transparent=True)
        if path.suffix == ".svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines())
                + "\n"
            )
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
