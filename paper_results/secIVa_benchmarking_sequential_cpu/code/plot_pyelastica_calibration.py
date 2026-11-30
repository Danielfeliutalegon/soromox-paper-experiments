"""Compare PyElastica agreement before and after GVS calibration."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    section = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=section / "data/pyelastica_calibration.json"
    )
    parser.add_argument("--output-dir", type=Path, default=section / "outputs")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    metrics = ("train_rmse_m", "holdout_rmse_m", "full_rmse_m")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
        fig.subplots_adjust(left=0.09, right=0.98, top=0.80, bottom=0.22, wspace=0.25)
        for ax, (case, title) in zip(
            axes,
            [
                ("complex_gvs", "Complex GVS"),
                ("tendon_driven_gvs", "Tendon-driven GVS"),
            ],
        ):
            data = report["cases"][case]
            for offset, key, label, color in [
                (-0.19, "baseline", "Original settings", "#006BA6"),
                (0.19, "metrics", "Calibrated settings", "#f1552e"),
            ]:
                values = [1000 * data[key][metric] for metric in metrics]
                bars = ax.bar(
                    np.arange(3) + offset, values, width=0.36, label=label, color=color
                )
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
            ax.set_title(title, fontweight="bold")
            ax.set_xticks(
                np.arange(3),
                ["Fit window\n0–2 s", "Later window\n2–3 s", "Full rollout\n0–3 s"],
            )
            ax.set_ylim(0, 65)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Backbone position RMSE [mm]")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, 0.92),
        )
        fig.suptitle(
            "PyElastica agreement with SoRoSim and SoRoMoX",
            fontsize=15,
            fontweight="bold",
            y=0.99,
        )
        fig.text(
            0.5,
            0.045,
            "Equal weights for both references and all 21 backbone points.\nSettings selected using 0–2 s only; geometry, materials, gravity and tendon tensions fixed.",
            ha="center",
            fontsize=9,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            path = args.output_dir / f"pyelastica_calibration.{suffix}"
            fig.savefig(path, dpi=180)
            print(f"Saved {path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
