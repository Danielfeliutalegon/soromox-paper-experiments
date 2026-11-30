"""Show the calibrated PyElastica agreement with both reference backends."""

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
    cases = [
        ("spatial_pcs", "Spatial PCS"),
        ("complex_gvs", "Complex GVS"),
        ("tendon_driven_gvs", "Tendon-driven GVS"),
    ]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        fig.subplots_adjust(left=0.09, right=0.98, top=0.79, bottom=0.25)
        for offset, metric, label, color in [
            (-0.25, "train_rmse_m", "Fit window: 0–2 s", "#006BA6"),
            (0, "holdout_rmse_m", "Later window: 2–3 s", "#f1552e"),
            (0.25, "full_rmse_m", "Full rollout: 0–3 s", "#2A9D8F"),
        ]:
            values = [
                1000 * report["cases"][case]["metrics"][metric] for case, _ in cases
            ]
            bars = ax.bar(
                np.arange(3) + offset, values, width=0.23, label=label, color=color
            )
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        labels = []
        for case, title in cases:
            settings = report["cases"][case]["selected"]
            labels.append(
                f"{title}\n{settings['num_elements']} elements, damping {settings['damping_nu']:.5f}"
            )
        ax.set_xticks(np.arange(3), labels)
        ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1], 17))
        ax.set_ylabel("Backbone position RMSE [mm]")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        fig.legend(
            loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.91)
        )
        fig.suptitle(
            "Calibrated PyElastica agreement with SoRoSim and SoRoMoX",
            fontsize=14,
            fontweight="bold",
            y=0.99,
        )
        fig.text(
            0.5,
            0.055,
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
