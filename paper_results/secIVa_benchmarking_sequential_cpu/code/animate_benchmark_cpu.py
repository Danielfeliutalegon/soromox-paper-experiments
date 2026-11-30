"""Render the four committed validation cases as a shared 3D animation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from plot_benchmark_cpu import CASES, DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR
from rollout_data import load_rollout
from scipy.interpolate import interp1d

STYLES = {
    "SoRoSim": ("#006BA6", "-"),
    "SoRoMoX": ("#f1552e", "--"),
    "PyElastica": ("#7B2CBF", ":"),
}
TITLES = ("Planar PCS", "Spatial PCS", "Complex GVS", "Tendon-driven GVS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = args.output_dir / "rollout_comparison.gif"
    if output.exists() and not args.force:
        raise FileExistsError(f"{output} exists; pass --force to replace it")

    cases = []
    for case in CASES.values():
        cases.append(
            {
                backend: load_rollout(args.data_dir / filename)
                for backend, filename in (
                    ("SoRoSim", case.sorosim_file),
                    ("SoRoMoX", case.soromox_file),
                    ("PyElastica", case.pyelastica_file),
                )
            }
        )
    # Use the common recorded interval; never extrapolate a backend's motion.
    t0 = max(data["t_ts"][0] for case in cases for data in case.values())
    t1 = min(data["t_ts"][-1] for case in cases for data in case.values())
    if t1 <= t0:
        raise ValueError("Rollouts must share a nonempty time interval")
    fps = 20
    times = np.linspace(t0, t1, max(2, round((t1 - t0) * fps) + 1))

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9}):
        fig = plt.figure(figsize=(10, 8), facecolor="white")
        fig.subplots_adjust(
            left=0.02, right=0.98, bottom=0.08, top=0.86, wspace=0.04, hspace=0.12
        )
        fig.suptitle(
            "Backbone motion across four validation cases",
            y=0.98,
            fontsize=17,
            fontweight="bold",
        )
        timestamp = fig.text(0.5, 0.93, "", ha="center", fontsize=12)
        fig.legend(
            [
                Line2D([], [], color=color, linestyle=style, lw=2.5)
                for color, style in STYLES.values()
            ],
            list(STYLES),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.92),
            ncol=3,
            frameon=False,
        )
        fig.text(
            0.5,
            0.025,
            "Committed NPZ histories · 21 points per rod · world coordinates in metres\n"
            "Time interpolation is for display only; PyElastica spatial PCS and GVS comparisons use calibrated settings.",
            ha="center",
            fontsize=9,
            color="#505050",
        )

        artists = []
        for index, (title, case) in enumerate(zip(TITLES, cases), start=1):
            ax = fig.add_subplot(2, 2, index, projection="3d")
            ax.set_title(title, fontsize=12, fontweight="bold", pad=0)
            # Keep the bending plane visible without moving the camera over time.
            ax.view_init(elev=19, azim=(-70, -60, -60, 30)[index - 1])
            ax.set(
                xlim=(-0.65, 0.65),
                ylim=(-0.65, 0.65),
                zlim=(-0.05, 0.65),
                xlabel="x [m]",
                ylabel="y [m]",
                zlabel="z [m]",
            )
            ax.set_box_aspect((1.3, 1.3, 0.7))
            ax.set_xticks([-0.6, 0, 0.6])
            ax.set_yticks([-0.6, 0, 0.6])
            ax.set_zticks([0, 0.3, 0.6])
            ax.tick_params(labelsize=8, pad=0)
            ax.scatter([0], [0], [0], color="#303030", s=22)
            for backend, data in case.items():
                positions = interp1d(data["t_ts"], data["p_ts"], axis=0)(times)
                color, style = STYLES[backend]
                (line,) = ax.plot([], [], [], color=color, linestyle=style, lw=2.5)
                (tip,) = ax.plot([], [], [], color=color, marker="o", ms=4)
                artists.append((line, tip, positions))

        def update(frame):
            timestamp.set_text(f"t = {times[frame]:.2f} s")
            for line, tip, positions in artists:
                p = positions[frame]
                line.set_data_3d(p.T)
                tip.set_data_3d(p[-1:, :].T)
            return [timestamp] + [
                artist for line, tip, _ in artists for artist in (line, tip)
            ]

        movie = FuncAnimation(
            fig, update, frames=len(times), interval=1000 / fps, blit=False
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        movie.save(output, writer=PillowWriter(fps=fps), dpi=100)
        plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
