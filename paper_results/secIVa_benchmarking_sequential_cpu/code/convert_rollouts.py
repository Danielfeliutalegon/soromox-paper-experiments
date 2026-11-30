"""Convert structured SoRoSim MAT exports into NPZ."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rollout_data import CASES, DATA_DIR, save_rollout
from scipy.io import loadmat


def convert_mat(source: Path, output_dir: Path, *, force=False):
    data = loadmat(source)
    info = json.loads(str(np.asarray(data["metadata_json"]).item()))
    if info["backend"] != "sorosim" or info["case"] not in CASES:
        raise ValueError("Expected a supported SoRoSim validation case")
    return save_rollout(
        output_dir / f"{info['case']}_sorosim.npz",
        t_ts=data["t_ts"].reshape(-1),
        s_ps=data["s_ps"].reshape(-1),
        p_ts=data["p_ts"],
        q_ts=data["q_ts"],
        metadata=info,
        force=force,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Structured SoRoSim MAT file")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(convert_mat(args.source, args.output_dir, force=args.force))


if __name__ == "__main__":
    main()
