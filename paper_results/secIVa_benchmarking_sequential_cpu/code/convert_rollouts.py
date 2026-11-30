"""Convert SoRoSim MAT exports or the original PR spreadsheets into NPZ."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from rollout_data import CASES, DATA_DIR, load_rollout, metadata, save_rollout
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


def convert_legacy(source: Path, output_dir: Path, *, force=False):
    """Preserve the original numeric values without temporal resampling."""
    import pandas as pd

    results = []
    for positions_file in sorted((source / "Multiple_Positions").glob("*.xlsx")):
        stem = positions_file.stem.removeprefix("Positions_21_")
        case, backend = stem.rsplit("_", 1)
        backend = backend.lower()
        canonical_case = {
            "planar": "planar_pcs",
            "spatial": "spatial_pcs",
            "tendon_driven": "tendon_driven_gvs",
        }.get(case, case)
        if canonical_case not in CASES:
            raise ValueError(f"Unknown case: {case}")
        table = pd.read_excel(positions_file)
        s_ps = np.array([float(c[2:-1]) for c in table.columns if c.startswith("x_")])
        p_ts = np.stack(
            [table[[f"{axis}_{s:.2f}m" for s in s_ps]].to_numpy() for axis in "xyz"],
            axis=-1,
        )
        t_ts = table["time"].to_numpy()
        sources = [positions_file]
        q_ts = None
        q_file = source / "Vector_q" / f"Vector_q_{stem}.xlsx"
        if q_file.exists():
            q_table = pd.read_excel(q_file)
            np.testing.assert_allclose(q_table["time"], t_ts, rtol=0, atol=1e-12)
            q_ts = q_table.iloc[:, 1:].to_numpy()
            sources.append(q_file)
        info = metadata(
            canonical_case,
            backend,
            origin="converted from PR #5 committed arrays; not regenerated",
            source_revision="306dcf1128867af164d83937fdc6c562bbfb742d",
            package_versions={},
            solver_settings="not recorded in source files",
        )
        if (
            canonical_case == "planar_pcs"
            and backend == "sorosim"
            and q_ts is not None
            and q_ts.shape[1] != 6
        ):
            info["validation_notes"] = [
                f"Source q_ts has {q_ts.shape[1]} coordinates; the stored planar model has 6. Source coordinates are preserved but unverified against that model."
            ]
        tip_stem = f"end_effector_position_{stem}"
        tip_dir = source / "End_Effector_Position"
        candidates = list(tip_dir.glob(f"{tip_stem}.*"))
        # Original capitalization is inconsistent even within the PyElastica files.
        if not candidates:
            candidates = [
                p for p in tip_dir.iterdir() if p.stem.lower() == tip_stem.lower()
            ]
        if len(candidates) != 1:
            raise ValueError(f"Expected one tip file for {stem}, got {candidates}")
        tip_file = candidates[0]
        if tip_file.suffix == ".mat":
            tip_data = loadmat(tip_file)
            tip_t = tip_data["t"].reshape(-1)
            tip_p = tip_data["Pos_EE_all"].T
        else:
            tip_table = (
                pd.read_csv(tip_file)
                if tip_file.suffix == ".csv"
                else pd.read_excel(tip_file)
            )
            tip_t = tip_table.iloc[:, 0].to_numpy()
            tip_p = np.stack(
                [
                    tip_table[c].to_numpy() if c in tip_table else np.zeros_like(tip_t)
                    for c in "xyz"
                ],
                axis=-1,
            )
        sources.append(tip_file)
        # Compare at existing samples only; never interpolate or discard source data.
        indices = np.searchsorted(t_ts, tip_t)
        indices = np.minimum(indices, len(t_ts) - 1)
        previous = np.maximum(indices - 1, 0)
        indices = np.where(
            abs(t_ts[previous] - tip_t) < abs(t_ts[indices] - tip_t), previous, indices
        )
        same_times = np.allclose(t_ts[indices], tip_t, atol=1e-10, rtol=0)
        discrepancy = (
            float(np.max(np.abs(p_ts[indices, -1] - tip_p))) if same_times else None
        )
        info["legacy_tip_comparison"] = {
            "sample_times_match": bool(same_times),
            "max_abs_position_difference_m": discrepancy,
        }
        info["source_files"] = {
            str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        }
        target = output_dir / f"{canonical_case}_{backend}.npz"
        save_rollout(
            target,
            t_ts=t_ts,
            s_ps=s_ps,
            p_ts=p_ts,
            q_ts=q_ts,
            metadata=info,
            force=force,
        )
        # Preserve the independent tip export, including its original grid. Some
        # committed files disagree with the corresponding backbone trajectory.
        with np.load(target, allow_pickle=False) as archive:
            arrays = dict(archive)
        arrays.update(legacy_tip_t_ts=tip_t, legacy_tip_p_ts=tip_p)
        np.savez_compressed(target, **arrays)
        converted = load_rollout(target)
        np.testing.assert_array_equal(converted["p_ts"], p_ts)
        np.testing.assert_array_equal(converted["t_ts"], t_ts)
        if q_ts is not None:
            np.testing.assert_array_equal(converted["q_ts"], q_ts)
        print(
            f"{target.name}: {p_ts.shape}; legacy tip difference {discrepancy}",
            flush=True,
        )
        results.append(target)
    if not results:
        raise ValueError(f"No legacy position files found under {source}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Structured MAT file, or legacy data directory"
    )
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Convert the spreadsheets committed in PR #5",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.legacy:
        convert_legacy(args.source, args.output_dir, force=args.force)
    else:
        print(convert_mat(args.source, args.output_dir, force=args.force))


if __name__ == "__main__":
    main()
