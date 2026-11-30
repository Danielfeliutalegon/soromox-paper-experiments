"""Calibrate comparison damping and resolution, keeping physical inputs fixed."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar

from rollout_data import DATA_DIR, load_rollout, sample_pyelastica_positions

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE / "pyelastica"))
from simulate_spatial import simulate
from simulate_tendon_driven import BaseArmEnvElastica

BASELINES = {
    "spatial_pcs": {"num_elements": 12, "damping_nu": 0.048},
    "complex_gvs": {"num_elements": 12, "damping_nu": 0.048},
    "tendon_driven_gvs": {"num_elements": 100, "damping_nu": 0.0048},
}
ELEMENT_COUNTS = {
    "spatial_pcs": (6, 8, 9, 10, 11, 12, 13, 14, 16, 24, 48, 72, 96),
    "complex_gvs": (24, 48, 72, 96),
    "tendon_driven_gvs": (24, 48, 72, 96),
}
TIMES = np.linspace(0, 3, 601)
TRAIN = TIMES <= 2


def resample(t_ts, p_ts):
    """Allow endpoint roundoff, but refuse incomplete trajectories."""
    if abs(t_ts[0]) > 1e-10 or abs(t_ts[-1] - 3) > 1e-10:
        raise ValueError("Calibration requires the complete 0–3 s history")
    return interp1d(t_ts, p_ts, axis=0)(np.clip(TIMES, t_ts[0], t_ts[-1]))


def score(positions, references):
    """Euclidean backbone RMSE with equal weights for both reference backends."""
    squared_error = np.mean(
        [np.sum((positions - reference) ** 2, axis=-1) for reference in references],
        axis=0,
    )
    return {
        "train_rmse_m": float(np.sqrt(np.mean(squared_error[TRAIN]))),
        "holdout_rmse_m": float(np.sqrt(np.mean(squared_error[~TRAIN]))),
        "full_rmse_m": float(np.sqrt(np.mean(squared_error))),
    }


def rollout(case, num_elements, damping_nu, *, solver_dt=1e-4):
    stride = round(0.005 / solver_dt)
    if case in ("spatial_pcs", "complex_gvs"):
        data = simulate(
            n_elems=num_elements,
            damping_nu=damping_nu,
            final_time=3,
            dt=solver_dt,
            step_skip=stride,
        )
    elif case == "tendon_driven_gvs":
        arm = BaseArmEnvElastica(
            num_elems=num_elements,
            damping_nu=damping_nu,
            sim_duration=3,
            dt=solver_dt,
            step_skip=stride,
            COLLECT_DATA_FOR_PROCESSING=True,
        )
        arm.reset()
        arm.simulate([1, 1])
        data = arm.arm_post_processing
    else:
        raise ValueError(f"Unknown calibration case: {case}")
    _, positions = sample_pyelastica_positions(data["position"], 0.6, 21)
    if not np.isfinite(positions).all():
        raise ValueError("Calibration simulation produced nonfinite positions")
    return resample(data["time"], positions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--output", type=Path, default=DATA_DIR.parent / "pyelastica_calibration.json"
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--case", choices=["all", *BASELINES], default="all")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        raise FileExistsError(f"{args.output} exists; pass --force to replace it")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=CODE, text=True
    ).strip()
    report = {
        "source_revision": revision,
        "package_versions": {
            name: version(name) for name in ("numpy", "scipy", "pyelastica", "coomm")
        },
        "method": "bounded scalar minimization of log damping for each discrete element count",
        "element_counts": {
            case: list(counts) for case, counts in ELEMENT_COUNTS.items()
        },
        "damping_bounds": [0.005, 0.1],
        "log_damping_tolerance": 0.002,
        "objective": "equal-backend mean squared Euclidean position error across 21 backbone points",
        "training_interval_seconds": [0, 2],
        "holdout_interval_seconds": [2, 3],
        "holdout_start_exclusive": True,
        "evaluation_interval_seconds": 0.005,
        "solver_dt": 1e-4,
        "fixed_parameters": {
            "length_m": 0.6,
            "radius_m": 0.03,
            "density_kg_m3": 1000,
            "young_modulus_pa": 1e6,
            "poisson_ratio": 0.5,
            "tendon_tensions_newtons": [1, 1],
            "tendon_offset_m": 0.02,
            "complex_gravity_m_s2": [-9.81, -9.81, 0],
            "spatial_gravity_m_s2": [-9.81, -9.81, 0],
            "tendon_gravity_m_s2": [0, 0, -9.81],
        },
        "interpretation": "Effective damping calibration against these reference trajectories; the later time window checks temporal extrapolation within the same load cases.",
        "cases": {},
    }
    # A targeted rerun retains other cases and their original generator revisions.
    if args.case != "all" and args.output.exists():
        previous = json.loads(args.output.read_text())
        report["cases"] = {
            case: {
                **settings,
                "source_revision": settings.get(
                    "source_revision", previous["source_revision"]
                ),
            }
            for case, settings in previous["cases"].items()
        }
    for case, baseline_parameters in BASELINES.items():
        if args.case != "all" and args.case != case:
            continue
        references, source_hashes = [], {}
        for backend in ("soromox", "sorosim"):
            path = args.data_dir / f"{case}_{backend}.npz"
            data = load_rollout(path)
            np.testing.assert_allclose(
                data["s_ps"], np.linspace(0, 0.6, 21), atol=1e-12
            )
            references.append(resample(data["t_ts"], data["p_ts"]))
            source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        baseline = score(rollout(case, **baseline_parameters), references)
        evaluations = []
        for num_elements in ELEMENT_COUNTS[case]:

            def objective(log_damping):
                parameters = {
                    "num_elements": num_elements,
                    "damping_nu": float(np.exp(log_damping)),
                }
                metrics = score(rollout(case, **parameters), references)
                evaluations.append({**parameters, **metrics})
                print(case, evaluations[-1], flush=True)
                return metrics["train_rmse_m"]

            fit = minimize_scalar(
                objective,
                bounds=np.log([0.005, 0.1]),
                method="bounded",
                options={"xatol": 0.002, "maxiter": 20},
            )
            if not fit.success:
                raise RuntimeError(f"Damping search failed for {case}: {fit.message}")
        # Selection uses training data only. The holdout is checked afterwards.
        best = min(evaluations, key=lambda item: item["train_rmse_m"])
        selected = {name: best[name] for name in ("num_elements", "damping_nu")}
        if best["holdout_rmse_m"] >= baseline["holdout_rmse_m"]:
            raise RuntimeError(f"Selected {case} settings do not improve the holdout")
        half_step = score(rollout(case, **selected, solver_dt=5e-5), references)
        report["cases"][case] = {
            "source_revision": revision,
            "reference_sha256": source_hashes,
            "baseline_parameters": baseline_parameters,
            "baseline": baseline,
            "selected": selected,
            "metrics": {name: best[name] for name in baseline},
            "half_step_metrics": half_step,
            "evaluations": evaluations,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
