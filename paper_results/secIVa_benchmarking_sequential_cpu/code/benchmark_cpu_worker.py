"""Measure one Python backend/case in a fresh process pinned by the driver."""

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from rollout_data import (
    metadata,
    sample_pyelastica_positions,
    save_rollout,
    soromox_installation,
)

CODE = Path(__file__).resolve().parent


def check_affinity(cpu):
    affinities = {
        tuple(sorted(os.sched_getaffinity(int(task.name))))
        for task in Path("/proc/self/task").iterdir()
        if task.exists()
    }
    if affinities != {(cpu,)}:
        raise RuntimeError(f"Threads escaped CPU {cpu}: {affinities}")
    return sorted(affinities.pop())


def run(args):
    wall, cpu = [], []
    repeat_difference = 0.0
    calibration = json.loads(
        (CODE.parent / "data/pyelastica_calibration.json").read_text()
    )
    settings = {"num_elements": 12, "damping_nu": 0.048}
    if args.case in calibration["cases"]:
        settings = calibration["cases"][args.case]["selected"]
    if args.backend == "soromox":
        import jax
        import jax.numpy as jnp
        from diffrax import Tsit5
        from soromox.systems import SystemState
        from soromox_rollout import sample_positions

        sys.path.insert(0, str(CODE / "soromox"))
        robot = importlib.import_module(f"simulate_{args.case}").build_robot()
        if jax.default_backend() != "cpu" or robot.backend != "jax":
            raise RuntimeError("CPU benchmarks require the explicit JAX backend on CPU")
        q0 = jnp.zeros(robot.num_internal_dofs)
        state = SystemState(t=0.0, y=jnp.concatenate((q0, q0)))
        control = (
            jnp.ones(2) if args.case == "tendon_driven_gvs" else jnp.zeros_like(q0)
        )
        jax.block_until_ready(state.y)
        settings = {
            "num_internal_dofs": robot.num_internal_dofs,
            "solver": "Tsit5",
            "execution_backend": robot.backend,
            "jax_platform": jax.default_backend(),
            "soromox_installation": soromox_installation(),
        }
        for index in range(args.repeats + 1):
            check_affinity(args.cpu)
            c0, w0 = time.process_time(), time.perf_counter()
            trajectory = robot.rollout_to(
                initial_state=state,
                u=control,
                t1=args.duration,
                solver_dt=args.solver_dt,
                save_dt=args.save_dt,
                solver=Tsit5(),
                max_steps=None,
            )
            jax.block_until_ready(trajectory.y)
            wall.append(time.perf_counter() - w0)
            cpu.append(time.process_time() - c0)
            values = np.asarray(trajectory.y)
            if index == 0:
                first = values.copy()
            repeat_difference = max(
                repeat_difference, float(np.max(np.abs(values - first)))
            )
            print(f"{args.case} {args.backend} {index}: {wall[-1]:.6f} s", flush=True)
        q_ts, _ = jnp.split(trajectory.y, 2, axis=1)
        s_ps = jnp.linspace(0, 0.6, 21)
        p_ts = sample_positions(robot, q_ts, s_ps, planar=args.case == "planar_pcs")
        t_ts = trajectory.t
    else:
        sys.path.insert(0, str(CODE / "pyelastica"))
        from simulate_planar import simulate as planar
        from simulate_spatial import simulate as spatial
        from simulate_tendon_driven import BaseArmEnvElastica

        for index in range(args.repeats + 1):
            check_affinity(args.cpu)
            if args.case == "tendon_driven_gvs":
                arm = BaseArmEnvElastica(
                    sim_duration=args.duration,
                    dt=args.solver_dt,
                    step_skip=round(args.save_dt / args.solver_dt),
                    num_elems=settings["num_elements"],
                    damping_nu=settings["damping_nu"],
                    COLLECT_DATA_FOR_PROCESSING=True,
                )
                arm.reset()
                arm.simulate([1.0, 1.0])
                data = arm.arm_post_processing
                wall.append(arm.integration_wall_seconds)
                cpu.append(arm.integration_cpu_seconds)
            else:
                simulate = planar if args.case == "planar_pcs" else spatial
                data = simulate(
                    final_time=args.duration,
                    dt=args.solver_dt,
                    step_skip=round(args.save_dt / args.solver_dt),
                    n_elems=settings["num_elements"],
                    damping_nu=settings["damping_nu"],
                )
                wall.append(data["integration_wall_seconds"])
                cpu.append(data["integration_cpu_seconds"])
            values = np.asarray(data["position"])
            if index == 0:
                first = values.copy()
            repeat_difference = max(
                repeat_difference, float(np.max(np.abs(values - first)))
            )
            print(f"{args.case} {args.backend} {index}: {wall[-1]:.6f} s", flush=True)
        t_ts = data["time"]
        s_ps, p_ts = sample_pyelastica_positions(data["position"], 0.6, 21)
        q_ts = None
        settings = {**settings, "solver": "PositionVerlet"}
    affinity = check_affinity(args.cpu)
    target = args.output_dir / f"{args.case}_{args.backend}.npz"
    info = metadata(
        args.case,
        args.backend,
        duration=args.duration,
        solver_dt=args.solver_dt,
        save_dt=args.save_dt,
        **settings,
    )
    save_rollout(
        target, t_ts=t_ts, s_ps=s_ps, p_ts=p_ts, q_ts=q_ts, metadata=info, force=True
    )
    report = {
        **info,
        "cpu_affinity": affinity,
        "first_call_seconds": wall[0],
        "samples_seconds": wall[1:],
        "cpu_samples_seconds": cpu[1:],
        "repeat_max_state_difference": repeat_difference,
        "rollout_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    target.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["soromox", "pyelastica"], required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--solver-dt", type=float, default=1e-4)
    parser.add_argument("--save-dt", type=float, default=0.001)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run(args)
