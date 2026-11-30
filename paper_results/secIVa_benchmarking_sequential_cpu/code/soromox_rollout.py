"""Shared simulation, spatial sampling, and export for SoRoMoX cases."""

import time

import jax
import jax.numpy as jnp
import numpy as np
from diffrax import Tsit5
from rollout_data import (
    generator_parser,
    metadata,
    plot_tip,
    save_rollout,
    soromox_installation,
    validate_options,
)
from soromox.systems import SystemState


def sample_positions(robot, q_ts, s_ps, *, planar=False):
    """Batch both time and arc length, extracting translations from poses."""
    poses = jax.jit(
        jax.vmap(lambda q: robot.forward_kinematics_abscissa_batched(q, s_ps))
    )(q_ts)
    if planar:
        # The planar benchmark's second in-plane axis is world z.
        if poses.ndim != 3 or poses.shape[-1] != 3:
            raise ValueError(f"Expected planar poses (T, S, 3), got {poses.shape}")
        return jnp.stack(
            (poses[..., 1], jnp.zeros_like(poses[..., 1]), poses[..., 2]), axis=-1
        )
    if poses.ndim != 4 or poses.shape[-2:] != (4, 4):
        raise ValueError(f"Expected spatial poses (T, S, 4, 4), got {poses.shape}")
    return poses[..., :3, 3]


def run(build_robot, case, argv=None):
    parser = generator_parser(
        f"Generate {case} with SoRoMoX",
        save_dt=0.01 if case == "tendon_driven_gvs" else 0.001,
    )
    args = parser.parse_args(argv)
    validate_options(args)
    target = args.output_dir / f"{case}_soromox.npz"
    if target.exists() and not args.force:
        raise FileExistsError(f"{target} exists; pass --force to replace it")
    robot = build_robot()
    q0 = jnp.zeros(robot.num_internal_dofs)
    u = jnp.ones(2) if case == "tendon_driven_gvs" else jnp.zeros_like(q0)
    start = time.perf_counter()
    trajectory = robot.rollout_to(
        initial_state=SystemState(t=0.0, y=jnp.concatenate((q0, q0))),
        u=u,
        t1=args.duration,
        solver_dt=args.solver_dt,
        save_dt=args.save_dt,
        solver=Tsit5(),
        max_steps=None,
    )
    jax.block_until_ready(trajectory.y)
    elapsed = time.perf_counter() - start
    q_ts, _ = jnp.split(trajectory.y, 2, axis=1)
    s_ps = jnp.linspace(0, jnp.sum(robot.length), args.num_points)
    p_ts = sample_positions(robot, q_ts, s_ps, planar=case == "planar_pcs")
    result = save_rollout(
        target,
        t_ts=trajectory.t,
        s_ps=s_ps,
        p_ts=p_ts,
        q_ts=q_ts,
        force=args.force,
        metadata=metadata(
            case,
            "soromox",
            solver="Tsit5",
            execution_backend=robot.backend,
            jax_platform=jax.default_backend(),
            soromox_installation=soromox_installation(),
            solver_dt=args.solver_dt,
            save_dt=args.save_dt,
            duration=args.duration,
            elapsed_seconds=elapsed,
            timing_scope="rollout including first-call compilation; excludes spatial sampling and export",
            controls=np.asarray(u).tolist(),
            constitutive_law={"transverse_shear": "uniform", "torsion": "polar_moment"},
            base_pose=np.asarray(robot.fixed_base_pose).tolist(),
        ),
    )
    print(f"Saved {result}; rollout including compilation: {elapsed:.6f} s")
    if args.plot:
        plot_tip(trajectory.t, np.asarray(p_ts))
    return result
