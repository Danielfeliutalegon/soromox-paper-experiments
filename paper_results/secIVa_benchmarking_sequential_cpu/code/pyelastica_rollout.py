"""Export PyElastica callbacks on one common time grid."""

import time

import numpy as np
from rollout_data import (
    generator_parser,
    metadata,
    plot_tip,
    sample_pyelastica_positions,
    save_rollout,
    validate_options,
)


def options(case, argv, *, save_dt):
    args = generator_parser(
        f"Generate {case} with PyElastica", save_dt=save_dt
    ).parse_args(argv)
    validate_options(args)
    stride = args.save_dt / args.solver_dt
    steps = args.duration / args.solver_dt
    if not np.isclose(stride, round(stride)) or stride < 1:
        raise ValueError("save-dt must be an integer multiple of solver-dt")
    if not np.isclose(steps, round(steps)):
        raise ValueError("duration must be an integer multiple of solver-dt")
    target = args.output_dir / f"{case}_pyelastica.npz"
    if target.exists() and not args.force:
        raise FileExistsError(f"{target} exists; pass --force to replace it")
    return args, target, int(round(stride))


def export(data, args, target, case, elapsed, **settings):
    s_ps, p_ts = sample_pyelastica_positions(data["position"], 0.6, args.num_points)
    result = save_rollout(
        target,
        t_ts=data["time"],
        s_ps=s_ps,
        p_ts=p_ts,
        force=args.force,
        metadata=metadata(
            case,
            "pyelastica",
            solver="PositionVerlet",
            solver_dt=args.solver_dt,
            save_dt=args.save_dt,
            duration=args.duration,
            spatial_interpolation="cubic on reference nodes",
            elapsed_seconds=elapsed,
            timing_scope="simulation with callbacks, including any first-call compilation; excludes interpolation and export",
            **settings,
        ),
    )
    print(f"Saved {result}; simulation with callbacks: {elapsed:.6f} s")
    if args.plot:
        plot_tip(np.asarray(data["time"]), p_ts)
    return result


def run_gravity(simulate, name, argv=None):
    case = f"{name}_pcs"
    args, target, step_skip = options(case, argv, save_dt=0.002)
    start = time.perf_counter()
    data = simulate(final_time=args.duration, dt=args.solver_dt, step_skip=step_skip)
    elapsed = time.perf_counter() - start
    return export(data, args, target, case, elapsed, num_elements=12)


def run_tendon(arm_class, argv=None):
    case = "tendon_driven_gvs"
    args, target, step_skip = options(case, argv, save_dt=0.0001)
    arm = arm_class(
        sim_duration=args.duration,
        dt=args.solver_dt,
        step_skip=step_skip,
        COLLECT_DATA_FOR_PROCESSING=True,
    )
    arm.reset()
    start = time.perf_counter()
    arm.simulate(np.array([1.0, 1.0]))
    elapsed = time.perf_counter() - start
    # Both tip and backbone use callback times, including the final step when saved.
    return export(
        arm.arm_post_processing,
        args,
        target,
        case,
        elapsed,
        num_elements=arm.num_elems,
        controls_newtons=[1.0, 1.0],
    )
