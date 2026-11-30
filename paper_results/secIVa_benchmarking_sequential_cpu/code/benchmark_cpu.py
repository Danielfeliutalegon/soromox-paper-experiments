"""Rerun all CPU benchmarks on one idle Linux performance core."""

import argparse
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone
from importlib.metadata import distribution, distributions
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from convert_rollouts import convert_mat
from rollout_data import CASES, DATA_DIR, load_rollout, soromox_installation

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[2]
BACKENDS = ("soromox", "sorosim", "pyelastica")
LABELS = ("Planar PCS", "Spatial PCS", "Complex GVS", "Tendon-driven GVS")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cpu_list(value):
    cpus = set()
    for part in value.strip().split(","):
        bounds = [int(x) for x in part.split("-")]
        cpus.update(range(bounds[0], bounds[-1] + 1))
    return cpus


def cpu_times(cpu):
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith(f"cpu{cpu} "):
            # guest times are already included in user/nice.
            values = [int(x) for x in line.split()[1:9]]
            return sum(values), values[3] + values[4]
    raise ValueError(f"CPU {cpu} not found")


def background_times(cpu):
    total = idle = 0
    for line in Path("/proc/stat").read_text().splitlines():
        name = line.split()[0]
        if name.startswith("cpu") and name[3:].isdigit() and name != f"cpu{cpu}":
            values = [int(x) for x in line.split()[1:9]]
            total += sum(values)
            idle += values[3] + values[4]
    return total, idle


def busy_fraction(before, after):
    total = after[0] - before[0]
    idle = after[1] - before[1]
    return max(0.0, min(1.0, 1.0 - idle / max(1, total)))


def wait_for_idle(cpu, timeout=1800):
    deadline = time.monotonic() + timeout
    quiet_samples = 0
    while time.monotonic() < deadline:
        core0, background0 = cpu_times(cpu), background_times(cpu)
        time.sleep(2)
        core_busy = busy_fraction(core0, cpu_times(cpu))
        background_busy = busy_fraction(background0, background_times(cpu))
        if core_busy <= 0.05:
            quiet_samples += 1
            if quiet_samples == 5:
                return 1.0 - core_busy
        else:
            quiet_samples = 0
            print(
                f"Waiting for quiet CPU {cpu}: core busy {100 * core_busy:.1f}%, "
                f"other CPUs busy {100 * background_busy:.1f}%",
                flush=True,
            )
            time.sleep(3)
    raise RuntimeError("No 10-second quiet measurement window became available")


def thread_scheduler_times(pid):
    """Sample scheduler runtime and runnable wait; short-lived threads may be missed."""
    result = {}
    for path in Path(f"/proc/{pid}/task").glob("*/schedstat"):
        try:
            result[int(path.parent.name)] = tuple(
                int(value) for value in path.read_text().split()[:2]
            )
        except (FileNotFoundError, ProcessLookupError):
            continue
    return result


def run_when_quiet(command, env, log_path, cpu):
    idle = wait_for_idle(cpu)
    background, core = background_times(cpu), cpu_times(cpu)
    observations = []
    scheduler_previous = {}
    runtime_ns = wait_ns = 0
    start = time.monotonic()
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while process.poll() is None:
                time.sleep(1)
                current_background, current_core = background_times(cpu), cpu_times(cpu)
                scheduler = thread_scheduler_times(process.pid)
                for tid, (running, waiting) in scheduler.items():
                    previous = scheduler_previous.get(tid, (0, 0))
                    runtime_ns += max(0, running - previous[0])
                    wait_ns += max(0, waiting - previous[1])
                scheduler_previous = scheduler
                observations.append(
                    {
                        "elapsed_s": time.monotonic() - start,
                        "selected_cpu_busy_fraction": busy_fraction(core, current_core),
                        "background_busy_fraction": busy_fraction(
                            background, current_background
                        ),
                        "frequency_khz": int(
                            Path(
                                f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"
                            ).read_text()
                        ),
                        "observed_task_runtime_s": runtime_ns / 1e9,
                        "observed_task_runqueue_wait_s": wait_ns / 1e9,
                    }
                )
                background, core = current_background, current_core
                if time.monotonic() - start > 1800:
                    raise TimeoutError("Benchmark process exceeded 30 minutes")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command)
    frequencies = [sample["frequency_khz"] for sample in observations]
    background_samples = [sample["background_busy_fraction"] for sample in observations]
    return idle, {
        "peak_background_busy_fraction": max(background_samples),
        "mean_background_busy_fraction": float(np.mean(background_samples)),
        "observed_frequency_khz": {
            "min": min(frequencies),
            "max": max(frequencies),
            "median": float(np.median(frequencies)),
        },
        "observed_task_runtime_s": runtime_ns / 1e9,
        "observed_task_runqueue_wait_s": wait_ns / 1e9,
        "scope": "One-second samples across the whole process, including startup and postprocessing. Scheduler wait sums runnable thread waiting, including competition within this process; short-lived threads may be missed. Frequency is sampled scaling_cur_freq, not an integration-weighted clock measurement.",
        "samples": observations,
    }


def assess_stability(wall_samples, cpu_samples):
    wall = np.asarray(wall_samples, dtype=float)
    cpu = np.asarray(cpu_samples, dtype=float)
    summarize(wall)
    summarize(cpu)
    if wall.shape != cpu.shape:
        raise ValueError("CPU and wall samples must have matching shapes")
    cv = float(np.std(wall, ddof=1) / np.mean(wall)) if len(wall) > 1 else None
    relative_range = float(np.ptp(wall) / np.median(wall))
    return {
        "coefficient_of_variation": cv,
        "range_over_median": relative_range,
        "cpu_to_wall_ratios": (cpu / wall).tolist(),
        "stable": len(wall) >= 5 and cv <= 0.05 and relative_range <= 0.10,
        "criterion": "At least five repeats, sample standard deviation / mean <=5%, and (max-min) / median <=10%. All samples are retained; unstable results are flagged, not discarded.",
    }


def summarize(samples):
    values = np.asarray(samples, dtype=float).reshape(-1)
    if len(values) < 1 or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Timing samples must be finite and positive")
    return {
        "median_s": float(np.median(values)),
        "min_s": float(values.min()),
        "max_s": float(values.max()),
        "mean_s": float(values.mean()),
        "std_s": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
    }


def compare_rollouts(result_path, reference_path, *, duration=None):
    candidate, reference = load_rollout(result_path), load_rollout(reference_path)
    expected_end = reference["t_ts"][-1] if duration is None else duration
    if not np.allclose(
        candidate["t_ts"][[0, -1]], [0.0, expected_end], rtol=0, atol=1e-9
    ):
        raise ValueError("Candidate trajectory must cover the requested time span")
    if reference["t_ts"][0] > 1e-9 or reference["t_ts"][-1] < expected_end - 1e-9:
        raise ValueError("Reference trajectory must cover the requested time span")
    np.testing.assert_allclose(candidate["s_ps"], reference["s_ps"], atol=1e-12)
    times = reference["t_ts"]
    times = times[
        (times >= candidate["t_ts"][0] - 1e-9) & (times <= candidate["t_ts"][-1] + 1e-9)
    ]
    times = np.clip(times, candidate["t_ts"][0], candidate["t_ts"][-1])
    if len(times) < 3:
        raise ValueError("Too few overlapping reference samples")
    new = interp1d(candidate["t_ts"], candidate["p_ts"], axis=0)(times)
    old = interp1d(
        reference["t_ts"],
        reference["p_ts"],
        axis=0,
        bounds_error=False,
        fill_value="extrapolate",
    )(times)
    distance = np.linalg.norm(new - old, axis=-1)
    return {
        "position_rmse_m": float(np.sqrt(np.mean(distance**2))),
        "max_position_difference_m": float(distance.max()),
        "reference_sha256": digest(reference_path),
        "num_compared_times": len(times),
    }


def matlab_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def verify_soromox_installation():
    installed = soromox_installation()
    pinned = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["uv"][
        "sources"
    ]["soromox"]["rev"]
    if installed["revision"] != pinned:
        raise RuntimeError(
            "SoRoMoX installation does not match the pinned Git revision; run setup_cpu_benchmark.sh"
        )
    expected_path = distribution("soromox").locate_file("soromox/__init__.py")
    spec = find_spec("soromox")
    if (
        spec is None
        or spec.origin is None
        or Path(spec.origin).resolve() != Path(expected_path).resolve()
    ):
        raise RuntimeError(
            "SoRoMoX source is overridden outside its pinned installation"
        )
    return installed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--save-dt", type=float, default=0.001)
    parser.add_argument("--solver-dt", type=float, default=1e-4)
    parser.add_argument("--matlab", default="matlab")
    parser.add_argument("--sorosim-dir", type=Path, required=True)
    parser.add_argument("--mex-dir", type=Path, required=True)
    parser.add_argument(
        "--raw-dir", type=Path, default=ROOT / ".cache/benchmark_cpu/results"
    )
    parser.add_argument(
        "--output", type=Path, default=CODE.parent / "data/benchmark_cpu_runtime.json"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.duration <= 0 or args.solver_dt <= 0:
        parser.error("repeats, duration and solver-dt must be positive")
    if args.save_dt < args.solver_dt or not np.isclose(
        args.save_dt / args.solver_dt, round(args.save_dt / args.solver_dt)
    ):
        parser.error("save-dt must be an integer multiple of solver-dt")
    if not np.isclose(
        args.duration / args.save_dt, round(args.duration / args.save_dt)
    ):
        parser.error("duration must be an integer multiple of save-dt")
    if args.output.exists() and not args.force:
        parser.error("Output exists; pass --force to replace it")
    performance_cpus = cpu_list(
        Path("/sys/bus/event_source/devices/cpu_core/cpus").read_text()
    )
    if args.cpu not in performance_cpus or args.cpu not in os.sched_getaffinity(0):
        parser.error("Select an available performance core from cpu_core/cpus")
    args.raw_dir = args.raw_dir.resolve()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.sorosim_dir, args.mex_dir = args.sorosim_dir.resolve(), args.mex_dir.resolve()
    kernels = sorted(args.mex_dir.glob("*.mexa64"))
    if len(kernels) != 3:
        parser.error("Build the three native SoRoSim MEX kernels first")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    sorosim_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=args.sorosim_dir, text=True
    ).strip()
    cpu_path = Path(f"/sys/devices/system/cpu/cpu{args.cpu}/cpufreq")
    report = {
        "schema_version": 2,
        "soromox_installation": verify_soromox_installation(),
        "soromox_execution_backend": "jax",
        "jax_platform": "cpu",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": revision,
        "simulation_duration_s": args.duration,
        "solver_dt_s": args.solver_dt,
        "save_dt_s": args.save_dt,
        "repetitions": args.repeats,
        "warmup_runs": 1,
        "load_policy": "10 seconds with selected core utilization <=5% before launch; record other-core activity, scheduler contention and frequency without a background-load cutoff",
        "statistic": "median",
        "timing_scope": "Integration plus native state recording/callbacks; excludes construction, spatial resampling, export and plotting. First integration call recorded separately; repeated runs start from the same initial state.",
        "host": platform.node(),
        "kernel": platform.release(),
        "hardware": json.loads(subprocess.check_output(["lscpu", "-J"], text=True)),
        "memory_total": next(
            line
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemTotal:")
        ),
        "cpu_affinity": [args.cpu],
        "performance_cpus": sorted(performance_cpus),
        "governor": (cpu_path / "scaling_governor").read_text().strip(),
        "scaling_driver": (cpu_path / "scaling_driver").read_text().strip(),
        "max_frequency_khz": int((cpu_path / "cpuinfo_max_freq").read_text()),
        "uv_lock_sha256": digest(ROOT / "uv.lock"),
        "python_version": platform.python_version(),
        "sorosim_revision": sorosim_revision,
        "sorosim_kernels": {path.name: digest(path) for path in kernels},
        "sorosim_build": json.loads((args.mex_dir / "build_metadata.json").read_text()),
        "solvers": {
            "SoRoMoX": f"Tsit5, fixed {args.solver_dt} s",
            "SoRoSim": "ode45, RelTol=1e-3, AbsTol=1e-6",
            "PyElastica": f"PositionVerlet, fixed {args.solver_dt} s",
        },
        "cases": [],
    }
    # Distribution metadata works with uv environments, which need not contain pip.
    report["python_packages"] = sorted(
        f"{d.metadata['Name']}=={d.version}" for d in distributions()
    )
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        JAX_ENABLE_COMPILATION_CACHE="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(args.raw_dir / "matplotlib"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    report["thread_environment"] = {
        key: env[key]
        for key in (
            "JAX_PLATFORMS",
            "JAX_ENABLE_COMPILATION_CACHE",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    }
    for case, label in zip(CASES, LABELS):
        row = {"case": case, "label": label, "measurements": {}}
        for backend in BACKENDS:
            target = args.raw_dir / f"{case}_{backend}.npz"
            env["NUMBA_CACHE_DIR"] = str(args.raw_dir / f"numba_{case}_{backend}")
            if backend == "sorosim":
                expr = f"addpath(genpath({matlab_string(args.sorosim_dir)})); addpath({matlab_string(args.mex_dir)},'-begin'); addpath({matlab_string(CODE / 'sorosim')}); "
                for name in (
                    "variable_expmap_g_mex",
                    "variable_expmap_gTg_mex",
                    "variable_expmap_gTgTgd_mex",
                ):
                    expr += f"assert(endsWith(which('{name}'),'.mexa64')); "
                expr += f"simulate_sorosim('{case}',OutputDir={matlab_string(args.raw_dir)},Duration={args.duration},SaveDt={args.save_dt},BenchmarkRepeats={args.repeats},BenchmarkCPU={args.cpu},Force=true);"
                command = [args.matlab, "-singleCompThread", "-batch", expr]
            else:
                command = [
                    sys.executable,
                    str(CODE / "benchmark_cpu_worker.py"),
                    "--backend",
                    backend,
                    "--case",
                    case,
                    "--cpu",
                    str(args.cpu),
                    "--repeats",
                    str(args.repeats),
                    "--duration",
                    str(args.duration),
                    "--solver-dt",
                    str(args.solver_dt),
                    "--save-dt",
                    str(args.save_dt),
                    "--output-dir",
                    str(args.raw_dir),
                ]
            print(f"Running {case}/{backend} on CPU {args.cpu}", flush=True)
            idle, load_monitor = run_when_quiet(
                ["taskset", "-c", str(args.cpu), *command],
                env,
                target.with_suffix(".log"),
                args.cpu,
            )
            if backend == "sorosim":
                convert_mat(target.with_suffix(".mat"), args.raw_dir, force=True)
                info = load_rollout(target)["metadata"]
                benchmark = info.pop("benchmark")
                measurement = {**info, **benchmark}
                measurement["rollout_sha256"] = digest(target)
            else:
                measurement = json.loads(target.with_suffix(".json").read_text())
            measurement["idle_fraction_before"] = idle
            measurement["load_monitor"] = load_monitor
            measurement["samples_seconds"] = np.atleast_1d(
                measurement["samples_seconds"]
            ).tolist()
            measurement["cpu_samples_seconds"] = np.atleast_1d(
                measurement["cpu_samples_seconds"]
            ).tolist()
            measurement["summary"] = summarize(measurement["samples_seconds"])
            measurement["stability"] = assess_stability(
                measurement["samples_seconds"], measurement["cpu_samples_seconds"]
            )
            if not measurement["stability"]["stable"]:
                print(
                    f"WARNING: {case}/{backend} repeat timings are unstable", flush=True
                )
            measurement["validation"] = compare_rollouts(
                target, DATA_DIR / target.name, duration=args.duration
            )
            if measurement["validation"]["max_position_difference_m"] > 0.001:
                raise RuntimeError(
                    f"{case}/{backend} differs from the reference by more than 1 mm; inspect {target}"
                )
            row["measurements"][backend] = measurement
            row[f"{backend}_s"] = measurement["summary"]["median_s"]
            print(
                f"Median: {row[f'{backend}_s']:.6f} s; validation: {measurement['validation']}",
                flush=True,
            )
            (args.raw_dir / "progress.json").write_text(
                json.dumps(
                    {"completed_cases": report["cases"], "current_case": row}, indent=2
                )
                + "\n"
            )
        report["cases"].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
