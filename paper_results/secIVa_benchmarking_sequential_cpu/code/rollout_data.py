"""Versioned, pickle-free arrays shared by the sequential CPU benchmarks."""

from __future__ import annotations

import argparse
import json
import subprocess
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "rollouts"
SCHEMA_VERSION = 1
CASES = ("planar_pcs", "spatial_pcs", "complex_gvs", "tendon_driven_gvs")


def soromox_installation():
    """Identify the installed library's Git source, beyond its package version."""
    package = distribution("soromox")
    direct = json.loads(package.read_text("direct_url.json") or "{}")
    return {
        "version": package.version,
        "repository": direct.get("url"),
        "revision": direct.get("vcs_info", {}).get("commit_id"),
    }


def metadata(case: str, backend: str, **settings) -> dict:
    """Record the coordinate convention and reproducible generator settings."""
    versions = {}
    for package in ("numpy", "scipy", "jax", "soromox", "pyelastica", "coomm"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "case": case,
        "backend": backend,
        "units": {"t_ts": "s", "s_ps": "m", "p_ts": "m"},
        "position_axes": ["x", "y", "z"],
        "position_frame": "world",
        "arc_length_convention": "undeformed backbone, base to tip",
        "q_convention": "backend-native generalized coordinates; not interchangeable between backends",
        "package_versions": versions,
        "source_revision": revision.stdout.strip() or "unknown",
        **settings,
    }


def validate_rollout(t_ts, s_ps, p_ts, q_ts=None) -> None:
    """Require finite arrays on one common, strictly increasing time grid."""
    t_ts, s_ps, p_ts = map(np.asarray, (t_ts, s_ps, p_ts))
    for name, values in (("t_ts", t_ts), ("s_ps", s_ps)):
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"{name} must be a nonempty one-dimensional array")
        if not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
            raise ValueError(f"{name} must be finite and strictly increasing")
    if s_ps.size < 2 or s_ps[0] != 0:
        raise ValueError("s_ps must include the base at zero and the tip")
    if p_ts.shape != (len(t_ts), len(s_ps), 3) or not np.isfinite(p_ts).all():
        raise ValueError("p_ts must be finite with shape (T, S, 3)")
    if q_ts is not None:
        q_ts = np.asarray(q_ts)
        if q_ts.ndim != 2 or q_ts.shape[0] != len(t_ts) or not np.isfinite(q_ts).all():
            raise ValueError("q_ts must be finite with shape (T, nq)")


def save_rollout(path, *, t_ts, s_ps, p_ts, metadata, q_ts=None, force=False) -> Path:
    """Save named numeric arrays and JSON metadata without object arrays."""
    validate_rollout(t_ts, s_ps, p_ts, q_ts)
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported schema_version")
    path = Path(path)
    arrays = {
        "t_ts": np.asarray(t_ts),
        "s_ps": np.asarray(s_ps),
        "p_ts": np.asarray(p_ts),
    }
    if q_ts is not None:
        arrays["q_ts"] = np.asarray(q_ts)
    if any(a.dtype.kind not in "fiu" for a in arrays.values()):
        raise ValueError("Rollout arrays must have real numeric dtypes")
    arrays["metadata_json"] = np.asarray(
        json.dumps(metadata, sort_keys=True, allow_nan=False)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb" if force else "xb") as stream:
        np.savez_compressed(stream, **arrays)
    return path


def load_rollout(path) -> dict:
    """Load and validate a schema-v1 archive, refusing pickle payloads."""
    with np.load(path, allow_pickle=False) as archive:
        result = {name: archive[name] for name in archive.files}
    result["metadata"] = json.loads(str(result.pop("metadata_json")))
    if result["metadata"].get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported schema_version")
    validate_rollout(result["t_ts"], result["s_ps"], result["p_ts"], result.get("q_ts"))
    return result


def planar_position_from_pose(chi_ts):
    """Extract translation from planar poses [theta, x, y]."""
    if chi_ts.ndim != 2 or chi_ts.shape[1] != 3:
        raise ValueError(f"Expected planar poses with shape (T, 3), got {chi_ts.shape}")
    return chi_ts[:, 1:3]


def sample_pyelastica_positions(positions, length, num_points=21):
    """Interpolate all callback frames at fixed reference arc lengths."""
    from scipy.interpolate import interp1d

    positions = np.asarray(positions)
    s_nodes = np.linspace(0, length, positions.shape[-1])
    s_ps = np.linspace(0, length, num_points)
    # Preserve the PR's cubic spatial interpolation; never interpolate in time.
    p_ts = interp1d(s_nodes, positions, axis=-1, kind="cubic")(s_ps)
    return s_ps, np.moveaxis(p_ts, 1, -1)


def generator_parser(description, *, save_dt=0.001):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--solver-dt", type=float, default=1e-4)
    parser.add_argument("--save-dt", type=float, default=save_dt)
    parser.add_argument("--num-points", type=int, default=21)
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing result"
    )
    parser.add_argument(
        "--plot", action="store_true", help="Show the tip trajectory after saving"
    )
    return parser


def validate_options(args):
    if not all(
        np.isfinite(x) and x > 0 for x in (args.duration, args.solver_dt, args.save_dt)
    ):
        raise ValueError("duration, solver-dt and save-dt must be positive and finite")
    if args.num_points < 2:
        raise ValueError("num-points must be at least two")


def plot_tip(t_ts, p_ts):
    import matplotlib.pyplot as plt

    for index, axis in enumerate(("x", "y", "z")):
        plt.plot(t_ts, p_ts[:, -1, index], label=f"{axis} [m]")
    plt.xlabel("Time [s]")
    plt.ylabel("Tip position [m]")
    plt.legend()
    plt.tight_layout()
    plt.show()
