"""Validate the portable results and their use by generators and plotting."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = (
    Path(__file__).resolve().parents[3]
    / "paper_results/secIVa_benchmarking_sequential_cpu/code"
)
sys.path.insert(0, str(CODE))
from convert_rollouts import convert_mat
from rollout_data import load_rollout, sample_pyelastica_positions, save_rollout


def example():
    return dict(
        t_ts=np.array([0.0, 0.1]),
        s_ps=np.array([0.0, 0.6]),
        p_ts=np.arange(12, dtype=float).reshape(2, 2, 3),
        q_ts=np.ones((2, 6)),
        metadata={"schema_version": 1, "case": "planar_pcs", "backend": "sorosim"},
    )


def test_npz_roundtrip_without_pickle_and_overwrite_protection(tmp_path):
    values = example()
    target = tmp_path / "result.npz"
    save_rollout(target, **values)
    with np.load(target, allow_pickle=False) as data:
        assert all(data[k].dtype.kind != "O" for k in data.files)
    restored = load_rollout(target)
    for name in ("t_ts", "s_ps", "p_ts", "q_ts"):
        np.testing.assert_array_equal(restored[name], values[name])
    assert restored["metadata"] == values["metadata"]
    with pytest.raises(FileExistsError):
        save_rollout(target, **values)


@pytest.mark.parametrize(
    "field,value",
    [
        ("t_ts", np.array([0.1, 0.0])),
        ("s_ps", np.array([0.0, 0.0])),
        ("p_ts", np.ones((2, 3, 3))),
        ("q_ts", np.ones((3, 6))),
        ("q_ts", np.full((2, 6), np.nan)),
    ],
)
def test_reject_inconsistent_or_nonfinite_results(tmp_path, field, value):
    values = example()
    values[field] = value
    with pytest.raises(ValueError):
        save_rollout(tmp_path / "bad.npz", **values)


def test_matlab_array_order_survives_conversion(tmp_path):
    from scipy.io import savemat

    values = example()
    values["metadata_json"] = json.dumps(values.pop("metadata"))
    values["t_ts"] = values["t_ts"][:, None]  # MATLAB column vector
    source = tmp_path / "source.mat"
    savemat(source, values)
    target = convert_mat(source, tmp_path)
    restored = load_rollout(target)
    np.testing.assert_array_equal(restored["p_ts"], values["p_ts"])
    np.testing.assert_array_equal(restored["q_ts"], values["q_ts"])
    np.testing.assert_array_equal(restored["t_ts"], values["t_ts"][:, 0])


def test_pyelastica_sampling_preserves_axes_and_endpoints():
    s_nodes = np.linspace(0, 0.6, 13)
    frames = np.stack(
        [np.stack((s_nodes, s_nodes**2, s_nodes**3)) + t for t in [0.0, 1.0]]
    )
    s_ps, p_ts = sample_pyelastica_positions(frames, 0.6, 21)
    expected = np.stack(
        [np.stack((s_ps, s_ps**2, s_ps**3), axis=-1) + t for t in [0.0, 1.0]]
    )
    np.testing.assert_allclose(p_ts, expected, atol=1e-14)
    np.testing.assert_allclose(p_ts[:, -1, :], frames[:, :, -1], atol=1e-14)


def test_planar_sampling_excludes_orientation():
    import jax.numpy as jnp
    from soromox_rollout import sample_positions

    class Robot:
        def forward_kinematics_abscissa_batched(self, q, s_ps):
            return jnp.stack(
                (jnp.full_like(s_ps, 123.0), s_ps + q[0], 2 * s_ps), axis=-1
            )

    result = np.asarray(
        sample_positions(
            Robot(), jnp.array([[0.0], [1.0]]), jnp.array([0.0, 0.6]), planar=True
        )
    )
    np.testing.assert_allclose(
        result,
        [[[0.0, 0.0, 0.0], [0.6, 0.0, 1.2]], [[1.0, 0.0, 0.0], [1.6, 0.0, 1.2]]],
        atol=1e-7,
    )


@pytest.mark.parametrize(
    "case", ("planar_pcs", "spatial_pcs", "complex_gvs", "tendon_driven_gvs")
)
def test_soromox_short_rollout_exports_valid_positions(tmp_path, case):
    spec = importlib.util.spec_from_file_location(
        f"generator_{case}", CODE / "soromox" / f"simulate_{case}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = module.main(
        [
            "--duration",
            ".002",
            "--save-dt",
            ".001",
            "--num-points",
            "5",
            "--output-dir",
            str(tmp_path),
        ]
    )
    data = load_rollout(target)
    assert data["p_ts"].shape == (3, 5, 3)
    np.testing.assert_allclose(data["t_ts"], [0.0, 0.001, 0.002])
    robot = module.build_robot()
    assert robot.backend == "jax"
    assert data["metadata"]["execution_backend"] == "jax"
    assert data["metadata"]["jax_platform"] == "cpu"
    assert data["metadata"]["soromox_installation"]["revision"]
    expected = np.asarray(robot.forward_kinematics(data["q_ts"][-1], data["s_ps"][-1]))
    expected = (
        [expected[1], 0.0, expected[2]] if case == "planar_pcs" else expected[:3, 3]
    )
    np.testing.assert_allclose(data["p_ts"][-1, -1], expected, atol=1e-10)


def assert_result_provenance(info):
    assert re.fullmatch(r"[0-9a-f]{40}", info.get("source_revision", ""))
    if "source_files" in info:
        assert info["source_files"]
        for name, digest in info["source_files"].items():
            assert name
            assert re.fullmatch(r"[0-9a-f]{64}", digest)
    else:
        assert info["solver"]
        assert info["duration"] > 0
        assert info["save_dt"] > 0
        assert info.get("package_versions") or info.get("matlab_version")


@pytest.mark.parametrize("origin", ["migrated", "python", "matlab"])
def test_archive_provenance_accepts_migration_and_generation(tmp_path, origin):
    values = example()
    info = values["metadata"]
    info["source_revision"] = "a" * 40
    if origin == "migrated":
        info["source_files"] = {"positions.xlsx": "b" * 64}
    else:
        info.update(solver="ode45", duration=0.1, save_dt=0.1)
        if origin == "python":
            info["package_versions"] = {"numpy": np.__version__}
        else:
            info["matlab_version"] = "R2026b"
    path = save_rollout(tmp_path / "result.npz", **values)
    assert_result_provenance(load_rollout(path)["metadata"])


@pytest.mark.parametrize(
    "info",
    [
        {},
        {"source_revision": "unknown"},
        {"source_revision": "a" * 40, "source_files": {}},
        {"source_revision": "a" * 40, "source_files": {"positions.xlsx": "bad"}},
    ],
)
def test_archive_provenance_rejects_missing_revision_or_invalid_hashes(info):
    with pytest.raises(AssertionError):
        assert_result_provenance(info)


def test_committed_archives_have_complete_histories():
    dofs = {
        "planar_pcs": 6,
        "spatial_pcs": 12,
        "complex_gvs": 12,
        "tendon_driven_gvs": 16,
    }
    files = list((CODE.parent / "data/rollouts").glob("*.npz"))
    assert len(files) == 12
    for path in files:
        result = load_rollout(path)
        assert result["p_ts"].shape[1:] == (21, 3)
        assert result["metadata"]["case"] in path.name
        assert_result_provenance(result["metadata"])
        if result["metadata"]["backend"] != "pyelastica":
            assert result["q_ts"].shape == (
                len(result["t_ts"]),
                dofs[result["metadata"]["case"]],
            )
        assert set(result) == (
            {"t_ts", "s_ps", "p_ts", "metadata"}
            | ({"q_ts"} if result["metadata"]["backend"] != "pyelastica" else set())
        )
