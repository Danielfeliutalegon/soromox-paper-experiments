"""Exercise the actual PyElastica benchmark imports and force kernels."""

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

CODE_DIR = (
    Path(__file__).resolve().parents[3]
    / "paper_results/secIVa_benchmarking_sequential_cpu/code"
)
sys.path.insert(0, str(CODE_DIR))

MODULE_DIR = (
    Path(__file__).resolve().parents[3]
    / "paper_results"
    / "secIVa_benchmarking_sequential_cpu"
    / "code"
    / "pyelastica"
)


@pytest.fixture(scope="module")
def generators():
    sys.path.insert(0, str(MODULE_DIR))
    try:
        # Imports must not construct a rod, open a plot, or replace paper data.
        with (
            patch(
                "elastica.CosseratRod.straight_rod",
                side_effect=AssertionError("Simulation started during import"),
            ),
            patch(
                "matplotlib.pyplot.show",
                side_effect=AssertionError("Plot opened during import"),
            ),
            patch(
                "pyelastica_rollout.save_rollout",
                side_effect=AssertionError("Paper data written during import"),
            ),
        ):
            modules = {
                case: importlib.import_module(f"simulate_{case}")
                for case in ("planar", "spatial", "complex_gvs", "tendon_driven")
            }
        yield modules
    finally:
        sys.path.remove(str(MODULE_DIR))


@pytest.mark.parametrize("case", ["planar", "spatial"])
def test_gravity_generator_constructs_and_integrates(generators, case):
    data = generators[case].simulate(final_time=0.005, dt=1e-4, step_skip=1)
    times = np.asarray(data["time"])
    positions = np.asarray(data["position"])

    assert positions.shape == (51, 3, 13)
    assert np.isfinite(positions).all()
    np.testing.assert_allclose(times, np.arange(51) * 1e-4, atol=1e-12)
    assert np.all(np.diff(times) > 0)
    # The gravity load must change the initially straight rod.
    assert np.linalg.norm(positions[-1, :, -1] - positions[0, :, -1]) > 1e-8


@pytest.mark.parametrize("collect_diagnostics", [False, True])
def test_tendon_generator_constructs_and_applies_forces(
    generators, collect_diagnostics
):
    module = generators["tendon_driven"]
    arm = module.BaseArmEnvElastica(
        sim_duration=0.005,
        dt=1e-4,
        COLLECT_DATA_FOR_PROCESSING=collect_diagnostics,
    )
    arm.reset()
    assert len(arm.tendon_groups) == 2

    positions, times = arm.simulate(np.array([1.0, 0.5]))

    assert positions.shape == (50, 3)
    assert np.isfinite(positions).all()
    assert np.isfinite(arm.arm.velocity_collection).all()
    np.testing.assert_allclose(times, np.arange(50) * 1e-4, atol=1e-12)
    assert np.all(np.diff(times) > 0)
    for group, force in zip(arm.tendon_groups, [1.0, 0.5]):
        muscle = group.muscles[0]
        np.testing.assert_allclose(muscle.muscle_force, force)
        np.testing.assert_array_equal(muscle.muscle_area, muscle.rest_muscle_area)
        assert np.isfinite(group.external_force).all()
        assert np.isfinite(group.external_couple).all()
        assert np.linalg.norm(group.external_force) > 0
        assert np.linalg.norm(group.external_couple) > 0

    if collect_diagnostics:
        assert arm.arm_post_processing["position"]
        for callback in arm.tendon_post_processing_list:
            assert callback["internal_force"]
            assert np.isfinite(np.asarray(callback["internal_force"])).all()
    else:
        assert all(
            not callback.get("internal_force")
            for callback in arm.tendon_post_processing_list
        )


@pytest.mark.parametrize("case", ["planar", "spatial", "complex_gvs", "tendon_driven"])
def test_generator_exports_callback_times(generators, tmp_path, case):
    from rollout_data import load_rollout

    target = generators[case].main(
        [
            "--duration",
            "0.002",
            "--save-dt",
            "0.001",
            "--num-points",
            "7",
            "--output-dir",
            str(tmp_path),
        ]
    )
    result = load_rollout(target)
    assert result["p_ts"].shape == (3, 7, 3)
    np.testing.assert_allclose(result["t_ts"], [0.0, 0.001, 0.002], atol=1e-12)
    np.testing.assert_allclose(result["p_ts"][:, 0, :], 0.0, atol=1e-12)
    assert "q_ts" not in result


@pytest.mark.parametrize("case", ["spatial", "complex_gvs"])
def test_calibrated_generator_allows_explicit_parameter_overrides(
    generators, tmp_path, case
):
    from rollout_data import load_rollout

    target = generators[case].main(
        [
            "--duration",
            "0.002",
            "--save-dt",
            "0.001",
            "--num-elements",
            "8",
            "--damping-nu",
            "0.01",
            "--output-dir",
            str(tmp_path),
        ]
    )
    info = load_rollout(target)["metadata"]
    assert info["num_elements"] == 8
    assert info["damping_nu"] == 0.01
    assert not info["calibration"]["matches_selected_settings"]


def test_calibration_loss_keeps_holdout_out_of_training():
    from tune_pyelastica import TIMES, TRAIN, score

    reference = np.zeros((len(TIMES), 21, 3))
    candidate = reference.copy()
    candidate[~TRAIN, :, 0] = 0.1
    metrics = score(candidate, [reference, reference])
    assert metrics["train_rmse_m"] == 0
    assert metrics["holdout_rmse_m"] == pytest.approx(0.1)


def test_calibrated_archives_match_report_and_improve_later_window():
    import hashlib
    import json

    from pyelastica_rollout import CALIBRATION_FILE
    from rollout_data import load_rollout
    from tune_pyelastica import resample, score

    report = json.loads(CALIBRATION_FILE.read_text())
    data_dir = CODE_DIR.parent / "data/rollouts"
    for case, settings in report["cases"].items():
        data = load_rollout(data_dir / f"{case}_pyelastica.npz")
        for name, value in settings["selected"].items():
            assert data["metadata"][name] == value
        assert (
            data["metadata"]["calibration"]["sha256"]
            == hashlib.sha256(CALIBRATION_FILE.read_bytes()).hexdigest()
        )
        references = []
        for filename, digest in settings["reference_sha256"].items():
            path = data_dir / filename
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
            reference = load_rollout(path)
            references.append(resample(reference["t_ts"], reference["p_ts"]))
        metrics = score(resample(data["t_ts"], data["p_ts"]), references)
        for name, value in metrics.items():
            assert value == pytest.approx(settings["metrics"][name], abs=2e-5)
            assert value < settings["baseline"][name]
        assert settings["half_step_metrics"]["full_rmse_m"] == pytest.approx(
            settings["metrics"]["full_rmse_m"], rel=0.01
        )
