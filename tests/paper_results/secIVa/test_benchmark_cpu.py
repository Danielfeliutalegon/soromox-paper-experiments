"""Check timing summaries, affinity restrictions, and trajectory validation."""

import sys
import os
from pathlib import Path

import numpy as np
import pytest

CODE = (
    Path(__file__).resolve().parents[3]
    / "paper_results/secIVa_benchmarking_sequential_cpu/code"
)
sys.path.insert(0, str(CODE))
from benchmark_cpu import compare_rollouts, cpu_list, summarize
from benchmark_cpu_worker import check_affinity
from rollout_data import save_rollout


def test_timing_summary_uses_median_and_preserves_range():
    summary = summarize([1.0, 1.1, 1.2, 1.3, 100.0])
    assert summary["median_s"] == 1.2
    assert summary["min_s"] == 1.0
    assert summary["max_s"] == 100.0


@pytest.mark.parametrize("samples", [[], [0], [-1], [np.nan], [np.inf]])
def test_invalid_timings_are_rejected(samples):
    with pytest.raises(ValueError):
        summarize(samples)


@pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity"), reason="Linux CPU affinity check"
)
def test_cpu_ranges_and_affinity_escape(monkeypatch):
    assert cpu_list("0-3,7,9-10\n") == {0, 1, 2, 3, 7, 9, 10}
    monkeypatch.setattr("os.sched_getaffinity", lambda _: {7, 8})
    with pytest.raises(RuntimeError, match="escaped"):
        check_affinity(7)


def test_validation_interpolates_matching_time_grids_and_detects_drift(tmp_path):
    paths = [tmp_path / name for name in ("reference.npz", "candidate.npz")]
    for path, times in zip(paths, [np.array([0.0, 0.5, 1.0]), np.linspace(0, 1, 11)]):
        positions = np.zeros((len(times), 2, 3))
        positions[:, 1, 0] = times
        save_rollout(
            path,
            t_ts=times,
            s_ps=[0.0, 0.6],
            p_ts=positions,
            metadata={"schema_version": 1},
        )
    assert compare_rollouts(paths[1], paths[0])["max_position_difference_m"] == 0
    positions[:, 1, 0] += 0.01
    save_rollout(
        paths[1],
        t_ts=times,
        s_ps=[0.0, 0.6],
        p_ts=positions,
        metadata={"schema_version": 1},
        force=True,
    )
    assert compare_rollouts(paths[1], paths[0])[
        "max_position_difference_m"
    ] == pytest.approx(0.01)


def test_throughput_plot_includes_all_backends_and_inverts_measured_ranges():
    import matplotlib.pyplot as plt
    from plot_benchmark_cpu_runtime import plot_benchmark_cpu_runtime

    row = {"label": "Spatial PCS", "measurements": {}}
    for backend, samples in [
        ("sorosim", [9.0, 10.0, 11.0]),
        ("pyelastica", [0.4, 0.5, 0.6]),
        ("soromox", [1.0, 2.0, 3.0]),
    ]:
        row["measurements"][backend] = {
            "summary": summarize(samples),
            "samples_seconds": samples,
        }
        row[f"{backend}_s"] = summarize(samples)["median_s"]
    fig = plot_benchmark_cpu_runtime(
        {"cases": [row], "repetitions": 3, "simulation_duration_s": 3.0}
    )
    ax = fig.axes[0]
    assert [bar.get_height() for bar in ax.patches] == pytest.approx([6.0, 0.3, 1.5])
    for collection, bounds in zip(ax.collections, [(5, 7.5), (3 / 11, 3 / 9), (1, 3)]):
        np.testing.assert_allclose(collection.get_segments()[0][:, 1], bounds)
    assert ax.get_ylabel() == r"Simulation throughput $\Gamma_\mathrm{sim}$"
    assert not ax.get_title()
    assert ax.get_legend_handles_labels()[1] == ["PyElastica", "SoRoSim", "SoRoMoX"]
    plt.close(fig)


def test_background_cpu_fraction_detects_other_core_activity():
    from benchmark_cpu import busy_fraction

    assert busy_fraction((100, 90), (200, 190)) == 0
    assert busy_fraction((100, 90), (200, 90)) == 1
    assert busy_fraction((100, 90), (200, 185)) == pytest.approx(0.05)


def test_stability_flags_variable_timings_and_preserves_contention():
    from benchmark_cpu import assess_stability

    result = assess_stability([1.0, 1.01, 0.99, 1.0, 1.0], [0.9] * 5)
    assert result["stable"]
    assert result["cpu_to_wall_ratios"][0] == pytest.approx(0.9)
    assert not assess_stability([1, 1, 1, 1, 1.2], [1] * 5)["stable"]
    assert not assess_stability([1] * 4, [1] * 4)["stable"]
    with pytest.raises(ValueError, match="matching shapes"):
        assess_stability([1] * 5, [1] * 4)


def test_idle_check_allows_busy_other_cores(monkeypatch):
    import benchmark_cpu

    ticks = iter(range(0, 1200, 100))
    core_ticks = iter(range(0, 1200, 100))
    monkeypatch.setattr(
        benchmark_cpu, "cpu_times", lambda _: (t := next(core_ticks), t)
    )
    monkeypatch.setattr(benchmark_cpu, "background_times", lambda _: (next(ticks), 0))
    monkeypatch.setattr(benchmark_cpu.time, "sleep", lambda _: None)
    assert benchmark_cpu.wait_for_idle(4) == 1.0


def test_benchmark_rejects_wrong_soromox_revision(monkeypatch):
    import benchmark_cpu

    monkeypatch.setattr(
        benchmark_cpu, "soromox_installation", lambda: {"revision": "wrong"}
    )
    with pytest.raises(RuntimeError, match="pinned Git revision"):
        benchmark_cpu.verify_soromox_installation()


@pytest.mark.parametrize("start,end", [(0, 0.5), (0.5, 1), (0, 1.5)])
def test_validation_rejects_incomplete_time_coverage(tmp_path, start, end):
    reference, candidate = tmp_path / "reference.npz", tmp_path / "candidate.npz"
    for path, times in [
        (reference, np.linspace(0, 1, 11)),
        (candidate, np.linspace(start, end, 11)),
    ]:
        save_rollout(
            path,
            t_ts=times,
            s_ps=[0, 0.6],
            p_ts=np.zeros((len(times), 2, 3)),
            metadata={"schema_version": 1},
        )
    with pytest.raises(ValueError, match="requested time span"):
        compare_rollouts(candidate, reference)
    if start == 0 and end == 0.5:
        # An explicitly requested shorter smoke run is still valid.
        assert (
            compare_rollouts(candidate, reference, duration=0.5)[
                "max_position_difference_m"
            ]
            == 0
        )
    if end > 1:
        with pytest.raises(ValueError, match="Reference trajectory"):
            compare_rollouts(candidate, reference, duration=end)


def test_benchmark_checks_module_origin_without_importing_library(monkeypatch):
    import benchmark_cpu
    from types import SimpleNamespace

    pinned = benchmark_cpu.tomllib.loads(
        (benchmark_cpu.ROOT / "pyproject.toml").read_text()
    )["tool"]["uv"]["sources"]["soromox"]["rev"]
    monkeypatch.setattr(
        benchmark_cpu, "soromox_installation", lambda: {"revision": pinned}
    )
    monkeypatch.setattr(
        benchmark_cpu,
        "distribution",
        lambda _: SimpleNamespace(
            locate_file=lambda _: Path("/installed/soromox/__init__.py")
        ),
    )
    monkeypatch.setattr(
        benchmark_cpu,
        "find_spec",
        lambda _: SimpleNamespace(origin="/installed/soromox/__init__.py"),
    )
    assert benchmark_cpu.verify_soromox_installation()["revision"] == pinned
    monkeypatch.setattr(
        benchmark_cpu,
        "find_spec",
        lambda _: SimpleNamespace(origin="/override/soromox/__init__.py"),
    )
    with pytest.raises(RuntimeError, match="overridden"):
        benchmark_cpu.verify_soromox_installation()


def test_throughput_uses_each_repeat_and_requested_duration():
    from plot_benchmark_cpu_runtime import throughput_summary

    # For an even repeat count, invert each time before taking the median.
    assert throughput_summary([1.0, 2.0], 4.0) == {
        "median": 3.0,
        "min": 2.0,
        "max": 4.0,
    }


@pytest.mark.parametrize(
    "samples,duration",
    [
        ([], 3),
        ([0], 3),
        ([-1], 3),
        ([np.nan], 3),
        ([np.inf], 3),
        ([1], 0),
        ([1], np.nan),
    ],
)
def test_throughput_rejects_invalid_times(samples, duration):
    from plot_benchmark_cpu_runtime import throughput_summary

    with pytest.raises(ValueError, match="finite and positive"):
        throughput_summary(samples, duration)
