"""Check timing summaries, affinity restrictions, and trajectory validation."""

import sys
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
