# Section IVa: Sequential CPU Benchmarks

This section compares SoRoMoX, PyElastica, and SoRoSim for four validation
cases: `planar_pcs`, `spatial_pcs`, `complex_gvs`, and `tendon_driven_gvs`.
Generator code, numerical results, and figures live in `code/`, `data/`, and
`outputs/`. Each case has a separate result for each backend (12 archives).

## Result format

Each case/backend has one compressed NPZ under `data/rollouts/`, for example
`planar_pcs_soromox.npz`. Arrays use the package's sampling conventions:

| Field | Shape | Meaning |
| --- | --- | --- |
| `t_ts` | `(T,)` | Sample times in seconds |
| `s_ps` | `(S,)` | Reference arc lengths in metres, from base to tip |
| `p_ts` | `(T, S, 3)` | World positions in metres, axes `[x, y, z]` |
| `q_ts` | `(T, nq)` | Optional backend-native generalized coordinates |
| `metadata_json` | scalar string | JSON schema version, conventions, source and solver settings |

The end-effector trajectory is `p_ts[:, -1, :]`. Planar positions are embedded
in the world x-z plane, with zero y. Generalized coordinates follow each
backend's model and basis; do not compare `q_ts` directly across backends
without an explicit coordinate mapping. Every array in a newly generated
result uses the same time grid. The number of spatial points defaults to 21.

Use `code/rollout_data.py::load_rollout` to validate an archive, or load it with
`np.load(path, allow_pickle=False)`. No pickled dictionaries are stored.

## Generate Python results

Install the pinned experiment dependencies from the repository root:

```bash
uv sync --extra paper_results --group paper-benchmarks
```

Run either backend's scripts:

```bash
for script in paper_results/secIVa_benchmarking_sequential_cpu/code/soromox/simulate_*.py; do
  JAX_PLATFORMS=cpu uv run --extra paper_results --group paper-benchmarks python "$script" --output-dir /tmp/soromox-validation
done

for script in paper_results/secIVa_benchmarking_sequential_cpu/code/pyelastica/simulate_*.py; do
  uv run --extra paper_results --group paper-benchmarks python "$script" --output-dir /tmp/soromox-validation
done
```

All generators accept `--duration`, `--solver-dt`, `--save-dt`, `--num-points`,
`--output-dir`, `--plot`, and `--force`. They run without opening windows by
default. Existing files require `--force` to replace. Python simulations use
3 seconds and a fixed 0.1 ms integration step by default. SoRoMoX uses Tsit5;
PyElastica uses the public `PositionVerlet.step()` API and the pinned COOMM
package for tendon forces in newtons. PyElastica samples all backbone points
from the same callback history, including the final step when it lies on the
save grid. Cubic interpolation is along reference arc length only.

The SoRoMoX model definitions explicitly retain uniform shear and polar-moment
torsion. The tendon model retains the base orientation introduced in PR #5;
this is recorded in new result metadata and is separate from the export fixes.

## Calibrate the PyElastica comparisons

Spatial PCS and both GVS generators use calibrated damping and element counts
from `data/pyelastica_calibration.json`. All PyElastica generators accept
`--num-elements` and `--damping-nu` overrides. The planar PCS defaults are
12 elements and `damping_nu=0.048`.

| Case | Elements | `damping_nu` | Full-rollout RMSE | Later-window RMSE |
| --- | ---: | ---: | ---: | ---: |
| Spatial PCS | 11 | 0.05154979824443083 | 13.10 mm | 13.97 mm |
| Complex GVS | 48 | 0.048915766310128554 | 5.02 mm | 4.34 mm |
| Tendon-driven GVS | 96 | 0.030672356102077605 | 8.61 mm | 14.84 mm |

The reproducible search minimizes backbone position error against both
SoRoSim and SoRoMoX, weighting both backends and all 21 points equally.
Bounded scalar optimization searches log damping within `[0.005, 0.1]`
for each candidate element count: 24, 48, 72, and 96 for the GVS cases;
6, 8–14, 16, 24, 48, 72, and 96 for spatial PCS. Selection uses only the
first 2 seconds, sampled every 5 ms. The remaining second checks temporal
extrapolation within the same load case. Geometry, elastic properties,
density, gravity, and the two 1 N tendon tensions stay fixed.

Halving the integration step from 0.1 ms to 0.05 ms changes the selected
full-rollout RMSE by less than 1% in each case. The report stores every trial,
reference archive hashes, software versions, and the generator revision for
each case. A targeted rerun preserves the other cases and their source revisions.

These are effective damping settings for PyElastica's
`AnalyticalLinearDamper(damping_constant=...)` protocol. They do not identify
the material viscosity used by the reference models. Element count is selected
for agreement with those models; this is not a mesh-convergence study or
validation on independent loading conditions. In particular, spatial PCS
uses two constant-strain segments in the reference backends, whereas PyElastica
uses a discretized Cosserat rod. Increasing its element count does not
necessarily improve agreement with that reduced model. A residual discrepancy
remains in spatial PCS and in the tendon case's later window.

To repeat the search and regenerate the calibrated archives:

```bash
uv run --group paper-benchmarks python paper_results/secIVa_benchmarking_sequential_cpu/code/tune_pyelastica.py --force
for case in spatial complex_gvs tendon_driven; do
  uv run --group paper-benchmarks python "paper_results/secIVa_benchmarking_sequential_cpu/code/pyelastica/simulate_${case}.py" --force
done
uv run python paper_results/secIVa_benchmarking_sequential_cpu/code/plot_pyelastica_calibration.py
```

Use `--case spatial_pcs`, `--case complex_gvs`, or `--case tendon_driven_gvs`
for a targeted search. Regenerate all three calibrated archives afterwards,
because their metadata includes the hash of the combined report.

## Generate SoRoSim results

Configure the **original SoRoSim** toolbox (the `SoRoSim/` directory, not
`Differentiable_SoRoSim/`) and its platform-compatible kernels on the MATLAB
path. The runner calls `ode45` and the model's `derivatives` method directly,
using SoRoSim's standard tolerances (`RelTol=1e-3`, `AbsTol=1e-6`), so no
interactive simulation or actuator dialogs are required.

```matlab
addpath(genpath('/path/to/SoRoSim/SoRoSim'));
addpath('paper_results/secIVa_benchmarking_sequential_cpu/code/sorosim');
for case_name = ["planar_pcs", "spatial_pcs", "complex_gvs", "tendon_driven_gvs"]
    simulate_sorosim(case_name, OutputDir="/tmp/sorosim-validation");
end
```

Case selection is required and validated. Options are `Duration`, `SaveDt`,
`NumPoints`, `OutputDir`, and `Force`. The default output interval is 0.1 ms;
`ode45` uses adaptive internal steps. The tendon case applies two constant 1 N
tensions. Physical tensions are stored as positive `controls_newtons`; the
runner converts them to negative `sorosim_inputs_newtons` for SoRoSim's signed
cable-force convention. The four saved models contain one soft link with two
divisions.

Spatial sampling is performed **after** integration. It adds sample locations
to the FK grid and finds pose indices from each division's actual `Xs` values.
It does not change the dynamics grid or override SoRoSim's cable-actuation
function. MATLAB writes a structured MAT file with the same field names and
axis order as the NPZ schema. Convert each file with:

```bash
for result in /tmp/sorosim-validation/*_sorosim.mat; do
  uv run python paper_results/secIVa_benchmarking_sequential_cpu/code/convert_rollouts.py "$result" --output-dir /tmp/soromox-validation
done
```

## Committed results and source provenance

Seven NPZ archives were converted from PR #5 at
`306dcf1128867af164d83937fdc6c562bbfb742d`, without resampling times or changing
numeric values. Source filenames and SHA-256 hashes are recorded in those
archives. The planar and tendon-driven SoRoSim archives were regenerated
from the corrected runner for 3 seconds with 0.1 ms output sampling and 21
spatial points, using MATLAB R2026b and source implementations of the toolbox
kernels. Their metadata records the generator revision, model hash, solver
settings, and kernel implementation. The planar coordinates now have the
six columns required by the stored model; both coordinates and positions
come from the same new simulation. The three calibrated PyElastica archives were
regenerated with the calibrated settings above; their metadata records the
calibration report hash and the actual damping and element count.

All committed archives use the fields documented above, and figures
use the tip trajectory `p_ts[:, -1, :]`. The original spreadsheets and
independent tip exports remain recoverable from that Git revision.

The old planar and spatial SoRoMoX tip exports differ from the corresponding
backbone tips by up to 0.002129 m and 0.014338 m. The current figures use the
backbone histories consistently.

The original PyElastica tendon tip export ended one integration step before
the backbone history. The regenerated archive includes the final 3 s callback
for all positions. Solver/library versions not recorded with migrated source
data are marked unknown.

Committed results require a source revision. Migrated results additionally
retain source-file hashes; regenerated results record solver settings and
software versions. Archive checks accept both forms of provenance and verify
the expected coordinate count for each case and backend.

The spreadsheet migration is complete; no spreadsheet conversion option is
needed to use these results. New runs write NPZ directly, with the structured
MAT-to-NPZ step above for MATLAB.

## Plotting and checks

```bash
uv run python paper_results/secIVa_benchmarking_sequential_cpu/code/plot_benchmark_cpu.py
uv run python paper_results/secIVa_benchmarking_sequential_cpu/code/plot_benchmark_cpu.py --format png
uv run python paper_results/secIVa_benchmarking_sequential_cpu/code/animate_benchmark_cpu.py
uv run --extra test --group paper-benchmarks python -m pytest -q tests/paper_results/secIVa
```

The four PNG plots and `outputs/rollout_comparison.gif` provide previews of
the committed NPZ histories. The animation shows all four cases with fixed
world axes and a fixed camera per case, using linear time interpolation for display
at 20 frames per second. The spatial PCS and GVS comparisons use their calibrated
PyElastica results and are labeled accordingly. The additional
`outputs/pyelastica_calibration.png` and `.pdf` show the calibrated errors in the fitting,
later, and full time windows. Pass `--force` to replace an existing animation.

Plotting reads the NPZ files directly. Use `--data-dir` and `--output-dir` for
new simulations. Results validate array dimensions, finite values, and strictly
increasing time and spatial grids; tests exercise short Python simulations,
pose extraction, interpolation, MAT conversion, and NPZ round trips.
With SoRoSim configured in MATLAB, run
`runtests('tests/paper_results/secIVa/test_simulate_sorosim.m')` to check all
four cases, invalid case selection, and independence of dynamics from the
number of spatial output points.

Generator timings are diagnostic: SoRoMoX timings include first-call compilation
and synchronize JAX completion; PyElastica timings include callbacks and any
first-call compilation. Spatial sampling and serialization are excluded.
These individual CLI timings are distinct from the warmed, repeated benchmark
measurements below.

## Throughput comparison on one performance core

The throughput table and figure use measurements collected on `drl-hpz2`
(Intel Core Ultra 9 285K, 128 GB installed RAM). All twelve case/backend combinations run serially
on Linux CPU 4, a performance core. The driver verifies the core type and waits
for a 10-second window with the selected CPU at least 95% idle. Other-core
activity is recorded without a rejection threshold. During each process the
driver samples CPU frequency, utilization, and runnable thread waiting time
once per second. Every
Python and MATLAB thread must retain that CPU affinity. Numerical libraries
are limited to one thread, and MATLAB uses `-singleCompThread`.

Simulation throughput follows the paper's definition
$\Gamma_\mathrm{sim} = n_\mathrm{b} T_\mathrm{sim} / T_\mathrm{wall}$.
Here $n_\mathrm{b}=1$: throughput is simulated seconds per wall-clock second,
a dimensionless ratio. Higher values are faster; $\Gamma_\mathrm{sim}=1$ is
real-time performance. Each measured wall time is converted using its recorded
simulation duration (3 s for these runs), then summarized by the median:

| Case | PyElastica | SoRoSim | SoRoMoX |
| --- | ---: | ---: | ---: |
| Planar PCS | 8.955 | 0.105 | 2.761 |
| Spatial PCS | 8.989 | 0.099 | 1.068 |
| Complex GVS | 6.620 | 0.145 | 0.783 |
| Tendon-driven GVS | 0.597 | 0.107 | 0.728 |

The four SoRoMoX batches were remeasured with the pinned main revision below.
SoRoSim and PyElastica retain the validated November 30 measurements from the
same host and CPU 4, with the same models, solvers, dependencies, and recording
intervals. The report records collection times and source revisions separately.
An additional complex GVS SoRoSim attempt was unstable during renewed background
activity; its full samples are retained under `excluded_attempts` and are excluded
from the plotted comparison. The SoRoSim kernel metadata belongs to the retained
measurement batch.

All twelve plotted batches meet the stability criteria below. The largest timing
coefficient of variation is 1.53%, and the largest full range is 3.68% of
the median. Integration CPU/wall ratios are at least 0.9924.
Whole-process sampled median frequencies range from 5.38 to 5.49 GHz;
mean other-core utilization ranges from 0.93% to 14.17%.
Every repeated trajectory is identical within its batch, and every regenerated
trajectory differs from its committed reference by less than 0.1 mm.
PyElastica uses 12, 11, 48, and 96 elements respectively.

SoRoMoX is installed from `origin/main` revision
`2f48237bdf963ad88da0056f469a46a7c7ba0041`, resolved November 30, 2026,
and pinned in `pyproject.toml` and `uv.lock`. The runtime report records and
verifies the installed Git revision.
Every SoRoMoX model explicitly selects `backend="jax"`; the benchmark worker
requires `jax.default_backend() == "cpu"`.

Install a fresh Python 3.12 environment from `uv.lock`, fetch the pinned
upstream SoRoSim revision, and build its three Linux MEX kernels:

```bash
bash paper_results/secIVa_benchmarking_sequential_cpu/code/setup_cpu_benchmark.sh
```

This requires `uv`, Git, MATLAB, MATLAB Coder, and a supported C compiler.
`BENCHMARK_MATLAB=/path/to/matlab` can select MATLAB for the setup script.
The SoRoSim source is pinned to `24d573a3e864ffda87c42ee462a6ed620133cc7b`,
the upstream HEAD verified for this run. Dependencies and generated kernels
live under `.cache/benchmark_cpu/`. Existing unrelated environments are not used.
The setup records MATLAB, Coder, compiler, and kernel build settings.

Run the benchmark using a free performance core listed in
`/sys/bus/event_source/devices/cpu_core/cpus`:

```bash
.cache/benchmark_cpu/venv/bin/python paper_results/secIVa_benchmarking_sequential_cpu/code/benchmark_cpu.py \
  --cpu 4 --repeats 5 \
  --sorosim-dir .cache/benchmark_cpu/SoRoSim/SoRoSim \
  --mex-dir .cache/benchmark_cpu/sorosim_mex --force
.cache/benchmark_cpu/venv/bin/python paper_results/secIVa_benchmarking_sequential_cpu/code/plot_benchmark_cpu_runtime.py --force
```

Each process performs one full 3 s warmup followed by five measured runs from
identical initial conditions. The main chart shows median throughput with
minimum-to-maximum whiskers and a dotted real-time reference at one. Throughput
ranges reverse the timing bounds: $T_\mathrm{sim}/T_\mathrm{wall,max}$ to
$T_\mathrm{sim}/T_\mathrm{wall,min}$. The first integration call is stored separately;
it may include JAX or Numba compilation. Python/MATLAB startup, model construction,
MEX compilation, spatial resampling, serialization, and plotting are excluded.
Native state recording and callbacks are included. All backends use a common
1 ms output interval and 21 points for the subsequent position comparison.
SoRoMoX uses fixed-step Tsit5 and PyElastica uses PositionVerlet, both at 0.1 ms;
SoRoSim uses adaptive `ode45` with `RelTol=1e-3` and `AbsTol=1e-6`.

The driver compares every regenerated trajectory with its committed validation
archive and rejects differences above 1 mm. This tolerance includes linear time
interpolation between different output grids. Temporary MAT/NPZ rollouts and
per-process logs remain in `.cache/benchmark_cpu/results/`; the committed report
contains their hashes and comparison errors. Validation archives retain their
own provenance and are not timing inputs.

`data/benchmark_cpu_runtime.json` stores all timing samples, process CPU times,
first-call times, repetition consistency, actual PyElastica parameters, source
revisions, dependency versions, kernel hashes, hardware and CPU-affinity details,
and the CPU governor. CPU frequency policy is recorded without changing the
machine's power settings. Pinning does not reserve a core against unrelated
processes. The report retains whole-process load samples and scheduler waiting
(including startup and postprocessing), plus integration CPU/wall ratios for
each repeat. Scheduler waiting also includes competition between the benchmark's
own threads; short-lived threads may be missed by sampling. Frequency samples
are instantaneous `scaling_cur_freq` readings, not integration-weighted clocks.

Timings are flagged stable only with at least five repeats, a coefficient of
variation at most 5%, and a full range at most 10% of the median. All samples
are retained, including unstable measurements. Stability describes repeatability
under the observed machine load; shared cache, memory and power effects can
still shift timings between otherwise stable batches. Other workloads and
machine power settings are left untouched.


The plotting command writes `outputs/benchmark_cpu_runtime.pdf`, `.svg`, and
`.png` with all three backends. It uses the shared paper style and requires
LaTeX and `dvipng`. The calibration error chart and the throughput chart describe
trajectory agreement and simulation throughput, respectively. Raw wall times
remain in the measurement report for reproducibility.

The paper caption in [`figure_caption.tex`](figure_caption.tex) describes the
measurement protocol, whiskers, and dotted real-time reference line.
