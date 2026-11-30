#!/usr/bin/env bash
# Install only the locked dependencies needed for the sequential CPU benchmark.
set -euo pipefail
benchmark_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$benchmark_root"
benchmark_dir="$benchmark_root/.cache/benchmark_cpu"
mkdir -p "$benchmark_dir"
uv export --frozen --no-default-groups --group paper-benchmarks --group test --no-hashes \
  --no-annotate --no-emit-package open3d --format requirements.txt \
  -o "$benchmark_dir/constraints.txt"
uv venv --python 3.12 --allow-existing "$benchmark_dir/venv"
uv pip install --python "$benchmark_dir/venv/bin/python" \
  -c "$benchmark_dir/constraints.txt" 'soromox[warp]==0.6.0' \
  pyelastica coomm matplotlib scipy pytest ruff
sorosim_revision=24d573a3e864ffda87c42ee462a6ed620133cc7b
if [[ ! -d "$benchmark_dir/SoRoSim/.git" ]]; then
  git clone https://github.com/GVSRobotics/SoRoSim.git "$benchmark_dir/SoRoSim"
fi
git -C "$benchmark_dir/SoRoSim" fetch origin "$sorosim_revision"
git -C "$benchmark_dir/SoRoSim" checkout --detach "$sorosim_revision"
"${BENCHMARK_MATLAB:-matlab}" -singleCompThread -batch \
  "addpath('paper_results/secIVa_benchmarking_sequential_cpu/code/sorosim'); build_benchmark_kernels(fullfile(pwd,'.cache/benchmark_cpu/SoRoSim/SoRoSim'),fullfile(pwd,'.cache/benchmark_cpu/sorosim_mex'));"
