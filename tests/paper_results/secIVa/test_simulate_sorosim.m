function tests = test_simulate_sorosim
% Configure SoRoSim and its kernels on the MATLAB path before runtests.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
code_dir = fullfile(root, 'paper_results', 'secIVa_benchmarking_sequential_cpu', 'code', 'sorosim');
addpath(code_dir);
testCase.TestData.output_dir = string(tempname);
mkdir(testCase.TestData.output_dir);
end

function teardownOnce(testCase)
rmdir(testCase.TestData.output_dir, 's');
end

function testFourCasesAndSamplingIndependence(testCase)
cases = ["planar_pcs", "spatial_pcs", "complex_gvs", "tendon_driven_gvs"];
dofs = [6, 12, 12, 16];
for index = 1:numel(cases)
    path = simulate_sorosim(cases(index), Duration=0.002, SaveDt=0.001, ...
        NumPoints=21, OutputDir=testCase.TestData.output_dir);
    dense = load(path);
    verifySize(testCase, dense.p_ts, [3, 21, 3]);
    verifySize(testCase, dense.q_ts, [3, dofs(index)]);
    verifyEqual(testCase, dense.t_ts, [0; 0.001; 0.002], 'AbsTol', 1e-12);
    initial_positions = squeeze(dense.p_ts(1, :, :));
    verifyEqual(testCase, initial_positions, ...
        [zeros(21, 2), dense.s_ps(:)], 'AbsTol', 1e-12);
    path = simulate_sorosim(cases(index), Duration=0.002, SaveDt=0.001, ...
        NumPoints=7, OutputDir=testCase.TestData.output_dir, Force=true);
    sparse = load(path);
    verifySize(testCase, sparse.p_ts, [3, 7, 3]);
    verifyEqual(testCase, sparse.q_ts, dense.q_ts, 'AbsTol', 1e-12);
end
end

function testTendonTensionBendsInExpectedDirection(testCase)
path = simulate_sorosim("tendon_driven_gvs", Duration=0.02, SaveDt=0.001, ...
    OutputDir=testCase.TestData.output_dir, Force=true);
result = load(path);
tip_displacement = squeeze(result.p_ts(end, end, :) - result.p_ts(1, end, :));
verifyLessThan(testCase, tip_displacement(1), -1e-8);
verifyGreaterThan(testCase, tip_displacement(2), 1e-8);
info = jsondecode(result.metadata_json);
verifyEqual(testCase, info.controls_newtons(:), [1; 1]);
verifyEqual(testCase, info.sorosim_inputs_newtons(:), [-1; -1]);
end

function testRejectUnknownCase(testCase)
failed = false;
try
    simulate_sorosim("unknown", OutputDir=testCase.TestData.output_dir);
catch
    failed = true;
end
verifyTrue(testCase, failed, 'An unknown case must be rejected before simulation.');
verifyFalse(testCase, isfile(fullfile(testCase.TestData.output_dir, 'unknown_sorosim.mat')));
end
