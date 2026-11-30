function output_file = simulate_sorosim(case_name, options)
%SIMULATE_SOROSIM Run one of the four paper validation cases without dialogs.
% Configure the original SoRoSim toolbox on the MATLAB path before calling.
% Convert the resulting MAT file with ../convert_rollouts.py for Python use.
arguments
    case_name (1, 1) string {mustBeMember(case_name, ...
        ["planar_pcs", "spatial_pcs", "complex_gvs", "tendon_driven_gvs"])}
    options.OutputDir (1, 1) string = ""
    options.Duration (1, 1) double {mustBePositive, mustBeFinite} = 3
    options.SaveDt (1, 1) double {mustBePositive, mustBeFinite} = 1e-4
    options.NumPoints (1, 1) double {mustBeInteger, mustBeGreaterThanOrEqual(options.NumPoints, 2)} = 21
    options.Force (1, 1) logical = false
    options.BenchmarkRepeats (1, 1) double {mustBeInteger, mustBeNonnegative} = 0
    options.BenchmarkCPU (1, 1) double {mustBeInteger} = -1
end

script_dir = fileparts(mfilename('fullpath'));
if options.OutputDir == ""
    options.OutputDir = fullfile(script_dir, '..', '..', 'data', 'sorosim_exports');
end
output_file = fullfile(options.OutputDir, case_name + "_sorosim.mat");
assert(options.Force || ~isfile(output_file), ...
    'Output exists; set Force=true to replace it: %s', output_file);
assert(exist('SorosimLinkage', 'class') == 8, ...
    'Add the original SoRoSim toolbox to the MATLAB path first.');

model_file = fullfile(script_dir, "system_" + case_name + ".mat");
loaded = load(model_file, 'S1');
robot = loaded.S1;
assert(robot.n_jact == 0 && ~robot.CAS && ~robot.CAP && ~robot.CEFP, ...
    'These validation cases require no joint or custom actuation/force callbacks.');

% Use the saved model's integration grid during dynamics. Adding output
% samples before integration would change kinematic quadrature and cable arrays.
uqt = cell(robot.nact, 1);
tendon_tensions = ones(1, robot.nact);
% SoRoSim's cable basis uses signed axial force: tension is negative.
sorosim_inputs = -tendon_tensions;
if case_name == "tendon_driven_gvs"
    assert(robot.nact == 2, 'The tendon case requires two actuators.');
    for actuator = 1:robot.nact
        input = sorosim_inputs(actuator);
        uqt{actuator} = @(t) input;
    end
else
    assert(robot.nact == 0, 'Gravity validation cases must be unactuated.');
end
sample_times = (0:options.SaveDt:options.Duration)';
if sample_times(end) < options.Duration
    sample_times(end + 1) = options.Duration;
end
assert(numel(sample_times) >= 3, 'Use Duration >= 2 * SaveDt for prescribed ode45 output times.');
solver_options = odeset('RelTol', 1e-3, 'AbsTol', 1e-6);
% Benchmark mode discards one full warmup, then times repeated integrations.
assert_benchmark_affinity(options.BenchmarkCPU);
num_runs = max(1, options.BenchmarkRepeats + 1);
wall_seconds = zeros(1, num_runs);
cpu_seconds = zeros(1, num_runs);
repeat_max_state_difference = 0;
for run_index = 1:num_runs
    cpu_started = cputime;
    started = tic;
    [t_ts, state_ts] = ode45(@(t, state) robot.derivatives(t, state, uqt), ...
        sample_times, zeros(2 * robot.ndof, 1), solver_options);
    wall_seconds(run_index) = toc(started);
    cpu_seconds(run_index) = cputime - cpu_started;
    if run_index == 1
        first_state_ts = state_ts;
    else
        repeat_max_state_difference = max(repeat_max_state_difference, ...
            max(abs(state_ts - first_state_ts), [], 'all'));
    end
    if options.BenchmarkRepeats > 0
        fprintf('%s integration %d/%d: %.6f s\n', ...
            case_name, run_index, num_runs, wall_seconds(run_index));
    end
end
assert_benchmark_affinity(options.BenchmarkCPU);
elapsed_seconds = wall_seconds(end);
q_ts = state_ts(:, 1:robot.ndof);

% These four stored models have one soft link with two contiguous divisions.
% Resolve output indices from the actual abscissae instead of fixed row numbers.
link = robot.VLinks(robot.LinkIndex(1));
assert(robot.N == 1 && link.linktype == 's' && link.npie == 3, ...
    'Expected the two-division soft rod used in the four validation cases.');
lengths = [link.lp{:}];
s_ps = linspace(0, sum(lengths), options.NumPoints);
point_indices = zeros(1, options.NumPoints);
start_s = 0;
pose_offset = 1; % FwdKinematics starts with the fixed joint pose.
for division = 1:numel(lengths)
    stop_s = start_s + lengths(division);
    selected = s_ps >= start_s & s_ps <= stop_s;
    local_s = (s_ps(selected) - start_s) / lengths(division);
    twist = robot.CVTwists{1}(division + 1);
    % Xadd updates the FK basis and reference strain at the new locations.
    % Endpoints already exist; only add strictly interior locations.
    twist.Xadd = unique([twist.Xadd(:); local_s(local_s > 0 & local_s < 1)']);
    [distance, local_indices] = min(abs(twist.Xs(:) - local_s), [], 1);
    assert(all(distance < 1e-12), 'Could not resolve all spatial sample locations.');
    point_indices(selected) = pose_offset + local_indices;
    pose_offset = pose_offset + twist.nip;
    start_s = stop_s;
end
robot.nsig = pose_offset;
assert(all(point_indices > 0), 'Every backbone point must have a pose index.');
p_ts = zeros(numel(t_ts), numel(s_ps), 3);
for frame = 1:numel(t_ts)
    poses = FwdKinematics(robot, q_ts(frame, :));
    positions = [poses(1:4:end, 4), poses(2:4:end, 4), poses(3:4:end, 4)];
    p_ts(frame, :, :) = reshape(positions(point_indices, :), 1, numel(s_ps), 3);
end
assert(all(isfinite(p_ts), 'all') && all(isfinite(q_ts), 'all'), ...
    'Simulation produced nonfinite values.');

[status, revision] = system(sprintf('git -C "%s" rev-parse HEAD', script_dir));
if status ~= 0
    revision = 'unknown';
end
info = struct('schema_version', 1, 'case', case_name, 'backend', 'sorosim', ...
    'units', struct('t_ts', 's', 's_ps', 'm', 'p_ts', 'm'), ...
    'position_axes', {{'x', 'y', 'z'}}, 'position_frame', 'world', ...
    'arc_length_convention', 'undeformed backbone, base to tip', ...
    'q_convention', 'SoRoSim native strain basis, saved model coordinate order', ...
    'solver', 'ode45', 'relative_tolerance', 1e-3, 'absolute_tolerance', 1e-6, ...
    'save_dt', options.SaveDt, 'duration', options.Duration, ...
    'elapsed_seconds', elapsed_seconds, 'timing_scope', 'ode45 only; excludes sampling and export', ...
    'matlab_version', version, 'source_revision', strtrim(revision), ...
    'model_file', "system_" + case_name + ".mat", ...
    'base_transform', robot.g_ini, 'controls_newtons', tendon_tensions, ...
    'sorosim_inputs_newtons', sorosim_inputs, ...
    'control_convention', 'controls_newtons are positive tendon tensions; SoRoSim inputs are their negatives');
if options.BenchmarkRepeats > 0
    info.benchmark = struct('first_call_seconds', wall_seconds(1), ...
        'samples_seconds', wall_seconds(2:end), 'cpu_samples_seconds', cpu_seconds(2:end), ...
        'repeat_max_state_difference', repeat_max_state_difference, ...
        'process_id', feature('getpid'), 'cpu_affinity', options.BenchmarkCPU);
end
metadata_json = jsonencode(info);
if ~isfolder(options.OutputDir)
    mkdir(options.OutputDir);
end
save(output_file, 't_ts', 's_ps', 'p_ts', 'q_ts', 'metadata_json', '-v7');
fprintf('Saved %s; ode45: %.6f s\n', output_file, elapsed_seconds);
end

function assert_benchmark_affinity(cpu)
if cpu < 0
    return
end
tasks = dir('/proc/self/task');
for task = tasks'
    if startsWith(task.name, '.')
        continue
    end
    status_file = fullfile(task.folder, task.name, 'status');
    if ~isfile(status_file)
        continue
    end
    status = fileread(status_file);
    affinity = regexp(status, 'Cpus_allowed_list:\s*([^\n]+)', 'tokens', 'once');
    assert(strcmp(strtrim(affinity{1}), num2str(cpu)), ...
        'A MATLAB thread escaped the requested benchmark CPU.');
end
end
