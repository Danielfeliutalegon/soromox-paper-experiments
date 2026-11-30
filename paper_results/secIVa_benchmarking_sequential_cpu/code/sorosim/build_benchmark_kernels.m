function build_benchmark_kernels(toolbox_dir, output_dir)
%BUILD_BENCHMARK_KERNELS Build native MEX kernels from the pinned SoRoSim source.
arguments
    toolbox_dir (1, 1) string
    output_dir (1, 1) string
end
addpath(genpath(toolbox_dir));
if ~isfolder(output_dir)
    mkdir(output_dir);
end
original_dir = pwd;
restore_dir = onCleanup(@() cd(original_dir));
cd(output_dir);
config = coder.config('mex');
config.GenerateReport = false;
codegen('-config', config, 'variable_expmap_g', '-args', {zeros(6, 1)});
codegen('-config', config, 'variable_expmap_gTg', '-args', {zeros(6, 1)});
codegen('-config', config, 'variable_expmap_gTgTgd', '-args', {zeros(6, 1), zeros(6, 1)});
compiler = mex.getCompilerConfigurations('C', 'Selected');
products = ver;
coder_info = products(strcmp({products.Name}, 'MATLAB Coder'));
info = struct('matlab_version', version, 'coder_version', coder_info.Version, ...
    'compiler_name', compiler.Name, 'compiler_version', compiler.Version, ...
    'configuration', 'coder.config(mex), default optimization, double 6x1 inputs');
file = fopen('build_metadata.json', 'w');
close_file = onCleanup(@() fclose(file));
fprintf(file, '%s\n', jsonencode(info));
end
