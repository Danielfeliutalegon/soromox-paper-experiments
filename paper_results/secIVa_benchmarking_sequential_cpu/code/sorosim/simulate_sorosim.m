startup

clearvars -except Case;
close all;
clc;

script_dir = fileparts(mfilename('fullpath'));
data_dir = fullfile(script_dir, '..', '..', 'data');

FontLabels      = 32;
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultAxesFontSize', FontLabels);
set(groot, 'defaultTextInterpreter', 'latex');
set(groot, 'defaultLegendInterpreter', 'latex');
set(groot, 'defaultAxesTickLabelInterpreter', 'latex');

colors = [0 0.6 1;  % blue
    0.55 0.27 0.07;
    0.4660 0.6740 0.1880;  % green
    1 0.1 0.1];

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% I RUN THE SELECTED CASE: Case = 1: Planar PCS, Case = 2: Spatial PCS,
% Case = 3: Complex GVS, Case 4: Tendon-driven GVS, u = [1, 1] N
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

Case = 4;

if ~exist('Case', 'var')
    Case = 4;
end

switch Case
   case 1
      load(fullfile(script_dir, 'system_planar_pcs.mat'));
      output_file = 'end_effector_position_planar_pcs_sorosim.mat';
   case 2
      load(fullfile(script_dir, 'system_spatial_pcs.mat'));
      output_file = 'end_effector_position_spatial_pcs_sorosim.mat';
   case 3
      load(fullfile(script_dir, 'system_complex_gvs.mat'));
      output_file = 'end_effector_position_complex_gvs_sorosim.mat';
   otherwise
      load(fullfile(script_dir, 'system_tendon_driven_gvs.mat'));
      output_file = 'end_effector_position_tendon_driven_gvs_sorosim.mat';
end

% return
S1.PlotParameters.CameraPosition = [0 -6.235382907247957 0];
S1.PlotParameters.CameraTarget = [0 0 0];
S1.PlotParameters.CameraUpVector = [0 0 1];

% Simulation seettings
tmax                    = 3;
h                       = 0.0001;
odetype                 = 'ode45'; 
global gv;
gv.tmax                 = tmax;
qqd0                    = zeros(2*S1.ndof,1);

Npoints                     = 10;
X_inc                       = 1/Npoints;
X_new                       = [X_inc:X_inc:1];

S1.CVTwists{1}(2).Xadd      = linspace(0.1,1,10)';
S1.CVTwists{1}(3).Xadd      = linspace(0.1,1,10)';

Location                    = [1 4 5 7 8 9 10 11 13 14 16 19 20 22 23 24 25 26 28 29 31];
% S1                      = S1.Update;

% S1.CVTwists{1}(2).Xadd      = X_new;
% S1.CVTwists{1}(3).Xadd      = X_new;
% S1                          = S1.Update;

% S1.CVTwists{1}(2).Xs = [0:0.01:1];
% S1.CVTwists{1}(3).Xs = [0:0.01:1];
% S1.CVTwists{1}(2).Ws = [0.01/2 0.01*ones(1,99) 0.01/2];
% S1.CVTwists{1}(2).nip = 101;
% S1.CVTwists{1}(3).Ws = [0.01/2 0.01*ones(1,99) 0.01/2];
% S1.CVTwists{1}(3).nip = 101;
% S1.CVTwists{1}(2).UpdatePreCompute();
% S1.CVTwists{1}(3).UpdatePreCompute();

tic

[t,qqd] = dynamics(S1,qqd0,odetype,h);

% S1.plotqqd(t,qqd)
time_comp = toc;


fprintf("Computation time: %.6f s\n", time_comp);

%%


Pos_EE_all                  = [];
Data_All                    = [];
kk                          = 1;        % reduce the size of the data
for i=1:kk:length(t)    
    q_here                  = qqd(i,1:end/2);
    g_all                   = FwdKinematics(S1,q_here);
    Pos_all                 = [g_all(1:4:end-3,4) g_all(2:4:end-2,4) g_all(3:4:end-1,4)];
    Pos_Points              = Pos_all(Location,:);
    Data_here               = [Pos_Points(:,1)' Pos_Points(:,2)' Pos_Points(:,3)'];
    Data_All                = [Data_All;Data_here];
    g_EE                    = g_all(end-3:end,end-3:end);
    Pos_EE                  = g_EE(1:3,4);
    Pos_EE_all              = [Pos_EE_all Pos_EE];
end

headers = {'time', ...
           'x_0.00m', 'x_0.03m', 'x_0.06m', 'x_0.09m', 'x_0.12m', 'x_0.15m', 'x_0.18m', 'x_0.21m', 'x_0.24m', 'x_0.27m', 'x_0.30m', 'x_0.33m', 'x_0.36m', 'x_0.39m', 'x_0.42m', 'x_0.45m', 'x_0.48m', 'x_0.51m', 'x_0.54m', 'x_0.57m', 'x_0.60m', ...
           'y_0.00m', 'y_0.03m', 'y_0.06m', 'y_0.09m', 'y_0.12m', 'y_0.15m', 'y_0.18m', 'y_0.21m', 'y_0.24m', 'y_0.27m', 'y_0.30m', 'y_0.33m', 'y_0.36m', 'y_0.39m', 'y_0.42m', 'y_0.45m', 'y_0.48m', 'y_0.51m', 'y_0.54m', 'y_0.57m', 'y_0.60m', ...
           'z_0.00m', 'z_0.03m', 'z_0.06m', 'z_0.09m', 'z_0.12m', 'z_0.15m', 'z_0.18m', 'z_0.21m', 'z_0.24m', 'z_0.27m', 'z_0.30m', 'z_0.33m', 'z_0.36m', 'z_0.39m', 'z_0.42m', 'z_0.45m', 'z_0.48m', 'z_0.51m', 'z_0.54m', 'z_0.57m', 'z_0.60m'};

headers2 = [{'time'}, arrayfun(@(i) sprintf('q_{%d}', i), 1: size(qqd,2)/2, 'UniformOutput', false)];


T = array2table([t, Data_All], 'VariableNames', headers);
T2 = array2table([t, qqd(:,1:end/2)], 'VariableNames', headers2);

switch Case
   case 1
      writetable(T, 'Positions_21_planar_pcs_sorosim.xlsx');
      writetable(T2, 'Vector_q_planar_pcs_sorosim.xlsx');
   case 2
      writetable(T, 'Positions_21_spatial_pcs_sorosim.xlsx');
      writetable(T2, 'Vector_q_spatial_pcs_sorosim.xlsx');
   case 3
      writetable(T, 'Positions_21_complex_gvs_sorosim.xlsx');
      writetable(T2, 'Vector_q_complex_gvs_sorosim.xlsx');
    otherwise
      writetable(T, 'Positions_21_tendon_driven_gvs_sorosim.xlsx');
      writetable(T2, 'Vector_q_tendon_driven_gvs_sorosim.xlsx');
end

if ~exist(data_dir, 'dir')
    mkdir(data_dir);
end
save(fullfile(output_file), 't', 'Pos_EE_all');

return

%%

plot(t,Pos_EE_all(1,:),'LineWidth',3,'Color', colors(1,:));hold on;grid on;
plot(t,Pos_EE_all(2,:),'LineWidth',3,'Color', colors(2,:));hold on;grid on;
plot(t,Pos_EE_all(3,:),'LineWidth',3,'Color', colors(3,:));hold on;grid on;
xlabel('Time $(\mathrm{s})$','Interpreter','latex','FontName','Times New Roman','FontSize',FontLabels);
ylabel('Tip Coordinates $(\mathrm{m})$','Interpreter','latex','FontName','Times New Roman','FontSize',FontLabels);

legend({'$x_t$ (SoRoSim)', '$y_t$ (SoRoSim)','$z_t$ (SoRoSim)'}, ...
        'Interpreter','latex', ...
        'Location','north', ...
        'Orientation','horizontal', ...
        'NumColumns',3);




