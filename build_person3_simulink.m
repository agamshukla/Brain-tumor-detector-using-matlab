clc; clear; close all;

%% 1. Load Person 2's Results & Pick Clear Demo Samples
scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir), scriptDir = pwd; end
outputDir = fullfile(scriptDir, 'outputs');

load(fullfile(outputDir, 'classification_results.mat'), ...
    'mu', 'sigma', 'S', 'actual', 'predicted', 'w1', 'w2', 'T', 'tumorIsLower');

% Pick one clear Tumor sample and one clear Non-Tumor sample away from the boundary
if tumorIsLower
    tIdx  = find(actual == 1 & predicted == 1 & S < T - 0.04, 1);
    ntIdx = find(actual == 0 & predicted == 0 & S > T + 0.06, 1);
else
    tIdx  = find(actual == 1 & predicted == 1 & S > T + 0.06, 1);
    ntIdx = find(actual == 0 & predicted == 0 & S < T - 0.04, 1);
end
if isempty(tIdx),  tIdx  = find(actual == 1 & predicted == 1, 1); end
if isempty(ntIdx), ntIdx = find(actual == 0 & predicted == 0, 1); end

% Load Tumor sample into base workspace by default
assignin('base', 'sample_mu',    mu(tIdx));
assignin('base', 'sample_sigma', sigma(tIdx));
assignin('base', 'tIdx',         tIdx);
assignin('base', 'ntIdx',        ntIdx);
assignin('base', 'mu',           mu);
assignin('base', 'sigma',        sigma);

fprintf('Default Tumor Sample #%d     -> mu = %.4f, sigma = %.4f, Score S = %.4f (T = %.4f)\n', ...
    tIdx, mu(tIdx), sigma(tIdx), S(tIdx), T);
fprintf('Reference Non-Tumor Sample #%d -> mu = %.4f, sigma = %.4f, Score S = %.4f (T = %.4f)\n', ...
    ntIdx, mu(ntIdx), sigma(ntIdx), S(ntIdx), T);

%% 2. Create & Configure Simulink Model
modelName = 'BrainTumor_System';
if bdIsLoaded(modelName), close_system(modelName, 0); end
if exist([modelName '.slx'], 'file'), delete([modelName '.slx']); end

new_system(modelName);
open_system(modelName);
set_param(modelName, 'StopTime', '10', 'Solver', 'ode45');

% --- Stage 1: Inputs & MATLAB Function Block ---
add_block('simulink/Sources/Constant', [modelName '/Mean_Intensity'], ...
    'Value', 'sample_mu', 'Position', [40 70 120 100]);
add_block('simulink/Sources/Constant', [modelName '/Std_Intensity'], ...
    'Value', 'sample_sigma', 'Position', [40 140 120 170]);

add_block('simulink/User-Defined Functions/MATLAB Function', ...
    [modelName '/Score_Calculator'], 'Position', [190 80 315 160]);

rt = sfroot;
ch = rt.find('-isa', 'Stateflow.EMChart', 'Path', [modelName '/Score_Calculator']);
ch.Script = sprintf([ ...
    'function S = fcn(mu, sigma)\n' ...
    '%% Person 2 mathematical classification score\n' ...
    'w1 = %.4f;\n' ...
    'w2 = %.4f;\n' ...
    'S = w1 * mu + w2 * sigma;\n' ...
    'end'], w1, w2);

% --- Stage 2: Feature-Smoothing ODE (2*dy/dt + y = S  =>  dy/dt = 0.5*(S - y)) ---
add_block('simulink/Math Operations/Sum', [modelName '/ODE_Sum'], ...
    'Inputs', '|+-', 'Position', [385 105 415 135]);
add_block('simulink/Math Operations/Gain', [modelName '/ODE_Gain'], ...
    'Gain', '0.5', 'Position', [460 105 510 135]);
add_block('simulink/Continuous/Integrator', [modelName '/ODE_Integrator'], ...
    'InitialCondition', '0', 'Position', [560 105 600 135]);

% --- Stage 3: Data-Driven Classification Switch ---
add_block('simulink/Sources/Constant', [modelName '/Tumor_Label'], ...
    'Value', '1', 'Position', [635 35 675 65]);
add_block('simulink/Sources/Constant', [modelName '/NoTumor_Label'], ...
    'Value', '0', 'Position', [635 180 675 210]);
add_block('simulink/Signal Routing/Switch', [modelName '/Classifier_Switch'], ...
    'Criteria', 'u2 >= Threshold', 'Threshold', sprintf('%.4f', T), ...
    'Position', [735 90 780 150]);

% --- Stage 4: Display, Threshold Overlay & Scope Blocks ---
add_block('simulink/Sources/Constant', [modelName '/Threshold_Ref'], ...
    'Value', sprintf('%.4f', T), 'Position', [555 275 605 305]);
add_block('simulink/Signal Routing/Mux', [modelName '/Scope_Mux'], ...
    'Inputs', '2', 'Position', [665 245 675 295]);
add_block('simulink/Sinks/Scope', [modelName '/Smoothed_Score_Scope'], ...
    'Position', [735 252 775 288]);

add_block('simulink/Sinks/Display', [modelName '/Prediction_Display'], ...
    'Position', [855 105 945 135]);
add_block('simulink/Sinks/Scope', [modelName '/Classification_Scope'], ...
    'Position', [880 185 920 220]);

%% 3. Wire All Blocks
add_line(modelName, 'Mean_Intensity/1',    'Score_Calculator/1',     'autorouting', 'on');
add_line(modelName, 'Std_Intensity/1',     'Score_Calculator/2',     'autorouting', 'on');
add_line(modelName, 'Score_Calculator/1',  'ODE_Sum/1',              'autorouting', 'on');
add_line(modelName, 'ODE_Sum/1',           'ODE_Gain/1',             'autorouting', 'on');
add_line(modelName, 'ODE_Gain/1',          'ODE_Integrator/1',       'autorouting', 'on');
add_line(modelName, 'ODE_Integrator/1',    'ODE_Sum/2',              'autorouting', 'on');
add_line(modelName, 'ODE_Integrator/1',    'Classifier_Switch/2',    'autorouting', 'on');

% Wire Switch ports according to data-driven direction
if tumorIsLower
    % u2 >= T -> No Tumor (0) | u2 < T -> Tumor (1)
    add_line(modelName, 'NoTumor_Label/1', 'Classifier_Switch/1', 'autorouting', 'on');
    add_line(modelName, 'Tumor_Label/1',   'Classifier_Switch/3', 'autorouting', 'on');
else
    % u2 >= T -> Tumor (1) | u2 < T -> No Tumor (0)
    add_line(modelName, 'Tumor_Label/1',   'Classifier_Switch/1', 'autorouting', 'on');
    add_line(modelName, 'NoTumor_Label/1', 'Classifier_Switch/3', 'autorouting', 'on');
end

add_line(modelName, 'ODE_Integrator/1',    'Scope_Mux/1',            'autorouting', 'on');
add_line(modelName, 'Threshold_Ref/1',     'Scope_Mux/2',            'autorouting', 'on');
add_line(modelName, 'Scope_Mux/1',         'Smoothed_Score_Scope/1', 'autorouting', 'on');
add_line(modelName, 'Classifier_Switch/1', 'Prediction_Display/1',   'autorouting', 'on');
add_line(modelName, 'Classifier_Switch/1', 'Classification_Scope/1', 'autorouting', 'on');

save_system(modelName);
disp('BrainTumor_System.slx built and saved! Click Run inside Simulink to test.');