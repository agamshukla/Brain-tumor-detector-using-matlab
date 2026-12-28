clc; clear; close all;

scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir), scriptDir = pwd; end
outputDir = fullfile(scriptDir, 'outputs');
load(fullfile(outputDir, 'mri_dataset_split.mat'), 'trainTable', 'testTable');
%% MATHEMATICAL CLASSIFICATION MODEL

% Extract features from testing dataset
mu = testTable.MeanIntensity;
sigma = testTable.StdIntensity;
actual = testTable.Label;

N = length(mu);

if N == 0
    error('Testing dataset is empty.');
end

% Assign weights
w1 = 0.4;
w2 = 0.6;

% Calculate classification threshold from training data
S_train = w1 .* trainTable.MeanIntensity + w2 .* trainTable.StdIntensity;
meanTumor_train   = mean(S_train(trainTable.Label == 1));
meanNoTumor_train = mean(S_train(trainTable.Label == 0));

% Optimal midpoint threshold
T = 0.5 * (meanTumor_train + meanNoTumor_train);
tumorIsLower = (meanTumor_train < meanNoTumor_train);

fprintf('Training Mean Score -> Tumor: %.4f | Non-Tumor: %.4f | Threshold T: %.4f\n', ...
    meanTumor_train, meanNoTumor_train, T);

% Calculate mathematical classification score on test data
S = w1 .* mu + w2 .* sigma;

% Initialize predicted class
predicted = zeros(N, 1);

% Classify MRI samples using data-driven direction
for i = 1:N
    if tumorIsLower
        predicted(i) = double(S(i) <= T);  % Lower score = Tumor (1)
    else
        predicted(i) = double(S(i) >= T);  % Higher score = Tumor (1)
    end
end
%% SYMBOLIC MATHEMATICAL MODELLING

syms M_sym SD_sym

% Classification equation
S_sym = (2/5)*M_sym + (3/5)*SD_sym;

% Threshold
T_sym = sym(round(T, 4));

% Decision boundary
decision_boundary = solve(S_sym == T_sym, SD_sym);

% Partial derivatives
dS_dM = diff(S_sym, M_sym);
dS_dSD = diff(S_sym, SD_sym);

% Substitute first MRI sample values
first_sample_score = subs(S_sym, ...
    [M_sym, SD_sym], [mu(1), sigma(1)]);

disp('SYMBOLIC MATHEMATICAL RESULTS');
disp(S_sym);
disp(decision_boundary);
disp(dS_dM);
disp(dS_dSD);
disp(double(first_sample_score));

%% FEATURE SMOOTHING USING DIFFERENTIAL EQUATION

syms y(t)

% Differential equation
ode = 2*diff(y,t) + y == S(1);

% Initial condition
condition = y(0) == 0;

% Solve differential equation
smooth_solution = dsolve(ode, condition);

disp('FEATURE SMOOTHING SOLUTION:');
disp(smooth_solution);

% Numerical conversion
smooth_function = matlabFunction(smooth_solution);

time = linspace(0,10,200);
smooth_score = smooth_function(time);

% Plot smoothed score
figure;

plot(time, smooth_score, 'LineWidth', 2);
hold on;

yline(T, '--r', 'Threshold');

xlabel('Time');
ylabel('Smoothed Classification Score');
title('Feature Smoothing Using Differential Equation');

grid on;
legend('Smoothed Score','Threshold');

%% DISPLAY CLASSIFICATION RESULTS

disp('MRI CLASSIFICATION RESULTS');

for i = 1:N

    if predicted(i) == 1
        className = 'Tumor';
    else
        className = 'No Tumor';
    end

    fprintf('MRI Sample %d | Score: %.4f | Prediction: %s\n', ...
        i, S(i), className);

end

%% CLASSIFICATION SCORE GRAPH

figure;

bar(S);
hold on;

yline(T, '--r', 'Threshold');

xlabel('MRI Sample Number');
ylabel('Classification Score');
title('Mathematical Classification Scores');

grid on;

%% CREATE CLASSIFICATION RESULTS TABLE

MRI_Image = string(testTable.FileName);

Results = table( ...
    MRI_Image, ...
    mu, ...
    sigma, ...
    S, ...
    actual, ...
    predicted, ...
    'VariableNames', { ...
    'MRI_Image', ...
    'Mean_Intensity', ...
    'Standard_Deviation', ...
    'Score', ...
    'Actual_Class', ...
    'Predicted_Class'});

disp(Results);

%% SAVE CLASSIFICATION OUTPUTS

save(fullfile(outputDir,'classification_results.mat'), ...
    'mu','sigma','actual','predicted','S', ...
    'w1','w2','T','Results');

writetable(Results, ...
    fullfile(outputDir,'classification_results.csv'));

disp('Mathematical classification completed successfully.');
save(fullfile(outputDir,'classification_results.mat'), ...
    'mu','sigma','actual','predicted','S', ...
    'w1','w2','T','tumorIsLower','Results');
