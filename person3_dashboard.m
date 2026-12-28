clc; clear; close all;

%% 1. Load Person 2's Classification Results
scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir), scriptDir = pwd; end
outputDir = fullfile(scriptDir, 'outputs');

load(fullfile(outputDir, 'classification_results.mat'), ...
    'actual', 'predicted', 'S', 'mu', 'sigma', 'w1', 'w2', 'T');

%% 2. Custom Confusion Matrix Counts (No Toolbox Required)
TP = sum((actual == 1) & (predicted == 1));
TN = sum((actual == 0) & (predicted == 0));
FP = sum((actual == 0) & (predicted == 1));
FN = sum((actual == 1) & (predicted == 0));
Total = TP + TN + FP + FN;

%% 3. Calculate Evaluation Metrics
accuracy    = (TP + TN) / Total;
precision   = TP / (TP + FP + eps);
recall      = TP / (TP + FN + eps);
specificity = TN / (TN + FP + eps);
f1_score    = 2 * (precision * recall) / (precision + recall + eps);

metricsTable = table( ...
    {'Accuracy'; 'Precision'; 'Recall (Sensitivity)'; 'Specificity'; 'F1 Score'}, ...
    [accuracy; precision; recall; specificity; f1_score] * 100, ...
    'VariableNames', {'Metric', 'Percentage'});

fprintf('\n=== CONFUSION MATRIX COUNTS (N = %d) ===\n', Total);
fprintf('TP: %d | TN: %d | FP: %d | FN: %d\n\n', TP, TN, FP, FN);
disp(metricsTable);

writetable(metricsTable, fullfile(outputDir, 'performance_metrics.csv'));

%% 4. Plot 1: Custom Confusion Matrix (Slide 13)
cm = [TN, FP; FN, TP];
cmLabels = {'TN', 'FP'; 'FN', 'TP'};

figCM = figure('Name', 'Custom Confusion Matrix', 'Position', [100 100 620 520]);
try theme(figCM, 'light'); catch, set(figCM, 'Color', 'w'); end

imagesc(cm);
colormap(flipud(bone));
colorbar;
axis square;

set(gca, 'XTick', [1 2], 'XTickLabel', {'Predicted: No Tumor (0)', 'Predicted: Tumor (1)'}, ...
         'YTick', [1 2], 'YTickLabel', {'Actual: No Tumor (0)', 'Actual: Tumor (1)'}, ...
         'FontSize', 10, 'FontWeight', 'bold');
title(sprintf('Custom Confusion Matrix (Accuracy = %.2f%%)', accuracy * 100), 'FontSize', 12);

midVal = mean([min(cm(:)), max(cm(:))]);
for r = 1:2
    for c = 1:2
        txtColor = 'k';
        if cm(r,c) > midVal, txtColor = 'w'; end
        pct = 100 * cm(r,c) / Total;
        text(c, r, sprintf('%s\n%d\n(%.1f%%)', cmLabels{r,c}, cm(r,c), pct), ...
            'HorizontalAlignment', 'center', 'FontSize', 12, ...
            'FontWeight', 'bold', 'Color', txtColor);
    end
end

exportgraphics(figCM, fullfile(outputDir, 'confusion_matrix.png'), 'Resolution', 300);

%% 5. Plot 2: Final Accuracy Dashboard (Slide 14)
figDash = figure('Name', 'Performance Dashboard', 'Position', [80 60 1250 720]);
try theme(figDash, 'light'); catch, set(figDash, 'Color', 'w'); end

% Panel 1: Classification Metrics Bar Chart
subplot(2,2,1);
mVals = [accuracy, precision, recall, specificity, f1_score] * 100;
b1 = bar(mVals, 'FaceColor', [0.15 0.45 0.75]);
ylim([0 112]);
set(gca, 'XTickLabel', {'Acc', 'Prec', 'Recall', 'Spec', 'F1'}, 'FontSize', 10);
ylabel('Percentage (%)');
title('Performance Metrics Summary');
grid on;
for k = 1:length(mVals)
    text(k, mVals(k) + 3, sprintf('%.1f%%', mVals(k)), ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 9);
end

% Panel 2: TP / TN / FP / FN Breakdown
subplot(2,2,2);
counts = [TP, TN, FP, FN];
b2 = bar(counts, 'FaceColor', 'flat');
b2.CData = [0.20 0.65 0.35; 0.25 0.55 0.80; 0.85 0.35 0.25; 0.90 0.60 0.15];
set(gca, 'XTickLabel', {'TP', 'TN', 'FP', 'FN'}, 'FontSize', 10);
ylabel('Number of MRI Scans');
title('Prediction Outcome Breakdown');
grid on;
for k = 1:length(counts)
    text(k, counts(k) + max(counts)*0.03, num2str(counts(k)), ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 9);
end

% Panel 3: Score Separation vs. Threshold
subplot(2,2,3);
idxNT = find(actual == 0);
idxT  = find(actual == 1);
scatter(1:length(idxNT), S(idxNT), 12, [0.20 0.50 0.85], 'filled', 'MarkerFaceAlpha', 0.6);
hold on;
scatter(1:length(idxT), S(idxT), 12, [0.85 0.25 0.20], 'filled', 'MarkerFaceAlpha', 0.6);
yline(T, '--k', sprintf('Threshold T = %.3f', T), 'LineWidth', 1.8);
xlabel('Sample Index (per class)');
ylabel('Classification Score (S)');
title('Class Scores vs. Decision Threshold');
legend('Actual Non-Tumor', 'Actual Tumor', 'Location', 'best');
grid on;

% Panel 4: Feature Space & Linear Decision Boundary
subplot(2,2,4);
scatter(mu(idxNT), sigma(idxNT), 14, [0.20 0.50 0.85], 'filled', 'MarkerFaceAlpha', 0.55);
hold on;
scatter(mu(idxT), sigma(idxT), 14, [0.85 0.25 0.20], 'filled', 'MarkerFaceAlpha', 0.55);
muLine = linspace(min(mu), max(mu), 100);
sigmaBoundary = (T - w1 * muLine) / w2;
plot(muLine, sigmaBoundary, '--k', 'LineWidth', 1.8);
xlabel('Mean Intensity (\mu)');
ylabel('Standard Deviation (\sigma)');
title('Feature Space & Decision Boundary');
legend('Non-Tumor', 'Tumor', 'w_1\mu + w_2\sigma = T', 'Location', 'best');
ylim([max(0, min(sigma)-0.05), max(sigma)+0.05]);
grid on;

sgtitle('Brain Tumor Detection — Performance Evaluation Dashboard', 'FontSize', 14, 'FontWeight', 'bold');
exportgraphics(figDash, fullfile(outputDir, 'accuracy_dashboard.png'), 'Resolution', 300);

disp('Saved confusion_matrix.png and accuracy_dashboard.png in outputs/');