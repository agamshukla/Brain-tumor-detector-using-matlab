clc; clear; close all;

%% 1. Setup Paths
trainFolder = fullfile('dataset', 'Training');
testFolder  = fullfile('dataset', 'Testing');
scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir), scriptDir = pwd; end
outputDir = fullfile(scriptDir, 'outputs');
[ok, msg] = mkdir(outputDir);
if ~ok, error('Could not create outputs folder: %s', msg); end

validExts = {'.jpg', '.jpeg', '.png', '.bmp'};

% Recursively find all files in Training and Testing
trainFiles = dir(fullfile(trainFolder, '**', '*.*'));
testFiles  = dir(fullfile(testFolder,  '**', '*.*'));

% Combine file list with source tag: 1 = from Training, 0 = from Testing
allFiles  = [trainFiles; testFiles];
fromTrain = [true(length(trainFiles), 1); false(length(testFiles), 1)];

%% 2. Preprocess Images & Extract Features
fileNames    = {};
subTypes     = {};
meanVals     = [];
stdVals      = [];
p95Vals      = [];
brightRatios = [];
labels       = []; % 1 = Tumor, 0 = Non-Tumor

sampleCaptured = false;

for k = 1:length(allFiles)
    if allFiles(k).isdir, continue; end
    [~, ~, ext] = fileparts(allFiles(k).name);
    if ~ismember(lower(ext), validExts), continue; end

    % Determine class label from parent subfolder name
    [~, parentName] = fileparts(allFiles(k).folder);
    pLower = lower(parentName);

    if contains(pLower, 'no') || contains(pLower, 'non') || contains(pLower, 'normal') || contains(pLower, 'healthy')
        lbl = 0; % Non-Tumor (catches notumor / no_tumor anywhere)
    elseif ~fromTrain(k) && strcmp(pLower, 'testing')
        lbl = 0; % Images placed directly inside Testing/ are Non-Tumor
    else
        lbl = 1; % Tumor subtypes (glioma, meningioma, pituitary, etc.)
    end

    % Read image
    imgPath = fullfile(allFiles(k).folder, allFiles(k).name);
    rawImg  = imread(imgPath);

    % Grayscale & double matrix conversion (handles RGB, RGBA, and grayscale)
    if size(rawImg, 3) >= 3
        grayImg = 0.2989 * double(rawImg(:,:,1)) + ...
                  0.5870 * double(rawImg(:,:,2)) + ...
                  0.1140 * double(rawImg(:,:,3));
    else
        grayImg = double(rawImg);
    end

    % Min-Max Normalization to [0, 1]
    minPix  = min(grayImg(:));
    maxPix  = max(grayImg(:));
    normImg = (grayImg - minPix) / (maxPix - minPix + eps);

    % Feature Extraction (mean, std, 95th percentile intensity, bright ratio)
    mVal = mean(normImg(:));
    sVal = std(normImg(:));
    sortedPix = sort(normImg(:));
    p95  = sortedPix(round(0.95 * end));
    bRat = sum(normImg(:) > 0.60) / numel(normImg);

    % Threshold-Based Segmentation
    thresh = mVal + 1.5 * sVal;
    segImg = normImg > thresh;

    % Store features
    fileNames{end+1, 1}    = allFiles(k).name; %#ok<SAGROW>
    subTypes{end+1, 1}     = parentName;       %#ok<SAGROW>
    meanVals(end+1, 1)     = mVal;             %#ok<SAGROW>
    stdVals(end+1, 1)      = sVal;             %#ok<SAGROW>
    p95Vals(end+1, 1)      = p95;              %#ok<SAGROW>
    brightRatios(end+1, 1) = bRat;             %#ok<SAGROW>
    labels(end+1, 1)       = lbl;              %#ok<SAGROW>

    % Save one tumor image for 2D & 3D report plots
    if lbl == 1 && ~sampleCaptured
        sampleRaw  = rawImg;
        sampleNorm = normImg;
        sampleSeg  = segImg;
        sampleType = parentName;
        sampleCaptured = true;
    end
end

%% 3. Verify Class Counts
nTumor    = sum(labels == 1);
nNonTumor = sum(labels == 0);
fprintf('Total images processed: %d\n', length(labels));
fprintf('  -> Tumor (1):     %d\n', nTumor);
fprintf('  -> Non-Tumor (0): %d\n', nNonTumor);

if nTumor == 0 || nNonTumor == 0
    error('One class has 0 images! Check your folder names inside dataset/Training and dataset/Testing.');
end

%% 4. Stratified 80% Train / 20% Test Split (Both Classes in Both Sets)
featureTable = table(fileNames, subTypes, meanVals, stdVals, p95Vals, brightRatios, labels, ...
    'VariableNames', {'FileName', 'SubType', 'MeanIntensity', 'StdIntensity', 'P95Intensity', 'BrightPixelRatio', 'Label'});

rng(42); % Reproducible split
idxT  = find(labels == 1);
idxNT = find(labels == 0);

% Shuffle both classes
idxT  = idxT(randperm(length(idxT)));
idxNT = idxNT(randperm(length(idxNT)));

% Optional: Balance classes if tumor count is much higher than non-tumor
minCount = min(length(idxT), length(idxNT));
idxT  = idxT(1:minCount);
idxNT = idxNT(1:minCount);

% 80/20 split per class
splitIdx = round(0.8 * minCount);
trainIdx = [idxT(1:splitIdx); idxNT(1:splitIdx)];
testIdx  = [idxT(splitIdx+1:end); idxNT(splitIdx+1:end)];

% Shuffle final train and test tables
trainTable = featureTable(trainIdx(randperm(length(trainIdx))), :);
testTable  = featureTable(testIdx(randperm(length(testIdx))), :);

fprintf('Balanced Split Created -> Train: %d images | Test: %d images\n', height(trainTable), height(testTable));

%% 5. Generate Plots (Original, Processed, Segmented & 3D Intensity)
fig1 = figure('Name', 'MRI Preprocessing', 'Position', [100 100 1100 350]);
subplot(1,3,1); imshow(sampleRaw);      title(['Original (' sampleType ')']);
subplot(1,3,2); imshow(sampleNorm, []); title('Grayscale & Normalized');
subplot(1,3,3); imshow(sampleSeg);      title('Threshold Segmented');
saveas(fig1, fullfile(outputDir, 'preprocessing_comparison.png'));

fig2 = figure('Name', '3D Intensity Plot', 'Position', [150 150 700 500]);
surf(sampleNorm(1:4:end, 1:4:end), 'EdgeColor', 'none');
colormap('jet'); colorbar;
title(['3D Pixel Intensity Surface (' sampleType ')']);
xlabel('X (Pixels)'); ylabel('Y (Pixels)'); zlabel('Normalized Intensity');
view(-35, 45);
saveas(fig2, fullfile(outputDir, 'intensity_3d_plot.png'));

%% 6. Save Outputs for Person 2 & Person 3
save(fullfile(outputDir, 'mri_dataset_split.mat'), 'trainTable', 'testTable', 'featureTable');
writetable(trainTable, fullfile(outputDir, 'train_features.csv'));
writetable(testTable,  fullfile(outputDir, 'test_features.csv'));

disp('All files saved in outputs/ folder.');