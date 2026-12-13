 %% SECOND PIPELINE (MODEL OPTIMIZATION and SELECTION)

%   Engine-grouped CV: cv_inner is built with cvpartition("CustomPartition", foldVector)
%   from the engine-level fold vectors. So, each fold holds 16 engines (208 alarm rows) and no engine is in two folds.
  
clc;
clear;
maxNumCompThreads(1);  %Single thread should be used for reproducibility
assert(maxNumCompThreads == 1, 'Not single-threaded.');
load TrainData1sfnr

%For Ablation Study of no preprocessing (using raw data)
%load TrainData1
%TrainData1sfnr=TrainData1(:,[1,2,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28]);
%ValidationData1sfnr=ValidationData1(:,[1,2,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28]);
%TestData1sfnr=TestData1(:,[1,2,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28]);

% Step1-Extract variables
predictorNames = TrainData1sfnr.Properties.VariableNames;
predictorNames = setdiff(predictorNames, {'Engine_ID', 'Time','TTF','RUL'},'stable');

X = TrainData1sfnr(:, predictorNames);
Y = TrainData1sfnr.RUL;

classOrder = ["alarm","warning","normal"];
Y = categorical(lower(string(Y)), classOrder);

groups = TrainData1sfnr.Engine_ID; % Create group vector
TTF = TrainData1sfnr.TTF;

% Step2-Create GROUP-AWARE CV
uniqueEngines = unique(groups);

% Create engine-grouped inner CV partition (used by Bayesian optimization),
% so that all observations of the same engine stay in the same fold
rng(100,"twister");
cv_inner = cvpartition(numel(uniqueEngines), 'KFold', 5);

cvInnerIndices = zeros(size(groups));
for i = 1:cv_inner.NumTestSets
    testEngines = uniqueEngines(test(cv_inner, i));
    % Engine-to-observation mapping
    cvInnerIndices(ismember(groups, testEngines)) = i;
end
% Final engine-grouped inner CV
cv_inner = cvpartition("CustomPartition", cvInnerIndices);   % Keep the engine-level folds as they are
assert(all(arrayfun(@(k) isempty(intersect(groups(test(cv_inner,k)), groups(training(cv_inner,k)))), 1:cv_inner.NumTestSets)), ...
    'cv_inner is not engine-disjoint');

% Step3-Define custom F1 evaluation function
% Already defined as alarmF1Loss.m 

%% STEP 4A - Train Ensemble Bag (Global Bayesian Hyperparameter optimization + Group-Aware CV) on Training Data

% Define related COST matrix (Coming from first pipeline, Stage 1)
costMatrix = [0 8 9;
              9  0  1;
              10  1  0];

% ABLATION-Without cost sensitive learning
%costMatrix = [0 1 1;
       %       1  0  1;
        %      1  1  0];

% Global Bayesian optimization for AlarmF1Loss
%Bag
optimVars = [
    optimizableVariable('NumLearningCycles',[10 500],'Type','integer')
    optimizableVariable('MaxNumSplits',[400 16678],'Type','integer') % 16678 is MaxNumSplits for Raw Training Data (Total rows-1)
    optimizableVariable('MinLeafSize',[1 20],'Type','integer')
    optimizableVariable('NumVariablesToSample',[1 20],'Type','integer') % [20 = bagging (Stage 1 preset), ~4 = random forest; chosen by inner CV
];
  
% BO starts at the Stage 1 preset (Classification Learner Bagged Trees: 30 cycles, MaxNumSplits n-1, leaf 1, all 20 predictors)
X0 = initialPoints(optimVars, struct('NumLearningCycles', 30, 'MaxNumSplits', height(X) - 1, 'MinLeafSize', 1, ...
    'NumVariablesToSample', 20), 3, 1);   % preset 20 = all predictors, nRand = 3 and seed = 1 provides preset first, then 3 reproducible random

rng(42)

ObjFcn = @(params) ensembleObjectiveFcn1(params, X, Y, costMatrix, cv_inner);
rng(10,"twister");
resultsBO = bayesopt(ObjFcn, optimVars, 'InitialX', X0, ...
    'MaxObjectiveEvaluations', 50, ...
    'IsObjectiveDeterministic', true,...
    'AcquisitionFunctionName','expected-improvement-plus', ...
    'Verbose',1, ...
    'UseParallel', false);


function objective = ensembleObjectiveFcn1(params, X, Y, costMatrix, cv_inner)
maxNumCompThreads(1);   % single thread inside the objective (also on parallel workers)
Ypred = Y;
Ypred(:) = missing;

    for i = 1:cv_inner.NumTestSets

        % fold-specific deterministic seed
        rng(1000 + i,"twister");

        trainIdx = training(cv_inner, i);
        testIdx  = test(cv_inner, i);
        
        t = templateTree( ...
    'MaxNumSplits', params.MaxNumSplits, ...
    'MinLeafSize', params.MinLeafSize, ...
    'NumVariablesToSample', params.NumVariablesToSample);

        model = fitcensemble( ...
            X(trainIdx,:), Y(trainIdx), ...
            'Method','Bag', ...
            'Learners', t, ...
            'NumLearningCycles', params.NumLearningCycles, ...
            'Cost', costMatrix ...
        );
        
        Ypred(testIdx) = predict(model, X(testIdx,:));
    end


    % Minimize F1
    objective = alarmF1Loss(Y, Ypred);

end
 
%% STEP 5A - FINAL MODEL WITH NEW PARAMETERS AND FINAL COST MATRIX SELECTION ON VALIDATION DATA

%Take best hyperparameters
%OPTION1: Automatic calculation with using STEP 4A
%bestParams_ens = resultsBO.XAtMinObjective;

%OPTION2: MANUEL calculation without using STEP 4A 
bestParams_ens.NumLearningCycles=272;
bestParams_ens.MaxNumSplits=15174;
bestParams_ens.MinLeafSize=1;
bestParams_ens.NumVariablesToSample=5;
costMatrix = [0 9 10;
              8  0  1;
              9  1  0];

% Without Bayesian Optimization the model parameters coming from classificationLearner App. are:
%bestParams_ens.NumLearningCycles=30;
%bestParams_ens.MaxNumSplits=15878;
%bestParams_ens.MinLeafSize=1;
%bestParams_ens.NumVariablesToSample=20;

% Without cost sensitive learning the model optimized parameters are:
%bestParams_ens.NumLearningCycles=301;
%bestParams_ens.MaxNumSplits=10904;
%bestParams_ens.MinLeafSize=1;
%bestParams_ens.NumVariablesToSample=15;

% Without preprocessing the model optimized parameters are:
%bestParams_ens.NumLearningCycles=206;
%bestParams_ens.MaxNumSplits=15885;
%bestParams_ens.MinLeafSize=1;
%bestParams_ens.NumVariablesToSample=5;


% STEP 5A1-Train FINAL model (FULL DATA)

t = templateTree( ...
    'MaxNumSplits', bestParams_ens.MaxNumSplits, ...
    'MinLeafSize', bestParams_ens.MinLeafSize, ...
    'NumVariablesToSample', bestParams_ens.NumVariablesToSample);

assert(maxNumCompThreads == 1, 'Not single-threaded.');
rng(999,"twister");

finalModel_ensb = fitcensemble( ...
    X, Y, ...
    'Method','Bag', ...
    'Learners', t, ...
    'NumLearningCycles', bestParams_ens.NumLearningCycles, ...
    'Cost', costMatrix ...
);

% This is our deployed model with initial cost matrix
disp(finalModel_ensb.ClassNames)
finalModel=finalModel_ensb;


% STEP 5A2 - COST MATRIX SELECTION ON VALIDATION DATA
% The final model of STEP 5A1 is retrained with each of the 5 Stage 1 cost matrices (same BO hyperparameters, same
% full training data, same seed 999). Each model predicts the validation data with predict (default labels, no
% thresholds); the cost matrix with the highest validation alarm F1 is selected and its model becomes finalModel.
% Retraining is needed: in fitcensemble the cost already enters the training (not only the prediction), so only
% changing finalModel.Cost after training would not give the same model.
% Tie rule: if several costs share the highest F1, the Stage 1 cost (costMatrix of STEP 4A) is kept when it is among
% them, otherwise the first one in the list.
costNames = {'7-8-9-10', '8-9-9-10', '9-10-9-10', '9-10-8-9', '9-10-7-8'};   % a-b-c-d = C(A,W)-C(A,N)-C(W,A)-C(N,A)
costList  = {[0 7 8; 9 0 1; 10 1 0], ...
             [0 8 9; 9 0 1; 10 1 0], ...
             [0 9 10; 9 0 1; 10 1 0], ...
             [0 9 10; 8 0 1; 9 1 0], ...
             [0 9 10; 7 0 1; 8 1 0]};
stage1Idx = find(cellfun(@(C) isequal(C, costMatrix), costList));   % Stage 1 cost used in STEPS 4A / 5A1 
assert(isscalar(stage1Idx),'costMatrix of STEP 4A is not one of the 5 Stage 1 cost matrices.');

Xval = ValidationData1sfnr(:, predictorNames);
Yval = categorical(lower(string(ValidationData1sfnr.RUL)), classOrder);

F1val = zeros(numel(costList), 1);
models_cost = cell(numel(costList), 1);
for c = 1:numel(costList)
    rng(999,"twister");                                  % same seed as STEP 5A1 -> the Stage 1 cost reproduces finalModel_ensb
    models_cost{c} = fitcensemble( ...
        X, Y, ...
        'Method','Bag', ...
        'Learners', t, ...                               % template of STEP 5A1 (BO hyperparameters)
        'NumLearningCycles', bestParams_ens.NumLearningCycles, ...
        'Cost', costList{c} ...
    );
    Yval_pred_c = categorical(predict(models_cost{c}, Xval), classOrder);
    F1val(c) = 1 - alarmF1Loss(Yval, Yval_pred_c);
end

% Check: the model retrained with the Stage 1 cost must equal the STEP 5A1 model (same data, seed, parameters)
if ~isequal(predict(models_cost{stage1Idx}, Xval), predict(finalModel_ensb, Xval))
    warning('Model with the Stage 1 cost does not reproduce finalModel_ensb of STEP 5A1 (check seed / threads).');
end

% Select the cost with the highest validation alarm F1 (tie rule above)
bestSet = find(F1val == max(F1val));
if ismember(stage1Idx, bestSet), bestCostIdx = stage1Idx; else, bestCostIdx = bestSet(1); end

CostTable = table(costNames', F1val, (1:numel(costList))' == stage1Idx, (1:numel(costList))' == bestCostIdx, ...
    'VariableNames', {'Cost', 'ValidationAlarmF1', 'Stage1Cost', 'Selected'});
disp(CostTable)
fprintf('Selected cost matrix: %s (validation alarm F1 = %.4f) | Stage 1 cost %s (validation alarm F1 = %.4f)\n', ...
    costNames{bestCostIdx}, F1val(bestCostIdx), costNames{stage1Idx}, F1val(stage1Idx));

% The selected cost and its model are used from here on (validation check below, STEP 6A / 6B thresholds, STEP 7)
costMatrix = costList{bestCostIdx};
finalModel_ensb = models_cost{bestCostIdx};

% This is our final deployed model
finalModel = finalModel_ensb;
disp('Cost matrix of the final model:'); disp(finalModel.Cost)
%save('finalModel_ensb.mat','finalModel_ensb','finalModel')
%load finalModel_ensb

% After this step for Ensemble Bagged, PASS TO STEP 6A,
% DO NOT PASS to following STEP 4B

%% STEP 4B-Train Ensemble Boosted (Global Bayesian Hyperparameter optimization + Group-Aware CV) on Training Data

% Define related COST matrix (Coming from first pipeline, Stage 1)
costMatrix = [0 9 10;
              8  0  1;
              9  1  0];

% Global Bayesian optimization for AlarmF1Loss
%AdaBoost
optimVars = [
    optimizableVariable('NumLearningCycles',[10 500],'Type','integer')
    optimizableVariable('LearnRate',[0.001 1],'Transform','log')
    optimizableVariable('MaxNumSplits',[2 100],'Type','integer')
    optimizableVariable('MinLeafSize',[1 20],'Type','integer')
];

% BO starts at the Stage 1 preset (Classification Learner Boosted Trees: 30 cycles, LR 0.1, 20 splits, leaf 1) + 3 random points
X0 = initialPoints(optimVars, struct('NumLearningCycles', 30, 'LearnRate', 0.1, 'MaxNumSplits', 20, 'MinLeafSize', 1), 3, 1);

rng(42)

ObjFcn = @(params) ensembleObjectiveFcn(params, X, Y, costMatrix, cv_inner);
rng(10,"twister");
resultsBO = bayesopt(ObjFcn, optimVars, 'InitialX', X0, ...   % preset + 3 random initial points
    'MaxObjectiveEvaluations', 50, ...
    'IsObjectiveDeterministic', true,...
    'AcquisitionFunctionName','expected-improvement-plus', ...
    'Verbose',1, ...
    'UseParallel', false);


function objective = ensembleObjectiveFcn(params, X, Y, costMatrix, cv_inner)
maxNumCompThreads(1);   % single thread inside the objective (also on parallel workers)
Ypred = Y;
Ypred(:) = missing;

    for i = 1:cv_inner.NumTestSets

        % fold-specific deterministic seed
        rng(1000 + i,"twister");

        trainIdx = training(cv_inner, i);
        testIdx  = test(cv_inner, i);
        
        t = templateTree( ...
    'MaxNumSplits', params.MaxNumSplits, ...
    'MinLeafSize', params.MinLeafSize);

        model = fitcensemble( ...
            X(trainIdx,:), Y(trainIdx), ...
            'Method','AdaBoostM2', ...
            'Learners', t, ...
            'NumLearningCycles', params.NumLearningCycles, ...
            'LearnRate', params.LearnRate, ...
            'Cost', costMatrix ...
        );
        
        Ypred(testIdx) = predict(model, X(testIdx,:));
    end
 

    % Minimize F1
    objective = alarmF1Loss(Y, Ypred);

end
 
%% STEP 5B - FINAL MODEL WITH NEW PARAMETERS AND FINAL COST MATRIX SELECTION ON VALIDATION DATA

%Take best hyperparameters
%OPTION1: Automatic calculation with using STEP 4B
%bestParams_ens = resultsBO.XAtMinObjective;

%OPTION2: MANUEL calculation without using STEP 4B 
bestParams_ens.NumLearningCycles=469;
bestParams_ens.LearnRate=0.47504;
bestParams_ens.MaxNumSplits=16;
bestParams_ens.MinLeafSize=1;
costMatrix = [0 9 10;
              8  0  1;
              9  1  0];

% STEP 5B1-Train FINAL model (FULL DATA)

t = templateTree( ...
    'MaxNumSplits', bestParams_ens.MaxNumSplits, ...
    'MinLeafSize', bestParams_ens.MinLeafSize);

assert(maxNumCompThreads == 1, 'Not single-threaded.');
rng(999,"twister");
finalModel_ens = fitcensemble( ...
    X, Y, ...
    'Method','AdaBoostM2', ...
    'Learners', t, ...
    'NumLearningCycles', bestParams_ens.NumLearningCycles, ...
    'LearnRate', bestParams_ens.LearnRate, ...
    'Cost', costMatrix ...
);


% This is our deployed model with initial cost matrix
disp(finalModel_ens.ClassNames)
finalModel=finalModel_ens;


% STEP 5B2 - COST MATRIX SELECTION ON VALIDATION DATA
% The final model of STEP 5B1 is retrained with each of the 5 Stage 1 cost matrices (same BO hyperparameters, same
% full training data, same seed 999). Each model predicts the validation data with predict (default labels, no
% thresholds); the cost matrix with the highest validation alarm F1 is selected and its model becomes finalModel.
% Retraining is needed: in fitcensemble the cost already enters the training (not only the prediction), so only
% changing finalModel.Cost after training would not give the same model.
% Tie rule: if several costs share the highest F1, the Stage 1 cost (costMatrix of STEP 4B) is kept when it is among
% them, otherwise the first one in the list.
costNames = {'7-8-9-10', '8-9-9-10', '9-10-9-10', '9-10-8-9', '9-10-7-8'};   % a-b-c-d = C(A,W)-C(A,N)-C(W,A)-C(N,A)
costList  = {[0 7 8; 9 0 1; 10 1 0], ...
             [0 8 9; 9 0 1; 10 1 0], ...
             [0 9 10; 9 0 1; 10 1 0], ...
             [0 9 10; 8 0 1; 9 1 0], ...
             [0 9 10; 7 0 1; 8 1 0]};
stage1Idx = find(cellfun(@(C) isequal(C, costMatrix), costList));   % Stage 1 cost used in STEPS 4B / 5B1 
assert(isscalar(stage1Idx),'costMatrix of STEP 4B is not one of the 5 Stage 1 cost matrices.');

Xval = ValidationData1sfnr(:, predictorNames);
Yval = categorical(lower(string(ValidationData1sfnr.RUL)), classOrder);

F1val = zeros(numel(costList), 1);
models_cost = cell(numel(costList), 1);
for c = 1:numel(costList)
    rng(999,"twister");                                  % same seed as STEP 5B1 -> the Stage 1 cost reproduces finalModel_ens
    models_cost{c} = fitcensemble( ...
        X, Y, ...
        'Method','AdaBoostM2', ...
        'Learners', t, ...                               % template of STEP 5B1 (BO hyperparameters)
        'NumLearningCycles', bestParams_ens.NumLearningCycles, ...
        'LearnRate', bestParams_ens.LearnRate, ...
        'Cost', costList{c} ...
    );
    Yval_pred_c = categorical(predict(models_cost{c}, Xval), classOrder);
    F1val(c) = 1 - alarmF1Loss(Yval, Yval_pred_c);
end

% Check: the model retrained with the Stage 1 cost must equal the STEP 5B1 model (same data, seed, parameters)
if ~isequal(predict(models_cost{stage1Idx}, Xval), predict(finalModel_ens, Xval))
    warning('Model with the Stage 1 cost does not reproduce finalModel_ens of STEP 5B1 (check seed / threads).');
end

% Select the cost with the highest validation alarm F1 (tie rule above)
bestSet = find(F1val == max(F1val));
if ismember(stage1Idx, bestSet), bestCostIdx = stage1Idx; else, bestCostIdx = bestSet(1); end

CostTable = table(costNames', F1val, (1:numel(costList))' == stage1Idx, (1:numel(costList))' == bestCostIdx, ...
    'VariableNames', {'Cost', 'ValidationAlarmF1', 'Stage1Cost', 'Selected'});
disp(CostTable)
fprintf('Selected cost matrix: %s (validation alarm F1 = %.4f) | Stage 1 cost %s (validation alarm F1 = %.4f)\n', ...
    costNames{bestCostIdx}, F1val(bestCostIdx), costNames{stage1Idx}, F1val(stage1Idx));

% The selected cost and its model are used from here on (validation check below, STEP 6A / 6B thresholds, STEP 7)
costMatrix = costList{bestCostIdx};
finalModel_ens = models_cost{bestCostIdx};
% This is our final deployed model
finalModel = finalModel_ens;
disp('Cost matrix of the final model:'); disp(finalModel.Cost)
%save('finalModel_ens.mat','finalModel_ens','finalModel')
%load finalModel_ens

% After this step for Ensemble Boosted, PASS TO STEP 6A,
% DO NOT PASS to following STEP 4C

%% STEP 4C-Train Bilayered NN (Global Bayesian Hyperparameter optimization + Group-Aware CV) on Training Data

% Define related COST matrix (Coming from first pipeline, Stage 1)
costMatrix = [0 9 10;
              7  0  1;
              8  1  0];

% Bilayered NN hyperparameters
optimVars = [
optimizableVariable('Layer1',[10 100],'Type','integer')
optimizableVariable('Layer2',[5 50],'Type','integer')
optimizableVariable('Lambda',[1e-10 1],'Transform','log') 
];

% BO starts at the Stage 1 preset (Classification Learner Bilayered NN: [10 10], Lambda 0 -> 1e-10) + 3 random points
X0 = initialPoints(optimVars, struct('Layer1', 10, 'Layer2', 10, 'Lambda', 1e-10), 3, 1);


ObjFcn = @(params) bilayerNNObjectiveFcn(params, X, Y, costMatrix, cv_inner);
rng(10,"twister");
resultsBO = bayesopt(ObjFcn, optimVars, 'InitialX', X0, ...   % preset + 3 random initial points
'MaxObjectiveEvaluations', 50, ...
'AcquisitionFunctionName','expected-improvement-plus', ...
'Verbose',1, ...
'UseParallel', false);

% Objective Function
function objective = bilayerNNObjectiveFcn(params, X, Y, costMatrix, cv_inner)
maxNumCompThreads(1);   % single thread inside the objective (also on parallel workers)
rng(1,"twister"); %Fix the global random seed
Ypred = Y;
Ypred(:) = missing;

for i = 1:cv_inner.NumTestSets
rng(i,"twister"); %Fix the global random seed
trainIdx = training(cv_inner, i);
testIdx = test(cv_inner, i);

model = fitcnet( ...
X(trainIdx,:), Y(trainIdx), ...
'LayerSizes', [params.Layer1 params.Layer2], ...
'Lambda', params.Lambda, ...
'Standardize', true, ...
'Cost', costMatrix ...
);

Ypred(testIdx) = predict(model, X(testIdx,:));
end

objective = alarmF1Loss(Y, Ypred);

end
%% STEP 5C - FINAL MODEL WITH NEW PARAMETERS AND FINAL COST MATRIX SELECTION ON VALIDATION DATA

%Take best hyperparameters
%OPTION1: Automatic calculation with using STEP 4C
%bestParams_bnn = resultsBO.XAtMinObjective;

%OPTION2: MANUEL calculation without using STEP 4C 
bestParams_bnn.Layer1=10;
bestParams_bnn.Layer2=17;
bestParams_bnn.Lambda=0.00050371;
costMatrix = [0 9 10;
              7  0  1;
              8  1  0];


% STEP 5C1-Train FINAL model (FULL DATA)
assert(maxNumCompThreads == 1, 'Not single-threaded.');
rng(999,"twister");

finalModel_bnn = fitcnet( ...
X, Y, ...
'LayerSizes', [bestParams_bnn.Layer1 bestParams_bnn.Layer2], ...
'Lambda', bestParams_bnn.Lambda, ...
'Standardize', true, ...
'Cost', costMatrix ...
);

% This is our deployed model with initial cost matrix
disp(finalModel_bnn.ClassNames)
finalModel = finalModel_bnn;

% STEP 5C2 - COST MATRIX SELECTION ON VALIDATION DATA
% The final model of STEP 5C1 is retrained with each of the 5 Stage 1 cost matrices (same BO hyperparameters, same
% full training data, same seed 999). Each model predicts the validation data with predict (default labels, no
% thresholds); the cost matrix with the highest validation alarm F1 is selected and its model becomes finalModel.
% Retraining is needed: in fitcensemble the cost already enters the training (not only the prediction), so only
% changing finalModel.Cost after training would not give the same model.
% Tie rule: if several costs share the highest F1, the Stage 1 cost (costMatrix of STEP 4C) is kept when it is among
% them, otherwise the first one in the list.
costNames = {'7-8-9-10', '8-9-9-10', '9-10-9-10', '9-10-8-9', '9-10-7-8'};   % a-b-c-d = C(A,W)-C(A,N)-C(W,A)-C(N,A)
costList  = {[0 7 8; 9 0 1; 10 1 0], ...
             [0 8 9; 9 0 1; 10 1 0], ...
             [0 9 10; 9 0 1; 10 1 0], ...
             [0 9 10; 8 0 1; 9 1 0], ...
             [0 9 10; 7 0 1; 8 1 0]};
stage1Idx = find(cellfun(@(C) isequal(C, costMatrix), costList));   % Stage 1 cost used in STEPS 4C / 5C1
assert(isscalar(stage1Idx),'costMatrix of STEP 4C is not one of the 5 Stage 1 cost matrices.');

Xval = ValidationData1sfnr(:, predictorNames);
Yval = categorical(lower(string(ValidationData1sfnr.RUL)), classOrder);

F1val = zeros(numel(costList), 1);
models_cost = cell(numel(costList), 1);
for c = 1:numel(costList)
    rng(999,"twister");                                  % same seed as STEP 5C1 -> the Stage 1 cost reproduces finalModel_bnn
    models_cost{c} = fitcnet( ...
        X, Y, ...
        'LayerSizes', [bestParams_bnn.Layer1 bestParams_bnn.Layer2], ...
        'Lambda', bestParams_bnn.Lambda, ...
        'Standardize', true, ...
        'Cost', costList{c} ...
    );
    Yval_pred_c = categorical(predict(models_cost{c}, Xval), classOrder);
    F1val(c) = 1 - alarmF1Loss(Yval, Yval_pred_c);
end

% Check: the model retrained with the Stage 1 cost must equal the STEP 5C1 model (same data, seed, parameters)
if ~isequal(predict(models_cost{stage1Idx}, Xval), predict(finalModel_bnn, Xval))
    warning('Model with the Stage 1 cost does not reproduce finalModel_bnn of STEP 5C1 (check seed / threads).');
end

% Select the cost with the highest validation alarm F1 (tie rule above)
bestSet = find(F1val == max(F1val));
if ismember(stage1Idx, bestSet), bestCostIdx = stage1Idx; else, bestCostIdx = bestSet(1); end

CostTable = table(costNames', F1val, (1:numel(costList))' == stage1Idx, (1:numel(costList))' == bestCostIdx, ...
    'VariableNames', {'Cost', 'ValidationAlarmF1', 'Stage1Cost', 'Selected'});
disp(CostTable)
fprintf('Selected cost matrix: %s (validation alarm F1 = %.4f) | Stage 1 cost %s (validation alarm F1 = %.4f)\n', ...
    costNames{bestCostIdx}, F1val(bestCostIdx), costNames{stage1Idx}, F1val(stage1Idx));

% The selected cost and its model are used from here on (validation check below, STEP 6A / 6B thresholds, STEP 7)
costMatrix = costList{bestCostIdx};
finalModel_bnn = models_cost{bestCostIdx};

% This is our final deployed model
finalModel = finalModel_bnn;
disp('Cost matrix of the final model:'); disp(finalModel.Cost)
%save('finalModel_bnn.mat','finalModel_bnn','finalModel')
%load finalModel_bnn

% After this step for Bilayered NN, PASS TO STEP 6A, 
% DO NOT PASS to following STEP 4D
%% STEP 4D-Train Trilayered NN (Global Bayesian Hyperparameter optimization + Group-Aware CV) on Training Data

% Define related COST matrix (Coming from first pipeline, Stage 1)
costMatrix = [0 9 10;
              7  0  1;
              8  1  0];

% Global Bayesian optimization for AlarmF1Loss
% For TNN, having tighter search ranges to prevent overfitting is acceptable. 
optimVars = [
    optimizableVariable('Layer1',[10 100],'Type','integer')
    optimizableVariable('Layer2',[5 50],'Type','integer')
    optimizableVariable('Layer3',[1 25],'Type','integer')
    optimizableVariable('Lambda',[1e-10 1],'Transform','log')
];

% BO starts at the Stage 1 preset (Classification Learner Trilayered NN: [10 10 10], Lambda 0 -> 1e-10) + 3 random points
X0 = initialPoints(optimVars, struct('Layer1', 10, 'Layer2', 10, 'Layer3', 10, 'Lambda', 1e-10), 3, 1);


ObjFcn = @(params) trilayerNNObjectiveFcn(params, X, Y, costMatrix, cv_inner);
rng(10,"twister");
resultsBO = bayesopt(ObjFcn, optimVars, 'InitialX', X0, ...   % preset + 3 random initial points
'MaxObjectiveEvaluations', 50, ...
'AcquisitionFunctionName','expected-improvement-plus', ...
'Verbose',1, ...
'UseParallel', false);

% Objective Function
function objective = trilayerNNObjectiveFcn(params, X, Y, costMatrix, cv_inner)
maxNumCompThreads(1);   % single thread inside the objective (also on parallel workers)
rng(1,"twister"); %Fix the global random seed
Ypred = Y;
Ypred(:) = missing;

for i = 1:cv_inner.NumTestSets
rng(i,"twister"); %Fix the global random seed
trainIdx = training(cv_inner, i);
testIdx = test(cv_inner, i);

model = fitcnet( ...
X(trainIdx,:), Y(trainIdx), ...
'LayerSizes', [params.Layer1 params.Layer2 params.Layer3], ...
'Lambda', params.Lambda, ...
'Standardize', true, ...
'Cost', costMatrix ...
);

Ypred(testIdx) = predict(model, X(testIdx,:));
end

objective = alarmF1Loss(Y, Ypred);

end

%% STEP 5D - FINAL MODEL WITH NEW PARAMETERS AND FINAL COST MATRIX SELECTION ON VALIDATION DATA

%Take best hyperparameters
%OPTION1: Automatic calculation with using STEP 4D
%bestParams_tnn = resultsBO.XAtMinObjective;

%OPTION2: MANUEL calculation without using STEP 4D 
bestParams_tnn.Layer1=11;
bestParams_tnn.Layer2=6;
bestParams_tnn.Layer3=9;
bestParams_tnn.Lambda=4.5472e-07;
costMatrix = [0 9 10;
              7  0  1;
              8  1  0];

% STEP 5D1-Train FINAL model (FULL DATA)
assert(maxNumCompThreads == 1, 'Not single-threaded.');
rng(999,"twister");

finalModel_tnn = fitcnet( ...
X, Y, ...
'LayerSizes', [bestParams_tnn.Layer1 bestParams_tnn.Layer2 bestParams_tnn.Layer3], ...
'Lambda', bestParams_tnn.Lambda, ...
'Standardize', true, ...
'Cost', costMatrix ...
);

% This is our deployed model with initial cost matrix
disp(finalModel_tnn.ClassNames)
finalModel = finalModel_tnn;

% STEP 5D2 - COST MATRIX SELECTION ON VALIDATION DATA
% The final model of STEP 5D1 is retrained with each of the 5 Stage 1 cost matrices (same BO hyperparameters, same
% full training data, same seed 999). Each model predicts the validation data with predict (default labels, no
% thresholds); the cost matrix with the highest validation alarm F1 is selected and its model becomes finalModel.
% Retraining is needed: in fitcensemble the cost already enters the training (not only the prediction), so only
% changing finalModel.Cost after training would not give the same model.
% Tie rule: if several costs share the highest F1, the Stage 1 cost (costMatrix of STEP 4D) is kept when it is among
% them, otherwise the first one in the list.
costNames = {'7-8-9-10', '8-9-9-10', '9-10-9-10', '9-10-8-9', '9-10-7-8'};   % a-b-c-d = C(A,W)-C(A,N)-C(W,A)-C(N,A)
costList  = {[0 7 8; 9 0 1; 10 1 0], ...
             [0 8 9; 9 0 1; 10 1 0], ...
             [0 9 10; 9 0 1; 10 1 0], ...
             [0 9 10; 8 0 1; 9 1 0], ...
             [0 9 10; 7 0 1; 8 1 0]};
stage1Idx = find(cellfun(@(C) isequal(C, costMatrix), costList));   % Stage 1 cost used in STEPS 4D / 5D1
assert(isscalar(stage1Idx),'costMatrix of STEP 4D is not one of the 5 Stage 1 cost matrices.');

Xval = ValidationData1sfnr(:, predictorNames);
Yval = categorical(lower(string(ValidationData1sfnr.RUL)), classOrder);

F1val = zeros(numel(costList), 1);
models_cost = cell(numel(costList), 1);
for c = 1:numel(costList)
    rng(999,"twister");                                  % same seed as STEP 5D1 -> the Stage 1 cost reproduces finalModel_tnn
    models_cost{c} = fitcnet( ...
        X, Y, ...
       'LayerSizes', [bestParams_tnn.Layer1 bestParams_tnn.Layer2 bestParams_tnn.Layer3], ...
       'Lambda', bestParams_tnn.Lambda, ...
       'Standardize', true, ...
       'Cost', costList{c} ...
    );
    Yval_pred_c = categorical(predict(models_cost{c}, Xval), classOrder);
    F1val(c) = 1 - alarmF1Loss(Yval, Yval_pred_c);
end

% Check: the model retrained with the Stage 1 cost must equal the STEP 5D1 model (same data, seed, parameters)
if ~isequal(predict(models_cost{stage1Idx}, Xval), predict(finalModel_tnn, Xval))
    warning('Model with the Stage 1 cost does not reproduce finalModel_tnn of STEP 5D1 (check seed / threads).');
end

% Select the cost with the highest validation alarm F1 (tie rule above)
bestSet = find(F1val == max(F1val));
if ismember(stage1Idx, bestSet), bestCostIdx = stage1Idx; else, bestCostIdx = bestSet(1); end

CostTable = table(costNames', F1val, (1:numel(costList))' == stage1Idx, (1:numel(costList))' == bestCostIdx, ...
    'VariableNames', {'Cost', 'ValidationAlarmF1', 'Stage1Cost', 'Selected'});
disp(CostTable)
fprintf('Selected cost matrix: %s (validation alarm F1 = %.4f) | Stage 1 cost %s (validation alarm F1 = %.4f)\n', ...
    costNames{bestCostIdx}, F1val(bestCostIdx), costNames{stage1Idx}, F1val(stage1Idx));

% The selected cost and its model are used from here on (validation check below, STEP 6A / 6B thresholds, STEP 7)
costMatrix = costList{bestCostIdx};
finalModel_tnn = models_cost{bestCostIdx};

% This is our final deployed model
finalModel = finalModel_tnn;
disp('Cost matrix of the final model:'); disp(finalModel.Cost)

%save('finalModel_tnn.mat','finalModel_tnn','finalModel')
%load finalModel_tnn

% After this step for Trilayered NN, PASS TO STEP 6A, 
% DO NOT PASS to following STEP 4E

%% STEP 4E-Train RUSBoosted (Global Bayesian Hyperparameter optimization + Group-Aware CV) on Training Data

% Define related COST matrix (Coming from first pipeline, Stage 1)
costMatrix = [0 8 9;
              9  0  1;
              10  1  0];

% Global Bayesian optimization for AlarmF1Loss
%RUSBoost search parameters
optimVars = [
    optimizableVariable('NumLearningCycles',[10 500],'Type','integer')
    optimizableVariable('LearnRate',[0.001 1],'Transform','log')
    optimizableVariable('MaxNumSplits',[2 100],'Type','integer')
    optimizableVariable('MinLeafSize',[1 20],'Type','integer')
];

% BO starts at the Stage 1 preset (Classification Learner RUSBoosted Trees: 30 cycles, LR 0.1, 20 splits, leaf 1) + 3 random points
X0 = initialPoints(optimVars, struct('NumLearningCycles', 30, 'LearnRate', 0.1, 'MaxNumSplits', 20, 'MinLeafSize', 1), 3, 1);

rng(42)

ObjFcn = @(params) RUSObjectiveFcn(params, X, Y, costMatrix, cv_inner);
rng(10,"twister");
resultsBO = bayesopt(ObjFcn, optimVars, 'InitialX', X0, ...   % preset + 3 random initial points
    'MaxObjectiveEvaluations', 50, ...
    'IsObjectiveDeterministic', true,...
    'AcquisitionFunctionName','expected-improvement-plus', ...
    'Verbose',1, ...
    'UseParallel', false);


function objective = RUSObjectiveFcn(params, X, Y, costMatrix, cv_inner)
maxNumCompThreads(1);   % single thread inside the objective (also on parallel workers)
Ypred = Y;
Ypred(:) = missing;

    for i = 1:cv_inner.NumTestSets

        % fold-specific deterministic seed
        rng(1000 + i,"twister");

        trainIdx = training(cv_inner, i);
        testIdx  = test(cv_inner, i);
        
        t = templateTree( ...
    'MaxNumSplits', params.MaxNumSplits, ...
    'MinLeafSize', params.MinLeafSize);

        model = fitcensemble( ...
            X(trainIdx,:), Y(trainIdx), ...
            'Method','RUSBoost', ...
            'Learners', t, ...
            'NumLearningCycles', params.NumLearningCycles, ...
            'LearnRate', params.LearnRate, ...
            'Cost', costMatrix ...
        );
        
        Ypred(testIdx) = predict(model, X(testIdx,:));
    end

    % Minimize F1
    objective = alarmF1Loss(Y, Ypred);

end
 
%% STEP 5E - FINAL MODEL WITH NEW PARAMETERS AND FINAL COST MATRIX SELECTION ON VALIDATION DATA

%Take best hyperparameters
%OPTION1: Automatic calculation with using STEP 4E
%bestParams_RUS = resultsBO.XAtMinObjective;

%OPTION2: MANUEL calculation without using STEP 4E 
bestParams_RUS.NumLearningCycles=334;
bestParams_RUS.LearnRate=0.48345;
bestParams_RUS.MaxNumSplits=96;
bestParams_RUS.MinLeafSize=3;
costMatrix = [0 8 9;
              9  0  1;
              10  1  0];

% STEP 5E1-Train FINAL model (FULL DATA)

t = templateTree( ...
    'MaxNumSplits', bestParams_RUS.MaxNumSplits, ...
    'MinLeafSize', bestParams_RUS.MinLeafSize);

assert(maxNumCompThreads == 1, 'Not single-threaded.');
rng(999,"twister");
finalModel_RUS = fitcensemble( ...
    X, Y, ...
    'Method','RUSBoost', ...
    'Learners', t, ...
    'NumLearningCycles', bestParams_RUS.NumLearningCycles, ...
    'LearnRate', bestParams_RUS.LearnRate, ...
    'Cost', costMatrix ...
);

% This is our deployed model with initial cost matrix
disp(finalModel_RUS.ClassNames)
finalModel=finalModel_RUS;

% STEP 5E2 - COST MATRIX SELECTION ON VALIDATION DATA
% The final model of STEP 5E1 is retrained with each of the 5 Stage 1 cost matrices (same BO hyperparameters, same
% full training data, same seed 999). Each model predicts the validation data with predict (default labels, no
% thresholds); the cost matrix with the highest validation alarm F1 is selected and its model becomes finalModel.
% Retraining is needed: in fitcensemble the cost already enters the training (not only the prediction), so only
% changing finalModel.Cost after training would not give the same model.
% Tie rule: if several costs share the highest F1, the Stage 1 cost (costMatrix of STEP 4E) is kept when it is among
% them, otherwise the first one in the list.
costNames = {'7-8-9-10', '8-9-9-10', '9-10-9-10', '9-10-8-9', '9-10-7-8'};   % a-b-c-d = C(A,W)-C(A,N)-C(W,A)-C(N,A)
costList  = {[0 7 8; 9 0 1; 10 1 0], ...
             [0 8 9; 9 0 1; 10 1 0], ...
             [0 9 10; 9 0 1; 10 1 0], ...
             [0 9 10; 8 0 1; 9 1 0], ...
             [0 9 10; 7 0 1; 8 1 0]};
stage1Idx = find(cellfun(@(C) isequal(C, costMatrix), costList));   % Stage 1 cost used in STEPS 4E / 5E1
assert(isscalar(stage1Idx),'costMatrix of STEP 4E is not one of the 5 Stage 1 cost matrices.');

Xval = ValidationData1sfnr(:, predictorNames);
Yval = categorical(lower(string(ValidationData1sfnr.RUL)), classOrder);

F1val = zeros(numel(costList), 1);
models_cost = cell(numel(costList), 1);
for c = 1:numel(costList)
    rng(999,"twister");                                  % same seed as STEP 5E1 -> the Stage 1 cost reproduces finalModel_RUS
    models_cost{c} = fitcensemble( ...
        X, Y, ...
       'Method','RUSBoost', ...
       'Learners', t, ...
       'NumLearningCycles', bestParams_RUS.NumLearningCycles, ...
       'LearnRate', bestParams_RUS.LearnRate, ...
       'Cost', costList{c} ...
    );
    Yval_pred_c = categorical(predict(models_cost{c}, Xval), classOrder);
    F1val(c) = 1 - alarmF1Loss(Yval, Yval_pred_c);
end

% Check: the model retrained with the Stage 1 cost must equal the STEP 5E1 model (same data, seed, parameters)
if ~isequal(predict(models_cost{stage1Idx}, Xval), predict(finalModel_RUS, Xval))
    warning('Model with the Stage 1 cost does not reproduce finalModel_RUS of STEP 5E1 (check seed / threads).');
end

% Select the cost with the highest validation alarm F1 (tie rule above)
bestSet = find(F1val == max(F1val));
if ismember(stage1Idx, bestSet), bestCostIdx = stage1Idx; else, bestCostIdx = bestSet(1); end

CostTable = table(costNames', F1val, (1:numel(costList))' == stage1Idx, (1:numel(costList))' == bestCostIdx, ...
    'VariableNames', {'Cost', 'ValidationAlarmF1', 'Stage1Cost', 'Selected'});
disp(CostTable)
fprintf('Selected cost matrix: %s (validation alarm F1 = %.4f) | Stage 1 cost %s (validation alarm F1 = %.4f)\n', ...
    costNames{bestCostIdx}, F1val(bestCostIdx), costNames{stage1Idx}, F1val(stage1Idx));

% The selected cost and its model are used from here on (validation check below, STEP 6A / 6B thresholds, STEP 7)
costMatrix = costList{bestCostIdx};
finalModel_RUS = models_cost{bestCostIdx};

% This is our final deployed model
finalModel = finalModel_RUS;
disp('Cost matrix of the final model:'); disp(finalModel.Cost)

%save('finalModel_RUS.mat','finalModel_RUS','finalModel')
%load finalModel_RUS

% After this step for RUSBoosted Trees, PASS TO STEP 6A, 
% DO NOT PASS to following Validation & Test evaluation codes

%% Validation & Test evaluation (DO NOT RUN, just for comparison)
% (IF BOTH NO THRESHOLD TUNING and NO ENGINE-LEVEL DECISION, THEN APPLY THIS)

% Validation
Xval = ValidationData1sfnr(:, predictorNames);
Yval = ValidationData1sfnr.RUL;
Yval = categorical(lower(string(Yval)), classOrder);

Yval_pred = predict(finalModel, Xval);
Yval_pred = categorical(Yval_pred, classOrder);
Xp_val=tabulate(Yval_pred);
%Number of predicted classes in 3752 validation data
%Number of true classes (e.g. 260 alarms) in 3752 validation data
C_val=confusionmat(Yval,Yval_pred)
confusionchart(Yval,Yval_pred);
AlarmF1Loss_val=alarmF1Loss(Yval, Yval_pred)

% Test
Xtest = TestData1sfnr(:, predictorNames);
Ytest = TestData1sfnr.RUL;
Ytest = categorical(lower(string(Ytest)), classOrder);

Ytest_pred = predict(finalModel, Xtest);
Ytest_pred = categorical(Ytest_pred, classOrder);
Xp_test=tabulate(Ytest_pred);
%Number of predicted classes in 12096 test data

%Number of true classes (e.g. 33 alarms) in 12096 test data
%C_test=confusionmat(Ytest,Ytest_pred);
confusionchart(Ytest,Ytest_pred);
AlarmF1Loss_test=alarmF1Loss(Ytest, Ytest_pred)

%% STEP 6A-THRESHOLD TUNING for Alarm Class (on VALIDATION Data)

assert(maxNumCompThreads == 1, 'Not single-threaded.'); 
classOrder = ["alarm","warning","normal"];
Xval = ValidationData1sfnr(:, predictorNames);
Yval = ValidationData1sfnr.RUL;
%Force category order
Yval = categorical(lower(string(Yval)), classOrder);

% Apply Threshold Tuning (Find best threshold for Alarm class
% with Recall ≥ Precision ≥ 0.7 constraint)
[label, score] = predict(finalModel, Xval);

% Control Class order
disp('Class order:'); disp(finalModel.ClassNames);
% Alarm class index
alarmIdx = find(finalModel.ClassNames == "alarm");
score_alarm = score(:, alarmIdx);

thresholds = quantile(score_alarm, 0.5:0.001:0.999);

%initialize
bestF1 = 0;
bestThreshold = 0.5;

results_thresh = [];

for t = thresholds
    
    Ypred_thresh = categorical(repmat("normal", size(Yval)), classOrder);
    % Threshold-based Alarm decision
    Ypred_thresh(score_alarm >= t) = "alarm";
    Ypred_thresh = categorical(Ypred_thresh, classOrder);
       
    % Metrics
    [recall, precision, F1] = alarmMetrics(Yval, Ypred_thresh);
    
    results_thresh = [results_thresh; t recall precision F1];
    
    if recall >= precision && precision >= 0.7 && F1 > bestF1
    bestF1 = F1;
    bestThreshold = t;
end
end

disp('Threshold tuning results:');
disp(array2table(results_thresh, ...
    'VariableNames', {'Threshold','Recall','Precision','F1'}));

disp(['Best Threshold: ', num2str(bestThreshold)]);
disp(['Best Validation F1: ', num2str(bestF1)]);

function [recall, precision, F1] = alarmMetrics(Ytrue, Ypred)

    classOrder = ["alarm","warning","normal"];
    Ytrue = categorical(lower(string(Ytrue)), classOrder);
    Ypred = categorical(lower(string(Ypred)), classOrder);

    alarmClass = "alarm";
  
    tp = sum((Ytrue == alarmClass) & (Ypred == alarmClass));
    fn = sum((Ytrue == alarmClass) & (Ypred ~= alarmClass));
    fp = sum((Ytrue ~= alarmClass) & (Ypred == alarmClass));

    recall = tp / (tp + fn + eps);
    precision = tp / (tp + fp + eps);
    F1 = 2 * (precision * recall) / (precision + recall + eps);

end

tAlarm_fixed = bestThreshold;
%tAlarm_fixed =0.5  %for No threshold calibration

%% STEP 6B-THRESHOLD TUNING FOR WARNING CLASS (on VALIDATION Data)
assert(maxNumCompThreads == 1, 'Not single-threaded.'); 
classOrder = ["alarm","warning","normal"];

Xval = ValidationData1sfnr(:, predictorNames);
Yval = categorical(lower(string(ValidationData1sfnr.RUL)), classOrder);

[label, score] = predict(finalModel, Xval);

disp('Class order:'); 
disp(finalModel.ClassNames);

% Class Indexes
alarmIdx   = find(finalModel.ClassNames == "alarm");
warningIdx = find(finalModel.ClassNames == "warning");

score_alarm   = score(:, alarmIdx);
score_warning = score(:, warningIdx);

% Optimize only for warning 
% Search range
thresholdsW = quantile(score_warning, 0.3:0.001:0.95);

bestWF1 = 0;
bestTW = 0;

results_thresh = [];

for tW = thresholdsW
    % Initialize all observations as normal
    Ypred = categorical(repmat("normal", size(Yval)), classOrder);

    % Step 1: Alarm decisions (fixed)
    idxA = score_alarm >= tAlarm_fixed;
    Ypred(idxA) = "alarm";

    % Step 2: Warning decisions (outside the alarm region)
    idxW = (~idxA) & (score_warning >= tW);
    Ypred(idxW) = "warning";

    % Alarm metrics
    [recall, precision, F1] = classMetrics(Yval,Ypred,"alarm");

    % Warning metrics
    [warningRecall, warningPrecision, warningF1] = classMetrics(Yval,Ypred,"warning");

    results_thresh = [results_thresh;
    tW ...
    recall precision F1 warningRecall warningPrecision warningF1];

    % Preserve alarm performance
    if recall >= 0.8 && precision >= 0.70 && warningF1 > bestWF1
        bestWF1 = warningF1;
        bestTW = tW;
    end

end

idxA=score_alarm>=tAlarm_fixed;
Ypred=categorical(repmat("normal",size(Yval)), classOrder);
Ypred(idxA)="alarm";
Ypred((~idxA) & (score_warning>=bestTW))="warning";

disp(array2table(results_thresh,...
'VariableNames',...
{'tWarning',...
'AlarmRecall','AlarmPrecision','AlarmF1',...
'WarningRecall','WarningPrecision','WarningF1'}));

disp(['Fixed tAlarm: ',num2str(tAlarm_fixed)]);
disp(['Best tWarning: ',num2str(bestTW)]);
disp(['Best Warning F1: ',num2str(bestWF1)]);

function [recall,precision,F1] = classMetrics(Ytrue,Ypred,targetClass)

    classOrder = ["alarm","warning","normal"];

    Ytrue = categorical(lower(string(Ytrue)),classOrder);
    Ypred = categorical(lower(string(Ypred)),classOrder);

    tp = sum((Ytrue == targetClass) & (Ypred == targetClass));

    fn = sum((Ytrue == targetClass) & (Ypred ~= targetClass));

    fp = sum((Ytrue ~= targetClass) & (Ypred == targetClass));

    recall = tp/(tp+fn+eps);

    precision = tp/(tp+fp+eps);

    F1 = 2*(precision*recall)/(precision+recall+eps);

end

confusionchart(Yval, Ypred);
%Validation Confusion Matrix is appeared.
Xp_val=tabulate(Ypred)

%% STEP 7 — APPLY THRESHOLD ON TEST WITH WARNING CLASS 

%Calibrated Thresholds for Ensemble Bagged Trees
%tAlarm_fixed=0.42608;
%bestTW=0.33244;

% For No Threshold Calibration
%tAlarm_fixed=0.49;
%bestTW=0.49;

classOrder = ["alarm","warning","normal"];

Xtest = TestData1sfnr(:, predictorNames);
Ytest = categorical(lower(string(TestData1sfnr.RUL)), classOrder);

[label_test, score_test] = predict(finalModel, Xtest);


alarmIdx   = find(finalModel.ClassNames == "alarm");
warningIdx = find(finalModel.ClassNames == "warning");

score_alarm_test   = score_test(:, alarmIdx);
score_warning_test = score_test(:, warningIdx);

Ypred_test = categorical(repmat("normal", size(Ytest)), classOrder);

% Alarm
idxA = score_alarm_test >= tAlarm_fixed;
Ypred_test(idxA) = "alarm";

% Warning
idxW = (~idxA) & (score_warning_test >= bestTW);
Ypred_test(idxW) = "warning";


% Metrics
AlarmF1Loss_test = alarmF1Loss(Ytest, Ypred_test)

[recall_test, precision_test, F1_test] = alarmMetrics1(Ytest, Ypred_test)

function [recall, precision, F1] = alarmMetrics1(Ytrue, Ypred)

    classOrder = ["alarm","warning","normal"];
    Ytrue = categorical(lower(string(Ytrue)), classOrder);
    Ypred = categorical(lower(string(Ypred)), classOrder);

    alarmClass = "alarm";
  
    tp = sum((Ytrue == alarmClass) & (Ypred == alarmClass));
    fn = sum((Ytrue == alarmClass) & (Ypred ~= alarmClass));
    fp = sum((Ytrue ~= alarmClass) & (Ypred == alarmClass));

    recall = tp / (tp + fn + eps);
    precision = tp / (tp + fp + eps);
    F1 = 2 * (precision * recall) / (precision + recall + eps);

end

confusionchart(Ytest, Ypred_test);
%Test Confusion Matrix is appeared.
Xp_test=tabulate(Ypred_test)

% After this step, PASS TO STEP 8, 
% DO NOT PASS to following Ablation Analysis codes
%% FRAMEWORK ABLATION ANALYSIS (DO NOT RUN, just for comparison)
% IF NO THRESHOLD TUNING THEN APPLY THIS for cycle-level test results
% Compare the result of this with the ones of selected baseline threshold values as 0.5
Ytest = TestData1sfnr.RUL;
Ytest = categorical(lower(string(Ytest)), classOrder);

Xtest = TestData1sfnr(:, predictorNames);

[label_test, score_test] = predict(finalModel, Xtest);

% Default classifier predictions
Ypred_test = categorical(label_test, classOrder);

Xp_test = tabulate(Ypred_test);

confusionchart(Ytest, Ypred_test);

AlarmF1Loss_test = alarmF1Loss(Ytest, Ypred_test);
%% 8-ENGINE-LEVEL TRANSFORMATION (Basic worst-case/any-alarm engine aggregation)
% FRAMEWORK ABLATION ANALYSIS

engineIDs = unique(TestData1sfnr.Engine_ID);

engine_pred_noStrategy = strings(length(engineIDs),1);
engine_true = strings(length(engineIDs),1);

for i = 1:length(engineIDs)

    idx = TestData1sfnr.Engine_ID == engineIDs(i);

    % True engine label from final cycle
    engine_true(i) = string(Ytest(find(idx,1,'last')));

    % Basic worst-case aggregation using the SAME
    % threshold-calibrated cycle-level predictions
    if any(Ypred_test(idx) == "alarm")

        engine_pred_noStrategy(i) = "alarm";

    elseif any(Ypred_test(idx) == "warning")

        engine_pred_noStrategy(i) = "warning";

    else

        engine_pred_noStrategy(i) = "normal";

    end
end

engine_true = categorical(engine_true, classOrder);
engine_pred_noStrategy = categorical(engine_pred_noStrategy, classOrder);

[recall_e, precision_e, F1_e] = ...
    alarmMetric2(engine_true, engine_pred_noStrategy)

confusionchart(engine_true, engine_pred_noStrategy)
%Engine-level Test Confusion Matrix is appeared.
tabulate(engine_pred_noStrategy)

% Finding Predicted Alarm Engines
Engines_Compare=table(engineIDs,engine_true,engine_pred_noStrategy);
Engines_Alarm=Engines_Compare(engine_pred_noStrategy=='alarm',:)
%Predicted alarm engines' numbers are appeared without prioritization.

% Metric Function

function [recall, precision, F1] = alarmMetric2(Ytrue, Ypred)

    classOrder = ["alarm","warning","normal"];
    Ytrue = categorical(lower(string(Ytrue)), classOrder);
    Ypred = categorical(lower(string(Ypred)), classOrder);

    alarmClass = "alarm";
  
    tp = sum((Ytrue == alarmClass) & (Ypred == alarmClass));
    fn = sum((Ytrue == alarmClass) & (Ypred ~= alarmClass));
    fp = sum((Ytrue ~= alarmClass) & (Ypred == alarmClass));

    recall = tp / (tp + fn + eps);
    precision = tp / (tp + fp + eps);
    F1 = 2 * (precision * recall) / (precision + recall + eps);

end




