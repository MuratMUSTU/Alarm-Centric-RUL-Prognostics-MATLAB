%% DL CNN Regression

% 1.Load Data
clc;
clear;
maxNumCompThreads(1);  %Single thread should be used for reproducibility
assert(maxNumCompThreads == 1, 'Not single-threaded.');
load TrainData1sfnr
rng(1,"twister"); %Fix the global random seed
predictorNames = {'HealthIndex','Nc','dT50','T24_trend5','dW32','dBPR','P30_trend10','dT30', ...
    'phi_trend5','Ps30_trend10','W31_trend10','BPR_trend10','T50_trend10','W32_trend10', ...
    'NRf_trend10','NRc_trend10','T24','Nf_trend10','T30','phi_trend10'};      % FD001 top 20
assert(isequal(TrainData1sfnr.Properties.VariableNames(3:22), predictorNames) && ...
    isequal(TestData1sfnr.Properties.VariableNames(3:22), predictorNames), 'unexpected column layout.');   
%% 2. MATLAB Data Conversion for CNN Sequences
%Training Data Conversion
engineIDs = unique(TrainData1sfnr.Engine_ID);

XTrain = cell(numel(engineIDs),1);
YTrain = cell(numel(engineIDs),1);

for i = 1:numel(engineIDs)

    idx = TrainData1sfnr.Engine_ID == engineIDs(i);

    Xtemp = TrainData1sfnr{idx,3:22};

    Ytemp = TrainData1sfnr{idx,'TTF'};

    XTrain{i} = Xtemp';

    YTrain{i} = Ytemp';
end
% Variable sequence lengths are perfectly acceptable.

%Test Data Conversion
engineIDs = unique(TestData1sfnr.Engine_ID);

XTest = cell(numel(engineIDs),1);
YTest = cell(numel(engineIDs),1);

for i = 1:numel(engineIDs)

    idx = TestData1sfnr.Engine_ID == engineIDs(i);

    Xtemp = TestData1sfnr{idx,3:22};

    Ytemp = TestData1sfnr{idx,'TTF'};

    XTest{i} = Xtemp'; % [features × time]

    YTest{i} = Ytemp';
end


%% 3. CNN architecture (as An Example)
numFeatures=20;
numHiddenUnits = 100;
numResponses = 1;

layers = [
    sequenceInputLayer(numFeatures)
    convolution1dLayer(5,32,Padding="causal")
    batchNormalizationLayer
    reluLayer()
    convolution1dLayer(7,64,Padding="causal")
    batchNormalizationLayer
    reluLayer()
    convolution1dLayer(11,128,Padding="causal")
    batchNormalizationLayer
    reluLayer()
    convolution1dLayer(13,256,Padding="causal")
    batchNormalizationLayer
    reluLayer()
    convolution1dLayer(15,512,Padding="causal")
    batchNormalizationLayer
    reluLayer()
    fullyConnectedLayer(numHiddenUnits)
    reluLayer()
    dropoutLayer(0.5)
    fullyConnectedLayer(numResponses)];
%% 4. TRAIN CNN Model
%Training Options
maxEpochs = 40;
miniBatchSize = 16;

options = trainingOptions('adam',...
    LearnRateSchedule='piecewise',...
    MaxEpochs=maxEpochs,...
    MiniBatchSize=miniBatchSize,...
    InitialLearnRate=0.01,...
    GradientThreshold=1,...
    Shuffle='never',...
    Plots='none',...
    Metrics='rmse',...
    InputDataFormats='CTB',...
    ExecutionEnvironment='cpu',...
    Verbose=0);                 

% Train Model (single network, fixed seed); 
rng(1,'twister');
net = trainnet(XTrain,YTrain,layers,"mse",options);

%% 5. TEST PREDICTION
%First, create a table for storing the predicted response (YPred) along with
% the true response (Y).
predictions = table( ...
    Size=[numel(XTest) 2], ...
    VariableTypes=["cell","cell"], ...
    VariableNames=["Y","YPred"]);

%Make predictions on the test data using minibatchpredict.
%To prevent the function from adding padding to the test data, specify the
%mini-batch size as 1 to get RUL value for each observation in the test data.
%Set InputDataFormats as CTB because the test data is also in the same format
%as the training data.
for i = 1:numel(XTest)

    unitY = YTest{i};

    predictions.Y{i} = unitY';

    predictions.YPred{i} = minibatchpredict(net, XTest{i}, ...
        MiniBatchSize=1, ...
        InputDataFormats="CTB", ...
        ExecutionEnvironment="cpu");
end

% For Engine 12, predictions.YPred{12} might be: [175.2 174.5 173.1 ... 4.8]

%% 6. Convert cell outputs to vectors
%Before computing regression metrics, first concatenate all engine 
%trajectories into single vectors.
RUL_actual = [];
RUL_predicted = [];

for i = 1:numel(YTest)

    RUL_actual = [RUL_actual; YTest{i}(:)];
    RUL_predicted = [RUL_predicted; predictions.YPred{i}(:)];

end

size(RUL_actual)
size(RUL_predicted)

%% 7. Compute Regression Metrics
% errors over last observed cycle of each test engine, RUL capped at 125 (C-MAPSS convention) + NASA score

RULcap = 125;
yTrueLast = min(cellfun(@(c) c(end), YTest), RULcap);
yPredLast = min(cellfun(@(c) c(end), predictions.YPred), RULcap);
dLast = yPredLast - yTrueLast;                                     % d < 0: early (conservative) prediction

RMSE_external = sqrt(mean(dLast.^2));
MAE_external  = mean(abs(dLast));
Score_external = sum(exp(-dLast(dLast < 0)/13) - 1) + sum(exp(dLast(dLast >= 0)/10) - 1);   % NASA scoring function

fprintf('Test MAE  (last cycle, cap %d) = %.4f\n', RULcap, MAE_external);
fprintf('Test RMSE (last cycle, cap %d) = %.4f\n', RULcap, RMSE_external);
fprintf('Test NASA score (last cycle)   = %.1f\n', Score_external);

%% 8. Convert regression output to alarm classes

alarm_threshold = 13;

y_true_alarm = RUL_actual < alarm_threshold;
y_pred_alarm = RUL_predicted < alarm_threshold;

% Alarm Metrics

TP = sum((y_pred_alarm==1) & (y_true_alarm==1));
FP = sum((y_pred_alarm==1) & (y_true_alarm==0));
FN = sum((y_pred_alarm==0) & (y_true_alarm==1));

precision = TP/(TP+FP+eps);
recall    = TP/(TP+FN+eps);
F1        = 2*(precision*recall)/(precision+recall+eps);

fprintf('Alarm Precision: %.3f\n', precision);
fprintf('Alarm Recall   : %.3f\n', recall);
fprintf('Alarm F1-score : %.3f\n', F1);
%% Optional-Three-Class Comparison (Cycle-level results)

Ytrue = categorical(repmat("normal",length(RUL_actual),1), ...
                   ["alarm","warning","normal"]);

Ypred = Ytrue;

Ytrue(RUL_actual < 13) = "alarm";
Ytrue(RUL_actual >=13 & RUL_actual <38) = "warning";

Ypred(RUL_predicted <13) = "alarm";
Ypred(RUL_predicted >=13 & RUL_predicted <38) = "warning";

confusionchart(Ytrue,Ypred)
confMat = confusionmat(Ytrue,Ypred)

%Compute Alarm F-1 score
loss_cnn = alarmF1Loss(Ytrue,Ypred);

fprintf('Alarm F1 Loss = %.4f\n',loss_cnn);
fprintf('Alarm F1      = %.4f\n',1-loss_cnn);

%% 9. ENGINE-LEVEL ALARM EVALUATION
% Worst-case trajectory aggregation
%
% An engine is classified as ALARM if at least one cycle in its
% trajectory has a predicted RUL < 13 cycles.
%
% The true engine-level alarm status is determined from the
% final observed cycle of each engine.

alarm_threshold = 13;

% Number of test engines
nEngines = numel(YTest);

% Engine IDs
engineIDs = unique(TestData1sfnr.Engine_ID);

% Initialize engine-level logical vectors
engine_true_alarm = false(nEngines,1);
engine_pred_alarm = false(nEngines,1);

for i = 1:nEngines

    % TRUE ENGINE-LEVEL ALARM STATUS
    % Final observed cycle determines the true engine condition

    true_RUL = YTest{i}(:);

    engine_true_alarm(i) = ...
        true_RUL(end) < alarm_threshold;


    % PREDICTED ENGINE-LEVEL ALARM STATUS
    % Worst-case trajectory aggregation:
    % if ANY cycle is predicted as alarm, the engine is alarm

    pred_RUL = predictions.YPred{i}(:);

    engine_pred_alarm(i) = ...
        any(pred_RUL < alarm_threshold);

end


% ENGINE-LEVEL CONFUSION COUNTS

TP_engine = sum(engine_true_alarm & engine_pred_alarm);

FP_engine = sum(~engine_true_alarm & engine_pred_alarm);

FN_engine = sum(engine_true_alarm & ~engine_pred_alarm);

TN_engine = sum(~engine_true_alarm & ~engine_pred_alarm);


% ENGINE-LEVEL ALARM METRICS

precision_engine = TP_engine / ...
    (TP_engine + FP_engine + eps);

recall_engine = TP_engine / ...
    (TP_engine + FN_engine + eps);

F1_engine = 2 * ...
    (precision_engine * recall_engine) / ...
    (precision_engine + recall_engine + eps);


% DISPLAY ENGINE-LEVEL RESULTS

fprintf('\n============================================\n');
fprintf('ENGINE-LEVEL ALARM PERFORMANCE\n');
fprintf('Worst-case trajectory aggregation\n');
fprintf('============================================\n');

fprintf('Number of test engines       : %d\n', nEngines);
fprintf('True alarm engines           : %d\n', sum(engine_true_alarm));
fprintf('Predicted alarm engines      : %d\n', sum(engine_pred_alarm));

fprintf('TP                           : %d\n', TP_engine);
fprintf('FP                           : %d\n', FP_engine);
fprintf('FN                           : %d\n', FN_engine);
fprintf('TN                           : %d\n', TN_engine);

fprintf('Engine Alarm Recall          : %.4f\n', recall_engine);
fprintf('Engine Alarm Precision       : %.4f\n', precision_engine);
fprintf('Engine Alarm F1-score        : %.4f\n', F1_engine);
%% 10. ENGINE-LEVEL ALARM ENGINE IDs

engineIDs = unique(TestData1sfnr.Engine_ID);

True_Alarm_Engine_IDs = ...
    engineIDs(engine_true_alarm);

Pred_Alarm_Engine_IDs = ...
    engineIDs(engine_pred_alarm);

Correct_Alarm_Engine_IDs = ...
    engineIDs(engine_true_alarm & engine_pred_alarm);

Missed_Alarm_Engine_IDs = ...
    engineIDs(engine_true_alarm & ~engine_pred_alarm);

False_Alarm_Engine_IDs = ...
    engineIDs(~engine_true_alarm & engine_pred_alarm);


fprintf('\nTrue alarm engines:\n');
disp(True_Alarm_Engine_IDs');

fprintf('Predicted alarm engines:\n');
disp(Pred_Alarm_Engine_IDs');

fprintf('Correctly detected alarm engines:\n');
disp(Correct_Alarm_Engine_IDs');

fprintf('Missed alarm engines:\n');
disp(Missed_Alarm_Engine_IDs');

fprintf('False alarm engines:\n');
disp(False_Alarm_Engine_IDs');
