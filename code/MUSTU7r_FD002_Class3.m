%% 1.DATA LOADING (Load Raw Data to MATLAB's Workspace)
%The 260 different engine is operating normally at the beginning,
%and develops a fault (HPC degredation) during at some point the series.
%In training set, the fault grows in magnitude until failure. In test set,
% having truncated trajectories we aim to predict RUL
clc;
clear;

% read in only one file data, assuming here that data file can fit in the memory. 
TrainData2=readtable('C:\Users\asusssd\Documents\MATLAB\PdM\Data_All_Eng\train_FD002.csv');
TestData2=readtable('C:\Users\asusssd\Documents\MATLAB\PdM\Data_All_Eng\test_FD002.csv');

%To add variablenames to training and test data;
TrainData2.Properties.VariableNames = ["Engine_ID","Time","Op_Set1","Op_Set2","Op_Set3","T2","T24","T30","T50","P2","P15","P30","Nf","Nc","epr","Ps30","phi","NRf","NRc","BPR","farB","htBleed","Nf_dmd","PcNfR_dmd","W31","W32"];
TestData2.Properties.VariableNames = ["Engine_ID","Time","Op_Set1","Op_Set2","Op_Set3","T2","T24","T30","T50","P2","P15","P30","Nf","Nc","epr","Ps30","phi","NRf","NRc","BPR","farB","htBleed","Nf_dmd","PcNfR_dmd","W31","W32"];

%% 2.DATA ANALYSIS
%Checkpoint1
head(TrainData2,3) %To see the first 3 rows of training data
summary(TrainData2);
Checkpoint1=grpstats(TrainData2, "Engine_ID", "numel");
%Checkpoint results indicate that no data corruption, missing values, 
%wrong dataset split nor sensor inconsistency
%Checkpoint2
Checkpoint2=grpstats(TrainData2, "Engine_ID", @(x) numel(unique(x)), ...
    'DataVars', {'Op_Set1','Op_Set2','Op_Set3'});
% Each engine operates under MANY different conditions during its life.

% Visualize the number of flights per engine with a histogram to make pre-evaluation
figure
histogram(TrainData2.Engine_ID,'BinMethod','integers')
xlabel('Engine No')
ylabel('Number of Flights (Cycles)')
title('Number of Flights of Engines to Failure')
Cycle_min=min(Checkpoint2.GroupCount);
Cycle_mean=mean(Checkpoint2.GroupCount);
Cycle_max=max(Checkpoint2.GroupCount);
disp(['Lowest Cycle: ', num2str(Cycle_min)]);
disp(['Mean Cycle: ', num2str(Cycle_mean)]);
disp(['Highest Cycle: ', num2str(Cycle_max)]);
% The lowest cycle is 128 of Engine Nu.244, and the highest cycle is 378 of Engine Nu.112

%View Subset of sensor signals of the first engine, determine useful data
ID1=TrainData2(TrainData2.Engine_ID==1,:);
% We have a total 21 sensors for each engine. Since that's a lot to put
% their plots on the screen at once, lets look at the first 9 sensors and last 12 sensors seperately. 
figure
for i=1:9
    subplot(3,3,i)
    plot(ID1.Time, ID1{:,5+i})
    title(ID1.Properties.VariableNames{5+i})
    xlabel('Time')
end
%We can see that the signals of the sensors don't show any degradation
%trend, so we can not understand how the condition of the system is
%changing. The reason for that is the existence of different operation conditions.
% We can apply regime-aware smoothing and feature engineering
% Regime effect is removed FIRST by normalization (Step 6: per-regime z-score of the 14 sensors),
% then smoothing and feature engineering are done on the regime-free signals.
figure
for i=1:12
    subplot(4,3,i)
    plot(ID1.Time, ID1{:,14+i})
    title(ID1.Properties.VariableNames{14+i})
    xlabel('Time')
end

%% 3.RUL CLASS DEFINITION AND GENERATION
%Revise training table data including TTF(RUL) variables.
IDs = TrainData2{:,1};
n = length(unique(IDs));
for i=1:n
    TTF(TrainData2.Engine_ID==i)=max(TrainData2.Time(TrainData2.Engine_ID==i))-TrainData2.Time(TrainData2.Engine_ID==i);
end
TrainData2.TTF=TTF';

%3.Define Classification Thresholds
%To solve this as a classification problem, we need to define what the
%classes are and where the boundaries are between them. This typically is
%something you cannot do purely from the equipment sensor data.Here we drew
%arbitrary boundaries to create three different classes. We will attempt to
%classify each point as being alarm (urgently) in need of maintenance, or having a
% warning (short) time until maintenance is needed, or normal (no maintenance need).
Thresh_alarm=13;
Thresh_warning=38;
catThreshold=[Thresh_alarm,Thresh_warning,Inf];
%If RUL<13 Alarm, 13=<RUL<38 Warning, 38=<RUL Normal

%To convert numerical TTF data to the categorical RUL data
TTFc = discretize(TrainData2.TTF,[0 Thresh_alarm Thresh_warning Inf],"categorical",["alarm" "warning" "normal"]);
TrainData2.RUL=TTFc;
%Look at spread of classes
tabulate(TrainData2.RUL);
%Alarm classes of training data are rare (%6.29). 
% If Alarm is <10% of total data, you definitely need imbalance handling.
histogram(TrainData2.RUL)

% Revise test data including TTF(RUL) variables in the same way.
engine_RULdata2=readtable('C:\Users\asusssd\Documents\MATLAB\PdM\Data_RUL_Eng\RUL_FD002.csv');
%load engine_RULdata2
IDs = TestData2{:,1};
n = length(unique(IDs));
for i=1:n
    y=max(TestData2.Time(TestData2.Engine_ID==i));
    x=y+engine_RULdata2{i,:};
    RTF(TestData2.Engine_ID==i)=x-TestData2.Time(TestData2.Engine_ID==i);
end
TestData2.TTF=RTF';
TTF_testc = discretize(RTF',[0 Thresh_alarm Thresh_warning Cycle_max],"categorical",["alarm" "warning" "normal"]);
TestData2.RUL=TTF_testc;

%% 4.ENGINE LEVEL DATA PARTITIONING (%80 for training and %20 for validation)
%To convert table data to cell array data
IDs = TrainData2{:,1};
nID = unique(IDs);
degradationData = cell(numel(nID),1);
for ct=1:numel(nID)
    idx = IDs == nID(ct);
    degradationData{ct} = TrainData2(idx,:);
end
%Split the degradation data into a training data set and a validation data set
rng('default')  % To make sure the results are repeatable by fixing the global random seed
numEnsemble = length(degradationData);
%Partition the data (%80 for training and %20 for validation)
numFold = 5;
cv = cvpartition(numEnsemble, 'KFold', numFold);
TrainData = degradationData(training(cv, 1)); %cell array data of 80 engines
TrainData2= vertcat(TrainData{:}) %raw table data of 80 engines
ValidationData = degradationData(test(cv, 1)); %cell array data of 20 engines
ValidationData2= vertcat(ValidationData{:}) %raw table data of 20 engines
% Now, raw training, validation, and test datasets are ready to save.
%save('TrainData.mat','TrainData2','ValidationData2','TestData2', 'engine_RULdata2')

%% Visualize All Sensor Data in Categories (OPTIONAL)
figure
for ii=1:9
h(ii)=subplot(3,3,ii);
scatter(h(ii), TrainData2.Time, TrainData2{:,5+ii},[], TrainData2.RUL, 'filled' );
title(h(ii), TrainData2.Properties.VariableNames{5+ii})
xlabel(h(ii),'Time')

end
figure
for ii=1:12
    h(ii)=subplot(3,4,ii);
    scatter(h(ii), TrainData2.Time, TrainData2{:,14+ii},[], TrainData2.RUL, 'filled' );
    title(h(ii), TrainData2.Properties.VariableNames{14+ii})
    xlabel(h(ii),'Time')
end
%The signals of the 21 sensors don't show any degradation trend due to the
%different operation conditions. But we should remove the same 7 sensor data of FD001
%% 5.DATA PREPROCESSING (REMOVE SAME FEATURE OF FD001)

%Select the same FD001 variables of FD002 training and test data. (Feature Selection)
%Although some deleted sensors can be usuable for FD002.
TrainData2=TrainData2(:,[1 2 3 4 5 7 8 9 12 13 14 16 17 18 19 20 22 25 26 27 28]);
ValidationData2=ValidationData2(:,[1 2 3 4 5 7 8 9 12 13 14 16 17 18 19 20 22 25 26 27 28]);
TestData2=TestData2(:,[1 2 3 4 5 7 8 9 12 13 14 16 17 18 19 20 22 25 26 27 28]);

%% 6. DATA PREPROCESSING - REGIME (OPERATING CONDITION) NORMALIZATION + SMOOTHING

%   Since FD002 changes regime almost every cycle (median segment length 1, max 7), we need to remove regime effects by 
%   applying regime normalization at first.
%   Step1 k-means regimes -> Step2 regime statistics of the 14 RAW sensors from TRAINING rows only
%   (rows after the first 10 cycles of each engine, i.e. the rows that stay in the data) -> Step3 per-regime
%   z-score of the 14 sensors (train / validation / test with TRAINING statistics) -> Step4 causal smoothing
%   over the WHOLE engine trajectory 

% Step1-Define operating regimes (cluster)
% Operating condition variables
opVars = {'Op_Set1','Op_Set2','Op_Set3'};
Xop = TrainData2{:, opVars};

% K-means clustering (6 for FD002)
numClusters = 6;

[idx, C] = kmeans(Xop, numClusters, 'Replicates',10, 'MaxIter',1000);

% Add Cluster label to datasets (validation and test: closest TRAINING centroid)
TrainData2.ClusterID = idx;
ValidationData2.ClusterID = knnsearch(C, ValidationData2{:, opVars});
TestData2.ClusterID = knnsearch(C, TestData2{:, opVars});

sensorVars = {'T24','T30','T50','P30','Nf','Nc','Ps30','phi','NRf','NRc','BPR','htBleed','W31','W32'}; % 14 sensor as input data

% Step2-Regime statistics of the 14 RAW sensors
% TRAINING data only, rows after the first 10 cycles of each engine (the rows that remain after Step 7)
rowsStat = true(height(TrainData2),1);
engines = unique(TrainData2.Engine_ID);
for e = 1:length(engines)
    idxE = find(TrainData2.Engine_ID == engines(e));
    [~, order] = sort(TrainData2.Time(idxE));
    idxE = idxE(order);
    rowsStat(idxE(1:min(10, length(idxE)))) = false;
end

regimeStats = struct();
for k = 1:numClusters
    data_k = TrainData2{rowsStat & TrainData2.ClusterID == k, sensorVars};
    mu = mean(data_k, 1);
    sigma = std(data_k, 0, 1);
    sigma(sigma == 0) = 1; % zero std protection
    regimeStats(k).mu = mu;
    regimeStats(k).sigma = sigma;
end

% Step3-Per-regime z-score of the 14 sensors (removes the operating-condition effect)
% TRAIN
Xr = TrainData2{:, sensorVars};
for k = 1:numClusters
    idx = TrainData2.ClusterID == k;
    Xr(idx,:) = (Xr(idx,:) - regimeStats(k).mu) ./ regimeStats(k).sigma;
end
TrainData2{:, sensorVars} = Xr;
% VALIDATION (training statistics)
Xr = ValidationData2{:, sensorVars};
for k = 1:numClusters
    idx = ValidationData2.ClusterID == k;
    Xr(idx,:) = (Xr(idx,:) - regimeStats(k).mu) ./ regimeStats(k).sigma;
end
ValidationData2{:, sensorVars} = Xr;
% TEST (training statistics)
Xr = TestData2{:, sensorVars};
for k = 1:numClusters
    idx = TestData2.ClusterID == k;
    Xr(idx,:) = (Xr(idx,:) - regimeStats(k).mu) ./ regimeStats(k).sigma;
end
TestData2{:, sensorVars} = Xr;

% Step4-Causal smoothing over the WHOLE engine trajectory (regime-free signals)
% TRAIN
engines = unique(TrainData2.Engine_ID);
for e = 1:length(engines)
    idxE = find(TrainData2.Engine_ID == engines(e));
    [~, order] = sort(TrainData2.Time(idxE));
    idxE = idxE(order);
    if length(idxE) >= 5
        x = TrainData2{idxE, sensorVars};
        % Pad with the first value repeated 4 times at the beginning
        x1 = [repmat(x(1,:),4,1); x];
        % Apply causal moving average [4,0] or a trailing moving average to smooth the signals slightly
        x1 = movmean(x1, [4,0]);
        % Remove padding (shift back)
        TrainData2{idxE, sensorVars} = x1(5:end,:);
    end
end
TrainData2s=TrainData2

% VALIDATION (same whole-engine smoothing)
engines = unique(ValidationData2.Engine_ID);
for e = 1:length(engines)
    idxE = find(ValidationData2.Engine_ID == engines(e));
    [~, order] = sort(ValidationData2.Time(idxE));
    idxE = idxE(order);
    if length(idxE) >= 5
        x = ValidationData2{idxE, sensorVars};
        x1 = [repmat(x(1,:),4,1); x];
        x1 = movmean(x1, [4,0]);
        ValidationData2{idxE, sensorVars} = x1(5:end,:);
    end
end
ValidationData2s=ValidationData2

% TEST (same whole-engine smoothing)
engines = unique(TestData2.Engine_ID);
for e = 1:length(engines)
    idxE = find(TestData2.Engine_ID == engines(e));
    [~, order] = sort(TestData2.Time(idxE));
    idxE = idxE(order);
    if length(idxE) >= 5
        x = TestData2{idxE, sensorVars};
        x1 = [repmat(x(1,:),4,1); x];
        x1 = movmean(x1, [4,0]);
        TestData2{idxE, sensorVars} = x1(5:end,:);
    end
end
TestData2s=TestData2
%save('TrainData2s.mat','TrainData2s','ValidationData2s','TestData2s')

ID1=TrainData2s(TrainData2s.Engine_ID==1,:);
% We have 14 sensors for each engine.
figure
for i=1:15
    subplot(5,3,i)
    plot(ID1.Time, ID1{:,5+i})
    title(ID1.Properties.VariableNames{5+i})
    xlabel('Time')
end

%After normalization, basic 14 sensor signals showed trend.
%% 7.FEATURE ENGINEERING (ENGINE-LEVEL ONLY)
%load TrainData2s
% In this step we extract features from the regime-free smoothed signals by
% making feature engineering on training data. 
% Long-term features are intentionally excluded to improve robustness
% under multiple operating conditions (FD002).
% The input of this step is now the regime-normalized and smoothed sensors
% of Step 6, so d / trend5 / trend10 measure degradation, not the 
% operating-regime switch between consecutive cycles.

% 1.Add cycle-to-cycle change (sensor(t) − sensor(t−1)) of 14 sensors 
% 2.Add short (5 cycles) average moving trends (average slopes) of 14 sensors
% (sensor(t) − sensor(t−5)) / 5. This makes slopes scale-consistent.
% 3.Add mid (10 cycles) average moving trends (average slopes) of 14 sensors 
% Trend features must be calculated within each engine trajectory.

sensorVars = {'T24','T30','T50','P30','Nf','Nc','Ps30','phi','NRf','NRc','BPR','htBleed','W31','W32'};

%Only engine-level feature engineering over the whole engine trajectory (regime-free signals)
engines = unique(TrainData2s.Engine_ID);

% Initialize feature columns
for s = 1:length(sensorVars)
    sensor = sensorVars{s};
    
    TrainData2s.(["d" + sensor]) = NaN(height(TrainData2s),1);
    TrainData2s.(sensor + "_trend5") = NaN(height(TrainData2s),1);
    TrainData2s.(sensor + "_trend10") = NaN(height(TrainData2s),1);
end

% TRAINING DATA FEATURE ENGINEERING
for e = 1:length(engines)
    
    idxE = TrainData2s.Engine_ID == engines(e);
    
    dataE = TrainData2s(idxE,:);
    dataE = sortrows(dataE, 'Time');

   for s = 1:length(sensorVars)
        sensor = sensorVars{s};
        x = dataE.(sensor);
        n = length(x);
        
        % First difference
        dx = [NaN; diff(x)];   
        
        % Short-term 5-step trend
        trend5 = NaN(n,1);
        if n >= 6
            trend5(6:end) = (x(6:end) - x(1:end-5)) / 5;
        end
        % Mid-term 10-step trend
        trend10 = NaN(n,1);
        if n >= 11
            trend10(11:end) = (x(11:end) - x(1:end-10)) / 10;
        end

        %Assign
        dataE.(["d" + sensor]) = dx;
        dataE.(sensor + "_trend5") = trend5;
        dataE.(sensor + "_trend10") = trend10; 
    end
    
    % Write back preserving order
    [~, order] = sort(dataE.Time);
    TrainData2s(idxE,:) = dataE(order,:);
    
end

%Delete first 10 rows of each engine
rowsToKeep = true(height(TrainData2s),1);
engines = unique(TrainData2s.Engine_ID);

for e = 1:length(engines)
    idxE = find(TrainData2s.Engine_ID == engines(e));
    % time order
    [~, order] = sort(TrainData2s.Time(idxE));
    idxE = idxE(order);
    
    nRemove = min(10, length(idxE));
    rowsToKeep(idxE(1:nRemove)) = false;
end

TrainData2sf = TrainData2s(rowsToKeep,:);

% For validation data, add the same features. 
engines = unique(ValidationData2s.Engine_ID);
% Initialize feature columns
for s = 1:length(sensorVars)
    sensor = sensorVars{s};
    
    ValidationData2s.(["d" + sensor]) = NaN(height(ValidationData2s),1);
    ValidationData2s.(sensor + "_trend5") = NaN(height(ValidationData2s),1);
    ValidationData2s.(sensor + "_trend10") = NaN(height(ValidationData2s),1);
end

% VALIDATION DATA FEATURE ENGINEERING
for e = 1:length(engines)
    
    idxE = ValidationData2s.Engine_ID == engines(e);
    
    dataE = ValidationData2s(idxE,:);
    dataE = sortrows(dataE, 'Time');
        
    for s = 1:length(sensorVars)
        sensor = sensorVars{s};
        x = dataE.(sensor);
        n = length(x);
        
         % First difference
        dx = [NaN; diff(x)];   
        
        % Short-term 5-step trend
        trend5 = NaN(n,1);
        if n >= 6
            trend5(6:end) = (x(6:end) - x(1:end-5)) / 5;
        end

        % Mid-term 10-step trend
        trend10 = NaN(n,1);
        if n >= 11
            trend10(11:end) = (x(11:end) - x(1:end-10)) / 10;
        end
        
        %Assign
        dataE.(["d" + sensor]) = dx;
        dataE.(sensor + "_trend5") = trend5;
        dataE.(sensor + "_trend10") = trend10;
    end
    
    % Write back preserving order
    [~, order] = sort(dataE.Time);
    ValidationData2s(idxE,:) = dataE(order,:);
    
end

%Delete first 10 rows of each engine
rowsToKeep = true(height(ValidationData2s),1);
engines = unique(ValidationData2s.Engine_ID);

for e = 1:length(engines)
    idxE = find(ValidationData2s.Engine_ID == engines(e));
    % time order
    [~, order] = sort(ValidationData2s.Time(idxE));
    idxE = idxE(order);
    
    nRemove = min(10, length(idxE));
    rowsToKeep(idxE(1:nRemove)) = false;
end

ValidationData2sf = ValidationData2s(rowsToKeep,:);

% For test data, add the same features. 
engines = unique(TestData2s.Engine_ID);

% Initialize feature columns
for s = 1:length(sensorVars)
    sensor = sensorVars{s};
    
    TestData2s.(["d" + sensor]) = NaN(height(TestData2s),1);
    TestData2s.(sensor + "_trend5") = NaN(height(TestData2s),1);
    TestData2s.(sensor + "_trend10") = NaN(height(TestData2s),1);
end

% TEST DATA FEATURE ENGINEERING
for e = 1:length(engines)
    
    idxE = TestData2s.Engine_ID == engines(e);
    
    dataE = TestData2s(idxE,:);
    dataE = sortrows(dataE, 'Time');
       
    for s = 1:length(sensorVars)
        sensor = sensorVars{s};
        x = dataE.(sensor);
        n = length(x);
        
        % First difference
        dx = [NaN; diff(x)];   
        
        % Short-term 5-step trend
        trend5 = NaN(n,1);
        if n >= 6
            trend5(6:end) = (x(6:end) - x(1:end-5)) / 5;
        end

        % Mid-term 10-step trend
        trend10 = NaN(n,1);
        if n >= 11
            trend10(11:end) = (x(11:end) - x(1:end-10)) / 10;
        end
  
         %Assign
         dataE.(["d" + sensor]) = dx;
         dataE.(sensor + "_trend5") = trend5;
         dataE.(sensor + "_trend10") = trend10;
    end
    
    % Write back preserving order
    [~, order] = sort(dataE.Time);
    TestData2s(idxE,:) = dataE(order,:);
    
end

%Delete first 10 rows of each engine
rowsToKeep = true(height(TestData2s),1);
engines = unique(TestData2s.Engine_ID);

for e = 1:length(engines)
    idxE = find(TestData2s.Engine_ID == engines(e));
    % time order
    [~, order] = sort(TestData2s.Time(idxE));
    idxE = idxE(order);
    
    nRemove = min(10, length(idxE));
    rowsToKeep(idxE(1:nRemove)) = false;
end

TestData2sf = TestData2s(rowsToKeep,:);

%save('TrainData2sf.mat','TrainData2sf','ValidationData2sf','TestData2sf')
ID1=TrainData2sf(TrainData2sf.Engine_ID==1,:)

%% 8.TRAINING DATA NORMALIZATION FOR FD002
%load TrainData2sf 

% The regime effect is already removed in Step 6 (before smoothing and feature engineering), so a
% single GLOBAL z-score of the 56 variables with TRAINING statistics is applied (as FD001 with one regime).

sensorVars = {'T24','T30','T50','P30','Nf','Nc','Ps30','phi','NRf','NRc','BPR','htBleed','W31','W32',...
    'dT24','dT30','dT50','dP30','dNf','dNc','dPs30','dphi','dNRf','dNRc','dBPR','dhtBleed','dW31','dW32',...
    'T24_trend5','T30_trend5','T50_trend5','P30_trend5','Nf_trend5','Nc_trend5','Ps30_trend5',...
    'phi_trend5','NRf_trend5','NRc_trend5','BPR_trend5','htBleed_trend5','W31_trend5','W32_trend5',...
    'T24_trend10','T30_trend10','T50_trend10','P30_trend10','Nf_trend10','Nc_trend10','Ps30_trend10',...
    'phi_trend10','NRf_trend10','NRc_trend10','BPR_trend10','htBleed_trend10','W31_trend10','W32_trend10'}; % 14 sensor + 42 features as input data

% Calculate global mean & std (TRAINING data only)
X = TrainData2sf{:, sensorVars};
mu_g = mean(X, 1);
sigma_g = std(X, 0, 1);
% zero std protection
sigma_g(sigma_g == 0) = 1;
globalStats.mu = mu_g;
globalStats.sigma = sigma_g;

% Normalize TRAIN
TrainData2sf{:, sensorVars} = (X - mu_g) ./ sigma_g;
TrainData2sfn=TrainData2sf

%% 9.VALIDATION AND TEST DATA NORMALIZATION (Global z-score with TRAINING statistics)
% Validation normalization
ValidationData2sf{:, sensorVars} = (ValidationData2sf{:, sensorVars} - mu_g) ./ sigma_g;
ValidationData2sfn=ValidationData2sf

% Test normalization
TestData2sf{:, sensorVars} = (TestData2sf{:, sensorVars} - mu_g) ./ sigma_g;
TestData2sfn=TestData2sf

ID1=TrainData2sfn(TrainData2sfn.Engine_ID==1,:);
% We have 14 sensors and 42 features for each engine.
figure
for i=1:15
    subplot(5,3,i)
    plot(ID1.Time, ID1{:,5+i})
    title(ID1.Properties.VariableNames{5+i})
    xlabel('Time')
end
figure
for i=1:15
    subplot(5,3,i)
    plot(ID1.Time, ID1{:,22+i})
    title(ID1.Properties.VariableNames{22+i})
    xlabel('Time')
end
figure
for i=1:15
    subplot(5,3,i)
    plot(ID1.Time, ID1{:,37+i})
    title(ID1.Properties.VariableNames{37+i})
    xlabel('Time')
end
figure
for i=1:12
    subplot(4,3,i)
    plot(ID1.Time, ID1{:,52+i})
    title(ID1.Properties.VariableNames{52+i})
    xlabel('Time')
end

%% 10.CREATING HEALTH INDEX AS A NEW FEATURE

rng(1,"twister"); %Fix the global random seed
basic_vars = {'T24','T30','T50','P30','Nf','Nc','Ps30','phi','NRf','NRc','BPR','htBleed','W31','W32'}; %Basic 14 sensors
% FOR TRAINING DATA
Xtrain = TrainData2sfn{:, basic_vars};
%Apply PCA (Fit PCA ONLY on training data)
[coeff, scoreTrain, latent, tsquared, explained, mu] = pca(Xtrain);
% Use first principal component (PC1) as Health Index
HI_train = scoreTrain(:,1);
%Ensure degradation direction (HI should decrease with time)
corr_val = corr(HI_train, TrainData2sfn.Time);
if corr_val > 0
    HI_train = -HI_train;
    coeff(:,1) = -coeff(:,1); % ensure consistency for projection
end

% GLOBAL NORMALIZATION
% Use training statistics ONLY
mu_HI  = mean(HI_train);
std_HI = std(HI_train);

% Avoid division by zero
if std_HI == 0
    std_HI = 1;
end

HI_train_norm = (HI_train - mu_HI) / std_HI; %HI has absolute meaning across engines

%Add HI as new feature
TrainData2sfn.HealthIndex = HI_train_norm;

%FOR VALIDATION DATA
Xval = ValidationData2sfn{:, basic_vars};
% Project validation onto TRAIN PCA space
scoreVal = (Xval - mu) * coeff;

HI_val = scoreVal(:,1);

% Apply TRAIN normalization
HI_val_norm = (HI_val - mu_HI) / std_HI;

ValidationData2sfn.HealthIndex = HI_val_norm;

%FOR TEST DATA
Xtest = TestData2sfn{:, basic_vars};
% Project test onto TRAIN PCA space
scoreTest = (Xtest - mu) * coeff;

HI_test = scoreTest(:,1);

% Apply TRAIN normalization
HI_test_norm = (HI_test - mu_HI) / std_HI;

TestData2sfn.HealthIndex = HI_test_norm;
% We have totally 57 features consist of 14 sensor data and 43 generated data
%save('TrainData2sfn.mat','TrainData2sfn','ValidationData2sfn','TestData2sfn')

% After this step for Creating Health Index as 57th feature, 
% PASS ONLY TO STEP 11A for Fixed-Feature Robustness, OR
% PASS ONLY TO STEP 11B for Domain Adapted Robustness, OR
% PASS ONLY TO STEP 11C for Common-Feature Robustness, OR
%% 11A.SELECT TOP 20 FD001 PREDICTORS (for fixed-feature robustness.)
clc;
clear;
load TrainData2sfn

rng(1,"twister"); %Fix the global random seed for reproducibility
%columns_top_pred= {'Engine_ID','Time',topFeatures{:,:},'TTF','RUL'};

%You can use below codes for fixed Top 20 predictors from FD001
%training data using baseline alarm threshold
columns_top_pred= {'Engine_ID','Time','HealthIndex','Nc','dT50','T24_trend5','dW32','dBPR','P30_trend10','dT30','phi_trend5','Ps30_trend10','W31_trend10','BPR_trend10','T50_trend10','W32_trend10','NRf_trend10','NRc_trend10','T24','Nf_trend10','T30','phi_trend10','TTF','RUL'};

TrainData2sfnr=TrainData2sfn(:, columns_top_pred);
TestData2sfnr=TestData2sfn(:, columns_top_pred);
ValidationData2sfnr=ValidationData2sfn(:, columns_top_pred);

%save('TrainData2sfnr.mat','TrainData2sfnr','ValidationData2sfnr','TestData2sfnr')

%TrainData2sfnr, preprocessed FD001-derivative 20 predictors for FD002 are ready for second pipeline. 

%% 11B.FEATURE RANKING and SELECTION OF TOP 20 PREDICTORS OF FD002
% (ONLY FOR DOMAIN ADAPTED ROBUSTNESS)
clc;
clear;
load TrainData2sfn

rng(1,"twister"); %Fix the global random seed for reproducibility

% Define feature set (same as used in normalization + HI)
featureVars = {'T24','T30','T50','P30','Nf','Nc','Ps30','phi',...
    'NRf','NRc','BPR','htBleed','W31','W32',...
    'dT24','dT30','dT50','dP30','dNf','dNc','dPs30','dphi','dNRf','dNRc','dBPR','dhtBleed','dW31','dW32',...
    'T24_trend5','T30_trend5','T50_trend5','P30_trend5','Nf_trend5','Nc_trend5','Ps30_trend5',...
    'phi_trend5','NRf_trend5','NRc_trend5','BPR_trend5','htBleed_trend5','W31_trend5','W32_trend5',...
    'T24_trend10','T30_trend10','T50_trend10','P30_trend10','Nf_trend10','Nc_trend10','Ps30_trend10',...
    'phi_trend10','NRf_trend10','NRc_trend10','BPR_trend10','htBleed_trend10','W31_trend10','W32_trend10',...
    'HealthIndex'};

X = TrainData2sfn{:, featureVars};

% Replace with your actual class label variable
Y = TrainData2sfn.RUL;

% Feature ranking using mRMR on training data
[idx, scores] = fscmrmr(X, Y);
rankedFeatures = featureVars(idx);

% Select top-k features
k = 20;  
topFeatures = rankedFeatures(1:k);
topScores   = scores(idx(1:k));

T2 = table(topFeatures', topScores', ...
    'VariableNames', {'Feature','mRMR_Score'});

disp(T2)
%save selectedFeatures2.mat topFeatures



rng(1,"twister"); %Fix the global random seed for reproducibility
columns_top_pred= {'Engine_ID','Time',topFeatures{:,:},'TTF','RUL'};

TrainData2sfnr2=TrainData2sfn(:, columns_top_pred);
TestData2sfnr=TestData2sfn(:, columns_top_pred);
ValidationData2sfnr=ValidationData2sfn(:, columns_top_pred);

%save('TrainData2sfnr2.mat','TrainData2sfnr2','ValidationData2sfnr','TestData2sfnr')
%TrainData2sfnr2, preprocessed 20 predictors only from FD002, are ready for second pipeline.

%% 11C.FEATURE RANKING and SELECTION OF COMMON TOP 20 PREDICTORS (FD001+FD002)
%(IF ONLY COMMON-FEATURE STRATEGY FOR CROSS-CONDITION ROBUSTNESS THEN APPLY THIS)

clc;
clear;

%Ranking 57 features of FD002
load TrainData2sfn
rng(1,"twister"); %Fix the global random seed for reproducibility

% Define feature set (same as used in normalization + HI)
featureVars = {'T24','T30','T50','P30','Nf','Nc','Ps30','phi',...
    'NRf','NRc','BPR','htBleed','W31','W32',...
    'dT24','dT30','dT50','dP30','dNf','dNc','dPs30','dphi','dNRf','dNRc','dBPR','dhtBleed','dW31','dW32',...
    'T24_trend5','T30_trend5','T50_trend5','P30_trend5','Nf_trend5','Nc_trend5','Ps30_trend5',...
    'phi_trend5','NRf_trend5','NRc_trend5','BPR_trend5','htBleed_trend5','W31_trend5','W32_trend5',...
    'T24_trend10','T30_trend10','T50_trend10','P30_trend10','Nf_trend10','Nc_trend10','Ps30_trend10',...
    'phi_trend10','NRf_trend10','NRc_trend10','BPR_trend10','htBleed_trend10','W31_trend10','W32_trend10',...
    'HealthIndex'};

X = TrainData2sfn{:, featureVars};

% Replace with your actual class label variable
Y = TrainData2sfn.RUL;

% Feature ranking using mRMR on training data
[idx, scores] = fscmrmr(X, Y);
rankedFeatures = featureVars(idx);

% Select top-k features
k = 57;  
topFeatures = rankedFeatures(1:k);
topScores   = scores(idx(1:k));

T2c = table(topFeatures', topScores', ...
    'VariableNames', {'Feature','mRMR_Score'});

disp(T2c)

%Ranking 57 features of FD001
load TrainData1sfn
rng(1,"twister"); %Fix the global random seed for reproducibility
X = TrainData1sfn{:, featureVars};

% Replace with your actual class label variable
Y = TrainData1sfn.RUL;

% Feature ranking using mRMR on training data
[idx, scores] = fscmrmr(X, Y);
rankedFeatures = featureVars(idx);

% Select top-k features
k = 57;  
topFeatures = rankedFeatures(1:k);
topScores   = scores(idx(1:k));

T1c = table(topFeatures', topScores', ...
    'VariableNames', {'Feature','mRMR_Score'});

disp(T1c)
%save T1c

% T1c: FD001 mRMR ranking
% T2c: FD002 mRMR ranking
% Both tables contain:
%   Feature       mRMR_Score
%   57 rows
%load T1c

% 1. Make sure Feature is a string variable
T1c.Feature = string(T1c.Feature);
T2c.Feature = string(T2c.Feature);

% 2. Align T2c with T1c according to Feature names
[isMember, idxT2] = ismember(T1c.Feature, T2c.Feature);

% Check that every FD001 feature exists in FD002
if ~all(isMember)
    error('Some features in T1c are missing from T2c.');
end

% Reorder T2c so that the feature order is identical to T1c
T2_aligned = T2c(idxT2,:);

% 3. Calculate the mean mRMR score
CommonRanking = table;

CommonRanking.Feature = T1c.Feature;
CommonRanking.FD001_Score = T1c.mRMR_Score;
CommonRanking.FD002_Score = T2_aligned.mRMR_Score;

CommonRanking.Mean_mRMR_Score = ...
    (CommonRanking.FD001_Score + CommonRanking.FD002_Score) / 2;

% 4. Sort according to the mean mRMR score
CommonRanking = sortrows(CommonRanking, ...
    'Mean_mRMR_Score', 'descend');

% 5. Select the common top 20 features
CommonTop20 = CommonRanking(1:20,:);

% 6. Display the results
disp('Common Top-20 Features:')
disp(CommonTop20)

%Apply 20 common predictors to the FD001 development/training data
topFeatures=CommonTop20.Feature;
%save selectedFeatures3.mat topFeatures

rng(1,"twister"); %Fix the global random seed for reproducibility
columns_top_pred= {'Engine_ID','Time',topFeatures{:,:},'TTF','RUL'};

TrainData2sfnr3=TrainData2sfn(:, columns_top_pred);
TestData2sfnr=TestData2sfn(:, columns_top_pred);
ValidationData2sfnr=ValidationData2sfn(:, columns_top_pred);
%save('TrainData2sfnr3.mat','TrainData2sfnr3','ValidationData2sfnr','TestData2sfnr')

%TrainData2sfnr3, common top20 predictors from FD001 and FD002, are ready for second pipeline.

%% 12.SECOND PIPELINE
%clc;
%clear;
maxNumCompThreads(1);  %Single thread should be used for reproducibility
assert(maxNumCompThreads == 1, 'Not single-threaded.');

%load TrainData2sfnr %for fixed-feature robustness analysis

%load TrainData2sfnr2 %for domain-adapted robustness analysis
%TrainData2sfnr=TrainData2sfnr2;

%load TrainData2sfnr3 %for common-feature robustness analysis
%TrainData2sfnr=TrainData2sfnr3;


rng(1,"twister"); %Fix the global random seed

% Step1-Extract variables
predictorNames = TrainData2sfnr.Properties.VariableNames;
predictorNames = setdiff(predictorNames, {'Engine_ID', 'Time','TTF','RUL'},'stable');

X = TrainData2sfnr(:, predictorNames);
Y = TrainData2sfnr.RUL;

classOrder = ["alarm","warning","normal"];
Y = categorical(lower(string(Y)), classOrder);

groups = TrainData2sfnr.Engine_ID; % Create group vector
TTF = TrainData2sfnr.TTF;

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
% Already defined

%% 13A Train Ensemble Bag (Global Bayesian Hyperparameter optimization + Group-Aware CV) on Training Data

% Define related COST matrix (Coming from first pipeline, Stage 1)
costMatrix = [0 8 9;
              9  0  1;
              10  1  0];

% Global Bayesian optimization for AlarmF1Loss
%Bag
optimVars = [
    optimizableVariable('NumLearningCycles',[10 500],'Type','integer')
    optimizableVariable('MaxNumSplits',[400 41271],'Type','integer') % 41271 is MaxNumSplits for FD002 Training Data (Total rows-1)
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

%% 13B. FINAL MODEL WITH NEW PARAMETERS AND FINAL COST MATRIX SELECTION ON VALIDATION DATA

%Take best hyperparameters
%OPTION1: Automatic calculation with using STEP 13A
%bestParams_ens = resultsBO.XAtMinObjective;

%OPTION2: MANUEL calculation without using STEP 13A 
%bestParams_ens.NumLearningCycles=396;
%bestParams_ens.MaxNumSplits=5449;
%bestParams_ens.MinLeafSize=7;
%bestParams_ens.NumVariablesToSample=9;
%costMatrix = [0 8 9;
         %     9  0  1;
          %    10  1  0];

%For fixed-feature and common-feature robustness, use below optimized parameters of FD0001 dataset 
bestParams_ens.NumLearningCycles=272;
bestParams_ens.MaxNumSplits=15174;
bestParams_ens.MinLeafSize=1;
bestParams_ens.NumVariablesToSample=5;
costMatrix = [0 9 10;
              8  0  1;
              9  1  0];

% STEP 13B1-Train FINAL model (FULL DATA)

t = templateTree( ...
    'MaxNumSplits', bestParams_ens.MaxNumSplits, ...
    'MinLeafSize', bestParams_ens.MinLeafSize, ...
    'NumVariablesToSample', bestParams_ens.NumVariablesToSample);

assert(maxNumCompThreads == 1, 'Not single-threaded.');
rng(999,"twister");

finalModel_ensb2 = fitcensemble( ...
    X, Y, ...
    'Method','Bag', ...
    'Learners', t, ...
    'NumLearningCycles', bestParams_ens.NumLearningCycles, ...
    'Cost', costMatrix ...
);

% This is our deployed model with initial cost matrix
disp(finalModel_ensb2.ClassNames)
finalModel=finalModel_ensb2;


% STEP 13B2 - COST MATRIX SELECTION ON VALIDATION DATA
% The final model of STEP 13B1 is retrained with each of the 5 Stage 1 cost matrices (same BO hyperparameters, same
% full training data, same seed 999). Each model predicts the validation data with predict (default labels, no
% thresholds); the cost matrix with the highest validation alarm F1 is selected and its model becomes finalModel.
% Retraining is needed: in fitcensemble the cost already enters the training (not only the prediction), so only
% changing finalModel.Cost after training would not give the same model.
% Tie rule: if several costs share the highest F1, the Stage 1 cost (costMatrix of STEP 13A) is kept when it is among
% them, otherwise the first one in the list.
costNames = {'7-8-9-10', '8-9-9-10', '9-10-9-10', '9-10-8-9', '9-10-7-8'};   % a-b-c-d = C(A,W)-C(A,N)-C(W,A)-C(N,A)
costList  = {[0 7 8; 9 0 1; 10 1 0], ...
             [0 8 9; 9 0 1; 10 1 0], ...
             [0 9 10; 9 0 1; 10 1 0], ...
             [0 9 10; 8 0 1; 9 1 0], ...
             [0 9 10; 7 0 1; 8 1 0]};
stage1Idx = find(cellfun(@(C) isequal(C, costMatrix), costList));   % Stage 1 cost used in STEPS 13A / 13B1 
assert(isscalar(stage1Idx),'costMatrix of STEP 13A is not one of the 5 Stage 1 cost matrices.');

Xval = ValidationData2sfnr(:, predictorNames);
Yval = categorical(lower(string(ValidationData2sfnr.RUL)), classOrder);

F1val = zeros(numel(costList), 1);
models_cost = cell(numel(costList), 1);
for c = 1:numel(costList)
    rng(999,"twister");                                  % same seed as STEP 13B1 -> the Stage 1 cost reproduces finalModel_ensb
    models_cost{c} = fitcensemble( ...
        X, Y, ...
        'Method','Bag', ...
        'Learners', t, ...                               % template of STEP 13B1 (BO hyperparameters)
        'NumLearningCycles', bestParams_ens.NumLearningCycles, ...
        'Cost', costList{c} ...
    );
    Yval_pred_c = categorical(predict(models_cost{c}, Xval), classOrder);
    F1val(c) = 1 - alarmF1Loss(Yval, Yval_pred_c);
end

% Check: the model retrained with the Stage 1 cost must equal the STEP 13B1 model (same data, seed, parameters)
if ~isequal(predict(models_cost{stage1Idx}, Xval), predict(finalModel_ensb2, Xval))
    warning('Model with the Stage 1 cost does not reproduce finalModel_ensb of STEP 13B1 (check seed / threads).');
end

% Select the cost with the highest validation alarm F1 (tie rule above)
bestSet = find(F1val == max(F1val));
if ismember(stage1Idx, bestSet), bestCostIdx = stage1Idx; else, bestCostIdx = bestSet(1); end

CostTable = table(costNames', F1val, (1:numel(costList))' == stage1Idx, (1:numel(costList))' == bestCostIdx, ...
    'VariableNames', {'Cost', 'ValidationAlarmF1', 'Stage1Cost', 'Selected'});
disp(CostTable)
fprintf('Selected cost matrix: %s (validation alarm F1 = %.4f) | Stage 1 cost %s (validation alarm F1 = %.4f)\n', ...
    costNames{bestCostIdx}, F1val(bestCostIdx), costNames{stage1Idx}, F1val(stage1Idx));

% The selected cost and its model are used from here on (validation check below, STEP 14A / 14B thresholds, STEP 15)
costMatrix = costList{bestCostIdx};
finalModel_ensb2 = models_cost{bestCostIdx};

% This is our final deployed model
finalModel = finalModel_ensb2;
disp('Cost matrix of the final model:'); disp(finalModel.Cost)
%save('finalModel_ensb2.mat','finalModel_ensb2','finalModel')
%load finalModel_ensb2

%% STEP 14A-THRESHOLD TUNING for Alarm Class (on VALIDATION Data)

assert(maxNumCompThreads == 1, 'Not single-threaded.'); 
classOrder = ["alarm","warning","normal"];
Xval = ValidationData2sfnr(:, predictorNames);
Yval = ValidationData2sfnr.RUL;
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

%% STEP 14B-THRESHOLD TUNING FOR WARNING CLASS (on VALIDATION Data)
assert(maxNumCompThreads == 1, 'Not single-threaded.'); 
classOrder = ["alarm","warning","normal"];

Xval = ValidationData2sfnr(:, predictorNames);
Yval = categorical(lower(string(ValidationData2sfnr.RUL)), classOrder);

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


%% 15.APPLY FIXED THRESHOLDS of FD001 OR NEW THRESHOLDS OF FD002 ON FD002 TEST DATA 

%Define the same calibrated thresholds of Ensemble Bagged Trees FD001
%tAlarm_fixed=0.42608;
%bestTW=0.33244;

classOrder = ["alarm","warning","normal"];

Xtest = TestData2sfnr(:, predictorNames);
Ytest = categorical(lower(string(TestData2sfnr.RUL)), classOrder);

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

confusionchart(Ytest, Ypred_test);
%Cycle-level test Confusion Matrix is appeared
Xp_test=tabulate(Ypred_test)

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

%We obtained the cycle-level results. Now it is time to make
%cycle-to-engine level transformation


%% 16. ENGINE-LEVEL TRANSFORMATION (Basic worst-case/any-alarm engine aggregation)

engineIDs = unique(TestData2sfnr.Engine_ID);

engine_pred_noStrategy = strings(length(engineIDs),1);
engine_true = strings(length(engineIDs),1);

for i = 1:length(engineIDs)

    idx = TestData2sfnr.Engine_ID == engineIDs(i);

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
