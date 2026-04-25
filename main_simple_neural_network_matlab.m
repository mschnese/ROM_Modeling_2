clc;clear all;close all

rng('default');

%% Simple Neural Network
%load data
turbdata = load('wind_turbine_data.csv');
testidx = load('testIndex.mat');
testidx = testidx.testIndex;
trainidx = load('trainIndex.mat');
trainidx = trainidx.trainIndex;

%seperate Data
Y = turbdata(:, 7);
X = turbdata(:, 1:6);

Xtrain = X(trainidx, :);
Xtest = X(testidx, :);
Ytrain = Y(trainidx);
Ytest = Y(testidx);

%Normalize Data
[Xtrainnorm, mux, sigmax] = normalize(Xtrain);
Xtestnorm = normalize(Xtest, 'center', mux, 'scale', sigmax);

[Ytrainnorm, muy, sigmay] = normalize(Ytrain);
Ytestnorm = normalize(Ytest, 'center', muy, 'scale', sigmay);

% Train Neural Network
nn_simple = fitrnet(Xtrainnorm, Ytrainnorm, 'LayerSizes', [2], 'Activations', 'relu'); %2 neurons in 1 hidden layer

Y_train_pred = predict(nn_simple, Xtrainnorm);
Y_test_pred = predict(nn_simple, Xtestnorm);

% Calculate RSME and R2
num1 = sum((Ytrainnorm - Y_train_pred).^2);
den1 = sum((Ytrainnorm - mean(Ytrainnorm)).^2);
num2 = sum((Ytestnorm - Y_test_pred).^2);
den2 = sum((Ytestnorm - mean(Ytestnorm)).^2);

RMSE_train1 = sqrt((1/length(Ytrainnorm)) * num1)
R2_train1 = 1 - (num1 / den1)
RMSE_test1 = sqrt((1/length(Ytestnorm)) * num2)
R2_test1 = 1 - (num2 / den2)

%Plotting
figure(1)
scatter(Ytrainnorm, Y_train_pred, 15, 'filled')
xlabel('Actual Power Output')
ylabel('Predicted Power Output')
hold on
plot([-1.5 2.5], [-1.5 2.5], 'r--', 'LineWidth', 1.2)
title('Actual vs. Predicted Training Power Output')
grid on

figure(2)
scatter(Ytestnorm, Y_test_pred, 15, 'filled')
xlabel('Actual Power Output')
ylabel('Predicted Power Output')
hold on
plot([-1.5 2.5], [-1.5 2.5], 'r--', 'LineWidth', 1.2)
title('Actual vs. Predicted Test Power Output')
grid on

%% Complex Neural Network
%Creating complex NN
nn_complex = fitrnet(Xtrainnorm, Ytrainnorm, 'LayerSizes', [12, 8], 'Activations', 'relu'); %12 neurons in 1st hidden layer, 8 in second hidden layer

Y_train_pred = predict(nn_complex, Xtrainnorm);
Y_test_pred = predict(nn_complex, Xtestnorm);

%finding error metrics
num1 = sum((Ytrainnorm - Y_train_pred).^2);
den1 = sum((Ytrainnorm - mean(Ytrainnorm)).^2);
num2 = sum((Ytestnorm - Y_test_pred).^2);
den2 = sum((Ytestnorm - mean(Ytestnorm)).^2);

RMSE_train2 = sqrt((1/length(Ytrainnorm)) * num1)
R2_train2 = 1 - (num1 / den1)
RMSE_test2 = sqrt((1/length(Ytestnorm)) * num2)
R2_test2 = 1 - (num2 / den2)

%plotting
figure(3)
scatter(Ytrainnorm, Y_train_pred, 15, 'filled')
xlabel('Actual Power Output')
ylabel('Predicted Power Output')
hold on
plot([-1.5 2.5], [-1.5 2.5], 'r--', 'LineWidth', 1.2)
title('Actual vs. Predicted Training Power Output')
grid on

figure(4)
scatter(Ytestnorm, Y_test_pred, 15, 'filled')
xlabel('Actual Power Output')
ylabel('Predicted Power Output')
hold on
plot([-1.5 2.5], [-1.5 2.5], 'r--', 'LineWidth', 1.2)
title('Actual vs. Predicted Test Power Output')
grid on