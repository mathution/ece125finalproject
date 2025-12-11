%% ECE 125 Final Project - Part (b): Split + Normalize
clear; clc; close all;

%% Load data from part a
load('partA_data.mat', 'Z', 'Y');   % Z: N x 5,  Y: N x 1
N = size(Z, 1);                     % number of samples

%% Train / test split (80% train, 20% test)
rng(0);                    % fix random seed for repeatability
idx = randperm(N);         % random permutation of 1..N

Ntrain    = round(0.8 * N);
train_idx = idx(1:Ntrain);
test_idx  = idx(Ntrain+1:end);

Z_train_raw = Z(train_idx, :);
Y_train_raw = Y(train_idx, :);

Z_test_raw  = Z(test_idx, :);
Y_test_raw  = Y(test_idx, :);

% Show sizes
fprintf('Training set: %4d samples\n', size(Z_train_raw, 1));
fprintf('Test set    : %4d samples\n', size(Z_test_raw, 1));

%% Normalize using only the training statistics 
% Inputs Z (5 features)
mu_Z    = mean(Z_train_raw, 1);          % 1 x 5 mean of each column
sigma_Z = std(Z_train_raw, 0, 1);        % 1 x 5 std of each column

Z_train = (Z_train_raw - mu_Z) ./ sigma_Z;
Z_test  = (Z_test_raw  - mu_Z) ./ sigma_Z;

% Output Y (scalar)
mu_Y    = mean(Y_train_raw, 1);          % scalar
sigma_Y = std(Y_train_raw, 0, 1);        % scalar

Y_train = (Y_train_raw - mu_Y) ./ sigma_Y;
Y_test  = (Y_test_raw  - mu_Y) ./ sigma_Y;

%% Have to save the data for neural net (Part c and beyond)
save('partB_data_norm.mat', ...
     'Z_train', 'Y_train', 'Z_test', 'Y_test', ...
     'mu_Z', 'sigma_Z', 'mu_Y', 'sigma_Y');

fprintf('Saved normalized data to partB_data_norm.mat\n');
