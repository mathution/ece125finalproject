%% ECE 125 Final Project - Part (c): Baseline Deep Neural Network
clear; clc; close all;

%% Load normalized data from Part b
load('partB_data_norm.mat', 'Z_train', 'Y_train', 'Z_test', 'Y_test');

Xtr = Z_train;    
Ytr = Y_train;    
Xte = Z_test;    
Yte = Y_test;    

[Ntr, input_size] = size(Xtr);   
output_size = 1;

%% Network architecture (4 hidden layers, 16 neurons each)
hidden_size = 16;

% Reminder for the weight sizes:
% W1: 16 x 5
% W2: 16 x 16
% W3: 16 x 16
% W4: 16 x 16
% W5:  1 x 16

%% Hyperparameters
learning_rate = 0.02;
num_epochs    = 800;

%% Initialize weights and biases (small random values)
rng(1);   % fix seed for repeatability

W1 = 0.1 * randn(hidden_size, input_size);
b1 = zeros(hidden_size, 1);

W2 = 0.1 * randn(hidden_size, hidden_size);
b2 = zeros(hidden_size, 1);

W3 = 0.1 * randn(hidden_size, hidden_size);
b3 = zeros(hidden_size, 1);

W4 = 0.1 * randn(hidden_size, hidden_size);
b4 = zeros(hidden_size, 1);

W5 = 0.1 * randn(output_size, hidden_size);
b5 = zeros(output_size, 1);

%% MSE vs epochs
MSE_train_hist = zeros(num_epochs, 1);
MSE_test_hist  = zeros(num_epochs, 1);

Nt = size(Xte, 1);   % this is the number of test samples

%% Training loop (usin a full-batch gradient descent)
for epoch = 1:num_epochs

    % Forward pass (training data)
    % Layer 1 (ReLU)
    Z1 = Xtr * W1.' + repmat(b1.', Ntr, 1);   % Ntr x 16
    A1 = max(0, Z1);                          % ReLU
    
    % Layer 2 (ReLU)
    Z2 = A1 * W2.' + repmat(b2.', Ntr, 1);    % Ntr x 16
    A2 = max(0, Z2);
    
    % Layer 3 (ReLU)
    Z3 = A2 * W3.' + repmat(b3.', Ntr, 1);    % Ntr x 16
    A3 = max(0, Z3);
    
    % Layer 4 (ReLU)
    Z4 = A3 * W4.' + repmat(b4.', Ntr, 1);    % Ntr x 16
    A4 = max(0, Z4);
    
    % Output layer (linear)
    Z5      = A4 * W5.' + repmat(b5.', Ntr, 1);  % Ntr x 1
    Yhat_tr = Z5;                                % prediction
    
    % Training MSE
    Etr        = Yhat_tr - Ytr;                  % Ntr x 1
    MSE_train  = mean(Etr.^2);
    MSE_train_hist(epoch) = MSE_train;
    
    % Backward pass (gradients)
    % dL/dZ5 for MSE: L = mean((Yhat - Y).^2)
    dZ5 = (2 / Ntr) * Etr;                       % Ntr x 1
    
    % Gradients for W5, b5
    dW5 = dZ5.' * A4;                            % 1 x 16
    db5 = sum(dZ5, 1).';                         % 1 x 1
    
    % Backprop through layer 4 (ReLU)
    dA4 = dZ5 * W5;                              % Ntr x 16   (W5 is 1 x 16)
    dZ4 = dA4 .* (Z4 > 0);                       % ReLU derivative
    dW4 = dZ4.' * A3;                            % 16 x 16
    db4 = sum(dZ4, 1).';                         % 16 x 1
    
    % Backprop through layer 3 (ReLU)
    dA3 = dZ4 * W4;                              % Ntr x 16
    dZ3 = dA3 .* (Z3 > 0);
    dW3 = dZ3.' * A2;                            % 16 x 16
    db3 = sum(dZ3, 1).';                         % 16 x 1
    
    % Backprop through layer 2 (ReLU)
    dA2 = dZ3 * W3;                              % Ntr x 16
    dZ2 = dA2 .* (Z2 > 0);
    dW2 = dZ2.' * A1;                            % 16 x 16
    db2 = sum(dZ2, 1).';                         % 16 x 1
    
    % Backprop through layer 1 (ReLU)
    dA1 = dZ2 * W2;                              % Ntr x 16
    dZ1 = dA1 .* (Z1 > 0);
    dW1 = dZ1.' * Xtr;                           % 16 x 5
    db1 = sum(dZ1, 1).';                         % 16 x 1
    
    % ---------- Gradient descent update ----------
    W5 = W5 - learning_rate * dW5;
    b5 = b5 - learning_rate * db5;
    
    W4 = W4 - learning_rate * dW4;
    b4 = b4 - learning_rate * db4;
    
    W3 = W3 - learning_rate * dW3;
    b3 = b3 - learning_rate * db3;
    
    W2 = W2 - learning_rate * dW2;
    b2 = b2 - learning_rate * db2;
    
    W1 = W1 - learning_rate * dW1;
    b1 = b1 - learning_rate * db1;
    
    % ---------- Evaluate on test data ----------
    Z1_t = Xte * W1.' + repmat(b1.', Nt, 1);
    A1_t = max(0, Z1_t);
    
    Z2_t = A1_t * W2.' + repmat(b2.', Nt, 1);
    A2_t = max(0, Z2_t);
    
    Z3_t = A2_t * W3.' + repmat(b3.', Nt, 1);
    A3_t = max(0, Z3_t);
    
    Z4_t = A3_t * W4.' + repmat(b4.', Nt, 1);
    A4_t = max(0, Z4_t);
    
    Z5_t   = A4_t * W5.' + repmat(b5.', Nt, 1);
    Yhat_te = Z5_t;
    
    Ete       = Yhat_te - Yte;
    MSE_test  = mean(Ete.^2);
    MSE_test_hist(epoch) = MSE_test;
    
    % every 50 epochs print
    if mod(epoch, 50) == 0 || epoch == 1
        fprintf('Epoch %3d: Train MSE = %.4f, Test MSE = %.4f\n', ...
                epoch, MSE_train, MSE_test);
    end
end

%% Final values test data
MSE_test_final = MSE_test_hist(end);
RMSE_test      = sqrt(MSE_test_final);
VarY           = var(Yte);
NMSE_test      = MSE_test_final / VarY;
R2_test        = 1 - sum(Ete.^2) / sum((Yte - mean(Yte)).^2);

fprintf('\nFinal Train MSE = %.4f\n', MSE_train_hist(end));
fprintf('Final Test  MSE = %.4f\n', MSE_test_final);
fprintf('Test RMSE       = %.4f\n', RMSE_test);
fprintf('Test NMSE       = %.4f\n', NMSE_test);
fprintf('Test R^2        = %.4f\n', R2_test);

%% Plot for MSE vs epochs
figure;
plot(1:num_epochs, MSE_train_hist, 'LineWidth', 1.5); hold on;
plot(1:num_epochs, MSE_test_hist,  'LineWidth', 1.5);
xlabel('Epoch');
ylabel('MSE');
title('Training and Test MSE vs Epochs');
legend('Train', 'Test');
grid on;
