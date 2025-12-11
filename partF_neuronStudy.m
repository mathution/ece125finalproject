%% ECE 125 Final Project - Part (f): Effect of Number of Neurons per Layer 
clear; clc; close all;

%% Load normalized data from part b
load('partB_data_norm.mat', 'Z_train', 'Y_train', 'Z_test', 'Y_test');

Xtr_full = Z_train;
Ytr_full = Y_train;
Xte      = Z_test;
Yte      = Y_test;

[Ntr_full, input_size] = size(Xtr_full);   
output_size = 1;
Nt = size(Xte, 1);                         % number of test samples

%% Fixed settings  
learning_rate = 0.02;
num_epochs    = 800;
act           = 'tanh';    % using best activation from Part e is ideal

%% Hidden layer sizes to test
hidden_sizes = [8, 16, 32];
num_cases    = numel(hidden_sizes);

% results are [hidden_size, TestMSE, TestRMSE, TestNMSE, TestR2]
results = zeros(num_cases, 5);

%% Loop over hidden layer sizes
for c = 1:num_cases
    H = hidden_sizes(c);
    fprintf('\n=== Case %d: hidden_size = %d ===\n', c, H);
    
    Xtr = Xtr_full;
    Ytr = Ytr_full;
    Ntr = size(Xtr, 1);
    
    % Re-init weights for this H
    rng(1);   % same seed so comparison is fair
    
    W1 = 0.1 * randn(H, input_size);
    b1 = zeros(H, 1);
    
    W2 = 0.1 * randn(H, H);
    b2 = zeros(H, 1);
    
    W3 = 0.1 * randn(H, H);
    b3 = zeros(H, 1);
    
    W4 = 0.1 * randn(H, H);
    b4 = zeros(H, 1);
    
    W5 = 0.1 * randn(output_size, H);
    b5 = zeros(output_size, 1);
    
    %% Training loop
    for epoch = 1:num_epochs
        %  Forward pass (training) 
        Z1 = Xtr * W1.' + repmat(b1.', Ntr, 1);
        A1 = apply_act(Z1, act);
        
        Z2 = A1 * W2.' + repmat(b2.', Ntr, 1);
        A2 = apply_act(Z2, act);
        
        Z3 = A2 * W3.' + repmat(b3.', Ntr, 1);
        A3 = apply_act(Z3, act);
        
        Z4 = A3 * W4.' + repmat(b4.', Ntr, 1);
        A4 = apply_act(Z4, act);
        
        Z5      = A4 * W5.' + repmat(b5.', Ntr, 1);
        Yhat_tr = Z5;                       % linear output
        
        Etr       = Yhat_tr - Ytr;
        MSE_train = mean(Etr.^2);
        
        % Backward pass
        dZ5 = (2 / Ntr) * Etr;               
        dW5 = dZ5.' * A4;                    
        db5 = sum(dZ5, 1).';                
        
        dA4 = dZ5 * W5;                     
        dZ4 = dA4 .* d_apply_act(A4, Z4, act);
        
        dW4 = dZ4.' * A3;                   
        db4 = sum(dZ4, 1).';               
        
        dA3 = dZ4 * W4;                    
        dZ3 = dA3 .* d_apply_act(A3, Z3, act);
        
        dW3 = dZ3.' * A2;                    
        db3 = sum(dZ3, 1).';                
        
        dA2 = dZ3 * W3;                      
        dZ2 = dA2 .* d_apply_act(A2, Z2, act);
        
        dW2 = dZ2.' * A1;                    
        db2 = sum(dZ2, 1).';                
        
        dA1 = dZ2 * W2;                      
        dZ1 = dA1 .* d_apply_act(A1, Z1, act);
        
        dW1 = dZ1.' * Xtr;                   
        db1 = sum(dZ1, 1).';                
        
        % Gradient descent update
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
        
        % print progress
        if mod(epoch, 200) == 0
            fprintf('  Epoch %3d: Train MSE = %.4f\n', epoch, MSE_train);
        end
    end
    
    %% Evaluate on test data
    Z1t = Xte * W1.' + repmat(b1.', Nt, 1);
    A1t = apply_act(Z1t, act);
    
    Z2t = A1t * W2.' + repmat(b2.', Nt, 1);
    A2t = apply_act(Z2t, act);
    
    Z3t = A2t * W3.' + repmat(b3.', Nt, 1);
    A3t = apply_act(Z3t, act);
    
    Z4t = A3t * W4.' + repmat(b4.', Nt, 1);
    A4t = apply_act(Z4t, act);
    
    Z5t    = A4t * W5.' + repmat(b5.', Nt, 1);
    Yhat_te = Z5t;
    
    Ete      = Yhat_te - Yte;
    MSE_test = mean(Ete.^2);
    RMSE_test = sqrt(MSE_test);
    VarY      = var(Yte);
    NMSE_test = MSE_test / VarY;
    R2_test   = 1 - sum(Ete.^2) / sum((Yte - mean(Yte)).^2);
    
    fprintf('  Final Test MSE  = %.4f\n', MSE_test);
    fprintf('  Final Test RMSE = %.4f\n', RMSE_test);
    fprintf('  Final Test NMSE = %.4f\n', NMSE_test);
    fprintf('  Final Test R^2  = %.4f\n', R2_test);
    
    % Store results: [hidden_size, TestMSE, TestRMSE, TestNMSE, TestR2]
    results(c, :) = [H, MSE_test, RMSE_test, NMSE_test, R2_test];
end

%% Summary table 
fprintf('\nSummary: effect of hidden layer size (TEST data)\n');
fprintf('H   TestMSE   TestRMSE   TestNMSE   TestR2\n');

for c = 1:num_cases
    fprintf('%2d  %7.4f   %8.4f   %8.4f   %7.4f\n', ...
        results(c, 1), results(c, 2), results(c, 3), ...
        results(c, 4), results(c, 5));
end

%% Plot yk vs yhatk on TEST set for best model (H = 32, last run)
Y_test = Yte;
Y_pred = Yhat_te;     

N_test = size(Y_test, 1);
k_test = 1:N_test;

figure;
plot(k_test, Y_test, 'k', 'LineWidth', 1.5); hold on;
plot(k_test, Y_pred, 'r--', 'LineWidth', 1.5);
grid on;
xlabel('Sample index k');
ylabel('Output');
legend('y_k (true)', '\hat{y}_k (prediction)', 'Location', 'best');
title('True vs Predicted Output on Test Set (H = 32, tanh)');

saveas(gcf, 'y_vs_yhat_test.png');

%% Local helper functions
function A = apply_act(Z, name)
    switch name
        case 'relu'
            A = max(0, Z);
        case 'sigmoid'
            A = 1 ./ (1 + exp(-Z));
        case 'tanh'
            A = tanh(Z);
        otherwise
            error('Unknown activation');
    end
end

function dA = d_apply_act(A, Z, name)
    switch name
        case 'relu'
            dA = double(Z > 0);
        case 'sigmoid'
            dA = A .* (1 - A);
        case 'tanh'
            dA = 1 - A.^2;
        otherwise
            error('Unknown activation');
    end
end
