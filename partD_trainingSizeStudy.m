%% ECE 125 Final Project - Part (d): Effect of Training Set Size
clear; clc; close all;

%% Load normalized data from part b
load('partB_data_norm.mat', 'Z_train', 'Y_train', 'Z_test', 'Y_test');

X_full = Z_train;    
Y_full = Y_train;
Xte    = Z_test;
Yte    = Y_test;

[Nfull, input_size] = size(X_full); 
output_size = 1;
Nt = size(Xte, 1);                    

%% Fractions of training data for test
fractions = [1.0, 0.8, 0.6];          
num_cases = numel(fractions);

% Storage for [N_train, TestMSE, TestRMSE, TestNMSE, TestR2]
results = zeros(num_cases, 5);

%% Hyperparameters
hidden_size   = 16;
learning_rate = 0.02;
num_epochs    = 800;

%% Loop over each training
for c = 1:num_cases
    frac = fractions(c);
    
    % Subset of training data
    Ntr = round(frac * Nfull);
    
    rng(0);                     
    idx       = randperm(Nfull);
    train_idx = idx(1:Ntr);
    
    Xtr = X_full(train_idx, :);  
    Ytr = Y_full(train_idx, :);  
    
    fprintf('\n=== Case %d: frac = %.2f (N_{train} = %d) ===\n', c, frac, Ntr);
    
    % initialize weights (re-init for each case) 
    rng(1);                     
    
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
    
    % tRaining loop
    for epoch = 1:num_epochs
        % Forward pass (training data)
        Z1 = Xtr * W1.' + repmat(b1.', Ntr, 1);  
        A1 = max(0, Z1);
        
        Z2 = A1 * W2.' + repmat(b2.', Ntr, 1);    
        A2 = max(0, Z2);
        
        Z3 = A2 * W3.' + repmat(b3.', Ntr, 1);    
        A3 = max(0, Z3);
        
        Z4 = A3 * W4.' + repmat(b4.', Ntr, 1);   
        A4 = max(0, Z4);
        
        Z5      = A4 * W5.' + repmat(b5.', Ntr, 1);  
        Yhat_tr = Z5;
        
        Etr       = Yhat_tr - Ytr;                 
        MSE_train = mean(Etr.^2);
        
        % Backward pass
        dZ5 = (2 / Ntr) * Etr;                     
        
        dW5 = dZ5.' * A4;                          
        db5 = sum(dZ5, 1).';                       
        
        dA4 = dZ5 * W5;                            
        dZ4 = dA4 .* (Z4 > 0);                     % ReLU derivative
        
        dW4 = dZ4.' * A3;                         
        db4 = sum(dZ4, 1).';                       
        
        dA3 = dZ4 * W4;                           
        dZ3 = dA3 .* (Z3 > 0);
        
        dW3 = dZ3.' * A2;                          
        db3 = sum(dZ3, 1).';                       
        dA2 = dZ3 * W3;                            
        dZ2 = dA2 .* (Z2 > 0);
        
        dW2 = dZ2.' * A1;                         
        db2 = sum(dZ2, 1).';                      
        
        dA1 = dZ2 * W2;                            
        dZ1 = dA1 .* (Z1 > 0);
        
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
        
        % Debug print
        if mod(epoch, 200) == 0
            fprintf('  Epoch %3d: Train MSE = %.4f\n', epoch, MSE_train);
        end
    end
    
    % evaluate on test data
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
    
    Ete           = Yhat_te - Yte;
    MSE_test_final = mean(Ete.^2);
    RMSE_test      = sqrt(MSE_test_final);
    VarY           = var(Yte);
    NMSE_test      = MSE_test_final / VarY;
    R2_test        = 1 - sum(Ete.^2) / sum((Yte - mean(Yte)).^2);
    
    fprintf('  Final Test MSE  = %.4f\n', MSE_test_final);
    fprintf('  Final Test RMSE = %.4f\n', RMSE_test);
    fprintf('  Final Test NMSE = %.4f\n', NMSE_test);
    fprintf('  Final Test R^2  = %.4f\n', R2_test);
    
    % Store results: [N_train, TestMSE, TestRMSE, TestNMSE, TestR2]
    results(c, :) = [Ntr, MSE_test_final, RMSE_test, NMSE_test, R2_test];
end

%% Summarize results in a small table (test data performance)
fprintf('\nSummary: effect of training set size (on TEST data)\n');
fprintf('Frac   N_train   TestMSE   TestRMSE   TestNMSE   TestR2\n');

for c = 1:num_cases
    fprintf('%.2f   %6d   %7.4f   %8.4f   %8.4f   %7.4f\n', ...
        fractions(c), results(c, 1), results(c, 2), ...
        results(c, 3), results(c, 4), results(c, 5));
end
