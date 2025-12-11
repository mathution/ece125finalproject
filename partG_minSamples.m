%% ECE 125 Final Project - Part (g): Minimum Samples for <5% Error 
clear; clc; close all;

%% Load data
load('partB_data_norm.mat', 'Z_train', 'Y_train', 'Z_test', 'Y_test');

X_full = Z_train;
Y_full = Y_train;
Xte    = Z_test;
Yte    = Y_test;

[Nfull, input_size] = size(X_full);
output_size = 1;
Nt = size(Xte, 1);                 % number of test samples

%% Network & training config from earlier
act           = 'tanh';          
hidden_size   = 16;                
learning_rate = 0.02;
num_epochs    = 800;

%% Training sizes to test
N_list    = [50, 100, 150, 200, 300, 400, 500, 600, Nfull];
num_cases = numel(N_list);

results = zeros(num_cases, 3);

%% Loop for over different training set sizes
for i = 1:num_cases
    Ntr = N_list(i);
    fprintf('\n=== Case %d: N_train = %d ===\n', i, Ntr);
    
    % Choose Ntr samples 
    rng(0);                         % fixed seed
    idx = randperm(Nfull, Ntr);
    Xtr = X_full(idx, :);           
    Ytr = Y_full(idx, :);           
    
    rng(1);                         
    
    H  = hidden_size;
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
        % Forward pass (training)
        Z1 = Xtr * W1.' + repmat(b1.', Ntr, 1);
        A1 = apply_act(Z1, act);
        
        Z2 = A1 * W2.' + repmat(b2.', Ntr, 1);
        A2 = apply_act(Z2, act);
        
        Z3 = A2 * W3.' + repmat(b3.', Ntr, 1);
        A3 = apply_act(Z3, act);
        
        Z4 = A3 * W4.' + repmat(b4.', Ntr, 1);
        A4 = apply_act(Z4, act);
        
        Z5      = A4 * W5.' + repmat(b5.', Ntr, 1);
        Yhat_tr = Z5;
        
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
        
        if mod(epoch, 200) == 0
            fprintf('  Epoch %3d: Train MSE = %.4f\n', epoch, MSE_train);
        end
    end
    
    %% Test evaluation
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
    VarY     = var(Yte);
    NMSE_test = MSE_test / VarY;
    
    fprintf('  Final Test MSE  = %.4f\n', MSE_test);
    fprintf('  Final Test NMSE = %.4f\n', NMSE_test);
    
    
    results(i, :) = [Ntr, MSE_test, NMSE_test];
end

%% Summary and minimum N with NMSE <= 0.05
fprintf('\nSummary: NMSE vs N_{train} (TEST data)\n');
fprintf('N_train   TestMSE   TestNMSE\n');

for i = 1:num_cases
    fprintf('%6d   %7.4f   %8.4f\n', ...
        results(i, 1), results(i, 2), results(i, 3));
end

% Find smallest N with NMSE <= 0.05
idx_ok = find(results(:, 3) <= 0.05);

if ~isempty(idx_ok)
    [~, k]    = min(results(idx_ok, 1));
    best_idx  = idx_ok(k);
    N_min     = results(best_idx, 1);
    fprintf('\nMinimum N_{train} with NMSE <= 0.05 is %d samples.\n', N_min);
else
    fprintf('\nNo N_{train} in the tested list achieved NMSE <= 0.05.\n');
end

%% helper functions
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
