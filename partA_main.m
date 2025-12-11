%% ECE 125 Final Project - Part (a): Data Generation
clear; clc; close all;

%% Time settings
Ts = 0.005;          % sampling time
Tfinal = 5;              % total simulation time
t = 0:Ts:Tfinal;    % time vector
N = length(t);      % number of samples

%% Input signal u(t), random step signal (changes every 0.1 s)
u = zeros(size(t));          % pre-allocate
stepLength = round(0.1 / Ts);        % samples per 0.1 s chunk
currentLevel = 0;                    % initialize

for k = 1:N
    if mod(k, stepLength) == 1
        % forevery 0.1 s, pick a new random value in [-1, 1]
        currentLevel = -1 + 2 * rand;
    end
    u(k) = currentLevel;
end

% Quick plot of u(t)
figure;
plot(t, u, 'LineWidth', 1.2);
xlabel('Time (s)');
ylabel('u(t)');
title('Random Step Input u(t)');
grid on;

u_fun = @(tq) interp1(t, u, tq, 'previous', 'extrap');

%% Simulate system
x0 = [0; 0; 0; 0];   % initial state
[t_sim, x_sim] = ode45(@(tau, x) fourthOrderSystem(tau, x, u_fun), t, x0);

y = x_sim(:, 1);     % output is x1

% Plot for thee system output
figure;
plot(t_sim, y, 'LineWidth', 1.2);
xlabel('Time (s)');
ylabel('y(t) = x_1(t)');
title('System Output');
grid on;

Z = [x_sim, u(:)];   
Y = y;              

% Sizes in Command Window
[NumSamples, NumFeatures] = size(Z);
[~, NumOutputs]           = size(Y);

fprintf('Z (inputs) : %4d samples  x  %d features\n', NumSamples, NumFeatures);
fprintf('Y (output) : %4d samples  x  %d output\n',   NumSamples, NumOutputs);

% Save to file for reuse
save('partA_data.mat', 't', 'Z', 'Y');
