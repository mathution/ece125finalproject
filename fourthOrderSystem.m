function dxdt = fourthOrderSystem(t, x, u_fun)

u  = u_fun(t);    % input at time t

x1 = x(1);
x2 = x(2);
x3 = x(3);
x4 = x(4);

dx1 = x2;
dx2 = x3;
dx3 = x4;
dx4 = -24*x1 - 50*x2 - 35*x3 - 10*x4 + u;

dxdt = [dx1; dx2; dx3; dx4];
end
