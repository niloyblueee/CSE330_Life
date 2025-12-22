import numpy as np

# Step size
h = 0.1

# Define the function using def
def f(x):
    return x**2 * np.log(x + h) * np.tanh(x)

# Central difference derivative
def dh(f, h, x1):
    return (f(x1 + h) - f(x1 - h)) / (2*h)

# Richardson extrapolated derivative
def dh1(f, h, x1):
    return (4*dh(f, h/2, x1) - dh(f, h, x1)) / 3

# Reference derivative using very small h (numerical approximation)
def f_prime_ref(f, x):
    eps = 1e-8
    return (f(x + eps) - f(x - eps)) / (2*eps)

# Error calculation
def error_2(f, h, x):
    Y_actual = f_prime_ref(f, x)
    dh_error = dh(f, h, x) - Y_actual
    dh1_error = dh1(f, h, x) - Y_actual
    return dh_error, dh1_error

# One iteration example
x0 = 1.0

dh_val = dh(f, h, x0)
dh1_val = dh1(f, h, x0)
dh_err, dh1_err = error_2(f, h, x0)

print("dh approximation:", dh_val)
print("dh1 approximation:", dh1_val)
print("dh error:", dh_err)
print("dh1 error:", dh1_err)