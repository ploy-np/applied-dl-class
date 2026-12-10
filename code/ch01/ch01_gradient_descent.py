"""Gradient descent for linear regression, checked against the closed form.

What:     fits price = w . x + b on the synthetic condo data (ch01_data.py) by
          gradient descent on the MSE, and compares with the least-squares
          solution of the normal equations.
Book:     Sec. 1.5 (GD teaser), Eq. (1.14) update rule, Eq. (1.15) gradient of the MSE;
          Going Further box "closed form vs gradient descent".
Run:      ~/.venvs/dlbook/bin/python shared/code/ch01_gradient_descent.py
Output:   loss 68.366 -> 0.912 (step 10) -> 0.131 (step 50); GD and closed-form
          weights agree to 3 decimals; per-unit weights close to the true ones.
Runtime:  < 1 s on CPU.
"""
import numpy as np

from ch01_data import make_condos

# --- 1. Data, standardised so one learning rate suits every weight -------------
X, y, names = make_condos(n=200, seed=0)          # X: (200, 4), y: (200,)
mu, sd = X.mean(axis=0), X.std(axis=0)
Xs = (X - mu) / sd                                # Xs: (200, 4), mean 0, sd 1 per column
N, d = Xs.shape

# --- 2. Gradient descent on L(w, b) = (1/N) * ||Xs w + b - y||^2 ----------------
w, b, eta = np.zeros(d), 0.0, 0.1                 # eta: learning rate
for step in range(301):
    r = Xs @ w + b - y                            # residuals r = yhat - y: (200,)
    loss = np.mean(r ** 2)
    grad_w = 2 / N * Xs.T @ r                     # Eq. (1.15): (4, 200) @ (200,) -> (4,)
    grad_b = 2 / N * r.sum()                      # derivative w.r.t. the bias
    w -= eta * grad_w                             # Eq. (1.14): step AGAINST the gradient
    b -= eta * grad_b
    if step in (0, 10, 50, 300):
        print(f"step {step:3d}: loss {loss:.3f}")

# --- 3. Closed form: append a column of ones for the bias, solve least squares --
X1 = np.hstack([Xs, np.ones((N, 1))])             # X1: (200, 5)
theta, *_ = np.linalg.lstsq(X1, y, rcond=None)    # solves min ||X1 theta - y||^2
print("GD          w, b:", w.round(3), round(b, 3))
print("closed form w, b:", theta[:d].round(3), round(theta[d], 3))
# Undo the standardisation to read weights in million baht per original unit.
print("per-unit weights:", {k: round(float(v), 3) for k, v in zip(names, w / sd)},
      "(true: 0.11, -0.6, -0.04, 0.02)")
