"""Logistic regression is one neuron: a weighted sum followed by a sigmoid.

What:     trains scikit-learn's LogisticRegression on a toy "is this waste item
          recyclable?" problem, then recomputes its probabilities by hand as
          sigma(w . x + b), the forward pass of a single neuron.
Book:     Sec. 1.5 (Listing 1.1); Eq. (1.5) p = sigma(w^T x + b).
Run:      ~/.venvs/dlbook/bin/python shared/code/ch01_logistic_neuron.py
Output:   "max |sklearn - neuron| = 0.0" and the learned w, b.
Runtime:  < 1 s on CPU.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

# --- 1. Data: two made-up features per item -----------------------------------
rng = np.random.default_rng(0)
N = 200
X = rng.normal(0, 1, (N, 2))                 # X: (N, 2), e.g. [shininess, weight] standardised
z_true = 2.0 * X[:, 0] - 1.0 * X[:, 1] + 0.3
y = (rng.uniform(size=N) < 1 / (1 + np.exp(-z_true))).astype(int)   # y: (N,), 1 = recyclable

# --- 2. Fit with the library --------------------------------------------------
# PITFALL: LogisticRegression is L2-regularised by default (C=1.0); smaller C means
#          a STRONGER penalty, the inverse of the book's lambda.
clf = LogisticRegression(C=1.0).fit(X, y)
w, b = clf.coef_[0], clf.intercept_[0]       # w: (2,), b: scalar

# --- 3. The same prediction as one neuron -------------------------------------
z = X @ w + b                                # z: (N,)  weighted sum, Eq. (1.5)
p_neuron = 1 / (1 + np.exp(-z))              # p: (N,)  sigmoid activation
p_sklearn = clf.predict_proba(X)[:, 1]       # column 1 = P(y = 1 | x)

print("learned w =", w.round(3), " b =", round(b, 3))
print("max |sklearn - neuron| =", float(np.max(np.abs(p_sklearn - p_neuron))).__round__(12))
