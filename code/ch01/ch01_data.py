"""Synthetic "Bangkok condo" data used throughout Chapter 1.

What:     a small, seeded, SYNTHETIC dataset shaped like condo listings
          (area, distance to a rail station, building age, floor) with a
          price in million baht. It is illustrative, not real market data.
Book:     Sec. 1.1 (running example), Sec. 1.3 (overfitting, regularisation).
Run:      python ch01_data.py        -> prints the first rows and the true weights
Output:   5 rows of features and prices; true weights (0.11, -0.60, -0.04, 0.02)
Runtime:  < 1 s on CPU.
"""
import numpy as np

FEATURES = ["area_m2", "dist_station_km", "age_years", "floor"]
# True model: price = b + w . x + Gaussian noise (Eq. 1.1 with Gaussian noise).
TRUE_B = 0.5
TRUE_W = np.array([0.11, -0.60, -0.04, 0.02])   # million baht per unit of each feature
NOISE_SD = 0.4                                  # sigma of the Gaussian noise, million baht


def make_condos(n=200, seed=0, n_irrelevant=0):
    """Return X: (n, 4 + n_irrelevant), y: (n,), feature names.

    n_irrelevant adds features with NO effect on price (e.g. the owner's
    birth month), to show what regularisation does with useless features.
    """
    rng = np.random.default_rng(seed)
    area = rng.uniform(22, 120, n)              # (n,)
    dist = rng.uniform(0.1, 3.0, n)             # (n,)
    age = rng.uniform(0, 30, n)                 # (n,)
    floor = rng.integers(2, 41, n).astype(float)  # (n,)
    X = np.column_stack([area, dist, age, floor])   # X: (n, 4)
    y = TRUE_B + X @ TRUE_W + rng.normal(0, NOISE_SD, n)  # y: (n,)
    names = list(FEATURES)
    if n_irrelevant:
        # Irrelevant features: drawn independently of the price.
        junk = rng.normal(0, 1, (n, n_irrelevant))     # (n, n_irrelevant)
        X = np.hstack([X, junk])
        names += [f"irrelevant_{k + 1}" for k in range(n_irrelevant)]
    return X, y, names


def make_area_curve(n=12, seed=1):
    """1-D data for the overfitting figure: price vs area with diminishing returns.

    Returns x: (n,) area in m^2, y: (n,) price in million baht.
    """
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(22, 120, n))
    return x, area_curve(x) + rng.normal(0, 0.5, n)


def area_curve(x):
    """Noise-free price curve used by make_area_curve (concave: each extra m^2 adds less)."""
    return 0.4 + 0.16 * x - 0.0005 * x**2


if __name__ == "__main__":
    X, y, names = make_condos(n=5)
    print(names, "-> price (MB)")
    for row, price in zip(X, y):
        print(np.round(row, 2), round(float(price), 2))
    print("true b:", TRUE_B, " true w:", TRUE_W)
