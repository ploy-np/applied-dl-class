"""A leak-free scikit-learn workflow: split, scale inside a pipeline, tune by CV, test once.

What:     ridge regression on California Housing (the replacement for the retired
          Boston Housing dataset). Shows the order that avoids leakage:
          split first -> fit the scaler on training folds only -> pick lambda by
          5-fold CV on the training set -> report the test set ONCE.
Book:     Sec. 1.6 "Review: Preparing Data" (Listing 1.2); Eq. (1.11) ridge loss;
          Sec. 1.4 (train/validation/test, k-fold CV).
Run:      ~/.venvs/dlbook/bin/python shared/code/ch01_sklearn_pipeline.py
          (downloads the dataset, about 400 KB, on the first run)
Output:   best alpha 10, CV RMSE 0.728, test RMSE 0.727, test R^2 0.594
          (target unit: $100,000)
Runtime:  about 3 s on CPU.
"""
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# --- 1. Data -----------------------------------------------------------------
X, y = fetch_california_housing(return_X_y=True)   # X: (20640, 8), y: (20640,)

# --- 2. Split FIRST: the test set is locked away until the very end ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0)          # 80% train, 20% test

# --- 3. Model = preprocessing + estimator in ONE object ---------------------
# Inside cross-validation the pipeline refits the scaler on each training fold,
# so the validation fold never leaks its mean and std into training.
# PITFALL: calling StandardScaler().fit(X) on all data before splitting leaks
#          test-set statistics into the model.
model = make_pipeline(StandardScaler(), Ridge())

# --- 4. Tune lambda (scikit-learn calls it alpha) by 5-fold CV on train only -
search = GridSearchCV(
    model,
    param_grid={"ridge__alpha": [0.01, 0.1, 1, 10, 100, 1000]},  # log-spaced grid
    cv=KFold(n_splits=5, shuffle=True, random_state=0),
    scoring="neg_root_mean_squared_error")
search.fit(X_train, y_train)                       # refits the best model on all of X_train

# --- 5. Report the test set ONCE --------------------------------------------
y_pred = search.predict(X_test)
print("best alpha  :", search.best_params_["ridge__alpha"])
print("CV RMSE     :", round(-search.best_score_, 3))
print("test RMSE   :", round(mean_squared_error(y_test, y_pred) ** 0.5, 3))
print("test R^2    :", round(r2_score(y_test, y_pred), 3))
