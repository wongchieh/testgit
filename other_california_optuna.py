import optuna
import numpy as np

from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

X, y = fetch_california_housing(as_frame=True, return_X_y=True)

X = X.apply(lambda col: col.astype(float))
y = y.astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)
def lgb_objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15),
        "num_leaves": trial.suggest_int("num_leaves", 16, 64),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "random_state": 42,
        "n_jobs": 1,
        "verbosity": -1,
    }

    model = LGBMRegressor(**params)
    score = cross_val_score(
        model, X_train, y_train,
        cv=5, scoring="r2", n_jobs=-1
    ).mean()
    return score


lgb_study = optuna.create_study(direction="maximize")
lgb_study.optimize(lgb_objective, n_trials=50)

lightgbm_reg = LGBMRegressor(
    **lgb_study.best_params,
    random_state=42,
    n_jobs=1,
    verbosity=-1
)
def xgb_objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": 1,
    }

    model = XGBRegressor(**params)
    score = cross_val_score(
        model, X_train, y_train,
        cv=5, scoring="r2", n_jobs=-1
    ).mean()
    return score


xgb_study = optuna.create_study(direction="maximize")
xgb_study.optimize(xgb_objective, n_trials=50)

xgboost_reg = XGBRegressor(
    **xgb_study.best_params,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=1
)
def cat_objective(trial):
    params = {
        "iterations": trial.suggest_int("iterations", 200, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15),
        "depth": trial.suggest_int("depth", 4, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        "loss_function": "RMSE",
        "random_seed": 42,
        "verbose": False,
        "thread_count": 1,
    }

    model = CatBoostRegressor(**params)
    score = cross_val_score(
        model, X_train, y_train,
        cv=5, scoring="r2", n_jobs=-1
    ).mean()
    return score


cat_study = optuna.create_study(direction="maximize")
cat_study.optimize(cat_objective, n_trials=50)

catboost_reg = CatBoostRegressor(
    **cat_study.best_params,
    loss_function="RMSE",
    random_seed=42,
    verbose=False,
    thread_count=1
)
models = {
    "LightGBM": lightgbm_reg,
    "XGBoost": xgboost_reg,
    "CatBoost": catboost_reg
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"{name}")
    print("Mean Squared Error (MSE):", mse)
    print("R² Score:", r2)
    print("-" * 40)
