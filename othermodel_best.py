from sklearn.datasets import fetch_openml
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, RandomizedSearchCV

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

# ===============================
# Load Boston Housing data（保持不变）
# ===============================
df = fetch_openml(data_id=531, as_frame=True)
X = df.data
y = df.target.astype(float)

X = X.apply(lambda col: col.astype(float))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)

# ===============================
# 1. LightGBM（CV 并行，模型单线程，防卡死）
# ===============================
lgb_base = LGBMRegressor(
    random_state=42,
    n_jobs=1,          # 关键：模型单线程
    verbosity=-1
)

lgb_param_dist = {
    "n_estimators": [200, 300],
    "learning_rate": [0.05, 0.1],
    "num_leaves": [15, 31],
    "min_child_samples": [5, 10],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}

lgb_search = RandomizedSearchCV(
    lgb_base,
    lgb_param_dist,
    n_iter=20,
    cv=5,
    scoring="r2",
    random_state=42,
    n_jobs=-1         # 只在 CV 层并行
)

lgb_search.fit(X_train, y_train)
lightgbm_reg = lgb_search.best_estimator_

# ===============================
# 2. XGBoost（同样的并行策略）
# ===============================
xgb_base = XGBRegressor(
    objective="reg:squarederror",
    random_state=42,
    n_jobs=1          # 同样设为单线程，行为可控
)

xgb_param_dist = {
    "n_estimators": [200, 300],
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 5],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}

xgb_search = RandomizedSearchCV(
    xgb_base,
    xgb_param_dist,
    n_iter=20,
    cv=5,
    scoring="r2",
    random_state=42,
    n_jobs=-1
)

xgb_search.fit(X_train, y_train)
xgboost_reg = xgb_search.best_estimator_

# ===============================
# 3. CatBoost（原生 CV，本身线程管理安全）
# ===============================
catboost_reg = CatBoostRegressor(
    loss_function="RMSE",
    random_seed=42,
    verbose=False,
    thread_count=1     # 保守设置，避免资源竞争
)

cat_param_dist = {
    "iterations": [200, 300],
    "learning_rate": [0.05, 0.1],
    "depth": [4, 6],
    "l2_leaf_reg": [3, 5],
}

catboost_reg.grid_search(
    cat_param_dist,
    X=X_train,
    y=y_train,
    cv=5,
    verbose=False
)

# ===============================
# Train, predict, evaluate（保持完全不变）
# ===============================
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
