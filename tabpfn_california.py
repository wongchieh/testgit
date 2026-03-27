from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import os

# TabPFN 需要
os.environ["SCIPY_ARRAY_API"] = "1"
os.environ["TABPFN_ALLOW_CPU_LARGE_DATASET"] = "1"
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

# ===============================
# Load California Housing dataset（与前面模型完全一致）
# ===============================
X, y = fetch_california_housing(as_frame=True, return_X_y=True)

# 确保数值型（与之前一致）
X = X.apply(lambda col: col.astype(float))
y = y.astype(float)

# Train-test split（与前面所有模型保持一致）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)

# ===============================
# Initialize TabPFN regressor
# ===============================
regressor = TabPFNRegressor(
    model_path="tabpfn-v2.5-regressor-v2.5_default.ckpt"
)

# 若你希望用官方 v2 默认模型，可改为：
# regressor = TabPFNRegressor.create_default_for_version(ModelVersion.V2)

# ===============================
# Train & predict
# ===============================
regressor.fit(X_train, y_train)
predictions = regressor.predict(X_test)

# ===============================
# Evaluate（评估方式与前面完全一致）
# ===============================
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("TabPFN")
print("Mean Squared Error (MSE):", mse)
print("R² Score:", r2)
print("-" * 40)
