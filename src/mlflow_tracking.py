import pandas as pd
import numpy as np
import re
import os

import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from xgboost import XGBClassifier, XGBRegressor


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(BASE_DIR, "data", "raw", "emi_prediction_dataset.csv")

print("Dataset path:", file_path)

df = pd.read_csv(file_path, low_memory=False)

print("Dataset loaded:", df.shape)


def fix_numeric(val):
    try:
        s = str(val).strip()
        s = re.sub(r"[^0-9.]", "", s)

        if s.count(".") > 1:
            parts = s.split(".")
            s = parts[0] + "." + "".join(parts[1:])

        return float(s)
    except:
        return np.nan


for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].apply(fix_numeric)


df.replace([np.inf, -np.inf], np.nan, inplace=True)


num_cols = df.select_dtypes(include=['float64','int64']).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())


df = df.fillna(0)

print("Remaining rows:", df.shape)
print("NaN count:", df.isna().sum().sum())

print("After cleaning:", df.shape)


df["emi_eligibility"] = (df["credit_score"] >= 700).astype(int)
df["max_monthly_emi"] = df["monthly_salary"] * 0.4


X = df.drop(["emi_eligibility", "max_monthly_emi", "monthly_salary"], axis=1)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X = scaler.fit_transform(X)

y_class = df["emi_eligibility"]
y_reg = df["max_monthly_emi"]


X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_class, test_size=0.2, random_state=42
)

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)


mlflow.set_experiment("EMI_Prediction_Project")


with mlflow.start_run(run_name="Logistic_Regression"):

    model = LogisticRegression(max_iter=500)

    model.fit(X_train_c, y_train_c)

    preds = model.predict(X_test_c)

    acc = accuracy_score(y_test_c, preds)

    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(model, name="model")


with mlflow.start_run(run_name="RandomForest_Classifier"):

    model = RandomForestClassifier(n_estimators=50, n_jobs=-1)

    model.fit(X_train_c, y_train_c)

    preds = model.predict(X_test_c)

    acc = accuracy_score(y_test_c, preds)

    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(model, name="model")


with mlflow.start_run(run_name="XGBoost_Classifier"):

    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        n_jobs=-1,
        eval_metric="logloss"
    )

    model.fit(X_train_c, y_train_c)

    preds = model.predict(X_test_c)

    acc = accuracy_score(y_test_c, preds)

    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(model, name="model")


with mlflow.start_run(run_name="Linear_Regression"):

    model = LinearRegression()

    model.fit(X_train_r, y_train_r)

    preds = model.predict(X_test_r)

    rmse = np.sqrt(mean_squared_error(y_test_r, preds))

    mlflow.log_metric("RMSE", rmse)

    mlflow.sklearn.log_model(model, name="model")


with mlflow.start_run(run_name="RandomForest_Regressor"):

    model = RandomForestRegressor(n_estimators=50, n_jobs=-1)

    model.fit(X_train_r, y_train_r)

    preds = model.predict(X_test_r)

    rmse = np.sqrt(mean_squared_error(y_test_r, preds))

    mlflow.log_metric("RMSE", rmse)

    mlflow.sklearn.log_model(model, name="model")


with mlflow.start_run(run_name="XGBoost_Regressor"):

    model = XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        n_jobs=-1
    )

    model.fit(X_train_r, y_train_r)

    preds = model.predict(X_test_r)

    rmse = np.sqrt(mean_squared_error(y_test_r, preds))

    mlflow.log_metric("RMSE", rmse)

    mlflow.sklearn.log_model(model, name="model")


print("Training finished and models logged to MLflow.")