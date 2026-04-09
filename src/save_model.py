import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

file_path = os.path.join(BASE_DIR, "data", "raw", "emi_prediction_dataset.csv")

print("Loading dataset...")

df = pd.read_csv(file_path, low_memory=False)

print("Dataset shape:", df.shape)

df.replace([np.inf, -np.inf], np.nan, inplace=True)

num_cols = df.select_dtypes(include=["float64", "int64"]).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

df = df.fillna(0)

cat_cols = df.select_dtypes(include=["object"]).columns

le = LabelEncoder()

for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

print("Categorical columns encoded")

df["emi_eligibility"] = (df["credit_score"] >= 700).astype(int)

X = df.drop(["emi_eligibility"], axis=1)
y = df["emi_eligibility"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

model_dir = os.path.join(BASE_DIR, "model")

if not os.path.exists(model_dir):
    os.makedirs(model_dir)

model_path = os.path.join(model_dir, "emi_model.pkl")

joblib.dump(model, model_path)

print("Model saved at:", model_path)