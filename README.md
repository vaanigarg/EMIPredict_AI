# EMI Eligibility Prediction

This project predicts whether a customer is eligible for EMI using machine learning.

## Features
- Data preprocessing
- Model training
- Model comparison using MLflow
- EMI eligibility prediction using Streamlit

## Models Used
- Logistic Regression
- Random Forest
- XGBoost

## Best Model
RandomForestClassifier

## Run the Project

Install dependencies:

pip install -r requirements.txt

Train the model:

python src/train_final_model.py

Run the app:

streamlit run app.py

## Technologies
Python, Pandas, Scikit-learn, XGBoost, MLflow, Streamlit