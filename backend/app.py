from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

# Load trained KNN model
model = joblib.load("model.pkl")

# Input schema
class Customer(BaseModel):
    annual_income: float
    spending_score: float

# Prediction API
@app.post("/predict")
def predict_customer(data: Customer):

    # Convert input into DataFrame
    df = pd.DataFrame([{
        "annual_income": data.annual_income,
        "spending_score": data.spending_score
    }])

    # Predict category using KNN
    prediction = model.predict(df)[0]

    return {
        "prediction": prediction
    }