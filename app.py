from fastapi import FastAPI
import pickle
import numpy as np
import uvicorn

app = FastAPI()

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.get("/")
def home():
    return {"message": "Churn Prediction Model Active"}

@app.post("/predict")
def predict(tenure: float, MonthlyCharges: float, TotalCharges: float):

    # Match EXACT model input shape
    features = np.array([[tenure, MonthlyCharges, TotalCharges]])

    prediction = model.predict(features)[0]

    return {"churn": int(prediction)}

