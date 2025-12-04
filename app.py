import pandas as pd
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
import mlflow.sklearn
import os

app = FastAPI()

# Load model directly from local folder
current_dir = os.getcwd()
logged_model_path = os.path.join(current_dir, "manual_model")
model = mlflow.sklearn.load_model(logged_model_path)

@app.get("/")
def read_root():
    return RedirectResponse(url="/docs")

@app.post("/predict")
def predict(fixed_acidity: float, volatile_acidity: float, citric_acid: float, 
            residual_sugar: float, chlorides: float, free_sulfur_dioxide: float, 
            total_sulfur_dioxide: float, density: float, pH: float, 
            sulphates: float, alcohol: float):
    
    data = [[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, 
             chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density, 
             pH, sulphates, alcohol]]
    
    df = pd.DataFrame(data, columns=[
        'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
        'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
        'pH', 'sulphates', 'alcohol'
    ])
    
    prediction = model.predict(df)
    return {"prediction": prediction[0]}
