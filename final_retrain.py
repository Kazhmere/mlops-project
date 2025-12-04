import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
import shutil
import os
import shap
import matplotlib.pyplot as plt

# 1. Load Data
print("Loading Wine Quality dataset...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
data = pd.read_csv(url, sep=';')
X = data.drop('quality', axis=1)
y = data['quality']

# 2. Setup Experiment
mlflow.set_experiment("Final_Project_Wine")

with mlflow.start_run() as run:
    # Train
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X, y)
    
    # 3. Generate SHAP (Interpretability)
    print("Generating SHAP explanation...")
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig("shap_summary.png")
    plt.close()
    mlflow.log_artifact("shap_summary.png")

    # 4. Save Model for Docker
    # We save to a simple local folder "manual_model" to avoid Windows/MLflow URI path conflicts
    target_path = os.path.join(os.getcwd(), "manual_model")
    if os.path.exists(target_path):
        shutil.rmtree(target_path)
    mlflow.sklearn.save_model(rf, target_path)
    print(f"✅ Model saved to: {target_path}")