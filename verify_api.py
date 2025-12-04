import requests
url = "http://127.0.0.1:8000/predict"
payload = {
    "fixed_acidity": 7.4, "volatile_acidity": 0.7, "citric_acid": 0.0,
    "residual_sugar": 1.9, "chlorides": 0.076, "free_sulfur_dioxide": 11.0,
    "total_sulfur_dioxide": 34.0, "density": 0.9978, "pH": 3.51,
    "sulphates": 0.56, "alcohol": 9.4
}
try:
    response = requests.post(url, params=payload)
    print("✅ Status Code:", response.status_code)
    print("✅ Response:", response.json())
except Exception as e:
    print("❌ Error:", e)
