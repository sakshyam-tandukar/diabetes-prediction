import joblib
from predict import predict_diabetes
artifact = joblib.load("diabetes_model.joblib")
patient_input = {
    "Pregnancies": 2,
    "Glucose": 145,
    "BloodPressure": 80,
    "SkinThickness": 25,
    "Insulin": 110,
    "BMI": 32.5,
    "DiabetesPedigreeFunction": 0.45,
    "Age": 42
}

result = predict_diabetes(patient_input, artifact)
print(result)