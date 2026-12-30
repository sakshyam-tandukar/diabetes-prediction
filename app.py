import joblib
from predict import predict_diabetes
import streamlit as st

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("diabetes_model.joblib")

artifact = load_model()

st.title("Diabetes Prediction")
st.header("Machine Learning Application")
st.write("Welcome to my diabetes prediction project.")


with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input(
            "Enter the number of pregnancies you've had",
            min_value=0,
            max_value=17,
            value=3,
            step=1
        )
        st.caption("Number of pregnancies")
        bp = st.number_input(
            "Blood Pressure",
            min_value=0,
            max_value=122,
            value=72,
            step=1
        )
        st.caption("Diastolic, mmHg")
        insulin = st.number_input(
            "Insulin",
            min_value=0,
            max_value=744,
            value=125,
            step=1
        )
        st.caption("2-hour serum insulin, µU/mL")
        dpf = st.number_input(
            "Diabetes Pedigree function",
            min_value=0.084,
            max_value=2.329,
            value=0.383,
            step=0.001,
            format="%.3f"          
        )
        st.caption("Dataset-specific score")
    with col2:
        age = st.number_input(
            "Enter your age",
            min_value=21,
            max_value=81,
            value=29,
            step=1           
        )
        st.caption("Years")
        glucose = st.number_input(
            "Enter your glucose",
            min_value=0,
            max_value=199,
            value = 117,
            step = 1
        )
        st.caption("mg/dL")
        skt = st.number_input(
            "Skin Thickness",
            min_value=0,
            max_value=99,
            value=29,
            step=1
        )
        st.caption("mm")
        bmi = st.slider(
            "BMI",
            min_value=0.0,
            max_value=67.1,
            value=32.4,
            step=0.1            
        )
        st.caption("kg/m²")
    st.write("For glucose, blood pressure, skin thickness, insulin and BMI, enter 0 if the measurement is unavailable.")
    submitted = st.form_submit_button("Predict")
st.write("For educational purposes only. Not a medical diagnostic tool.")

if submitted:
    patient_input = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": bp,
        "SkinThickness": skt,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }
    try:
        result = predict_diabetes(patient_input, artifact)
        st.subheader("Prediction Results")
        classification = "Positive" if result["prediction"] == 1 else "Negative"
        res1, res2, res3 = st.columns(3)
        with res1:
            st.metric("Model Probability", f"{result['probability']:.2%}")
        with res2:
            st.metric("Decision Threshold", f"{result['threshold']:.2%}")
        with res3:
            st.metric("Predicted Class", classification)

        st.progress(result["probability"])

        if result["prediction"] == 1:
            st.warning("Model classification: Positive")
        else:
            st.info("Model classification: Negative")
    except ValueError as e:
        st.error(str(e))
        
with st.expander("About the model"):
    st.write("Accuracy: 72.73%")
    st.write("Precision: 58.11%")
    st.write("Recall: 79.63%")
    st.write("Specificity: 69.00%")
    st.write("F1-score: 0.6719")
    st.write("ROC-AUC: 0.8228")