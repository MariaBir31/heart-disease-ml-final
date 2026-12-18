import joblib
import streamlit as st

from preprocessing import NUM_COLS, prepare_new_patient

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")


# Load the saved model once (it is NOT retrained when the app runs)
@st.cache_resource
def load_bundle():
    return joblib.load("model.joblib")


bundle = load_bundle()
model = bundle["model"]
scaler = bundle["scaler"]
feature_columns = bundle["feature_columns"]

# ---------- Options for the drop-down lists ----------
SEX = {"Female": 0, "Male": 1}
CP = {"1 – Typical angina": 1, "2 – Atypical angina": 2,
      "3 – Non-anginal pain": 3, "4 – Asymptomatic (no chest pain)": 4}
YES_NO = {"No": 0, "Yes": 1}
RESTECG = {"0 – Normal": 0, "1 – ST-T wave abnormality": 1,
           "2 – Left ventricular hypertrophy": 2}
SLOPE = {"1 – Upsloping": 1, "2 – Flat": 2, "3 – Downsloping": 3}
THAL = {"3 – Normal": 3, "6 – Fixed defect": 6, "7 – Reversible defect": 7}

# ---------- Real patients from our test set (for the demo) ----------
EXAMPLES = {
    # Patient 206: really has heart disease, model is very sure (~99%)
    "high": dict(age=58, sex="Male", cp="4 – Asymptomatic (no chest pain)",
                 trestbps=128, chol=259, fbs="No",
                 restecg="2 – Left ventricular hypertrophy", thalach=130,
                 exang="Yes", oldpeak=3.0, slope="2 – Flat", ca=2,
                 thal="7 – Reversible defect"),
    # Patient 198: really healthy, model is very sure (~3%)
    "low": dict(age=50, sex="Female", cp="2 – Atypical angina",
                trestbps=120, chol=244, fbs="No", restecg="0 – Normal",
                thalach=162, exang="No", oldpeak=1.1, slope="1 – Upsloping",
                ca=0, thal="3 – Normal"),
    # Patient 187: really has heart disease, but the model misses it (~48%)
    "borderline": dict(age=66, sex="Male", cp="2 – Atypical angina",
                       trestbps=160, chol=246, fbs="No", restecg="0 – Normal",
                       thalach=120, exang="Yes", oldpeak=0.0,
                       slope="2 – Flat", ca=3, thal="6 – Fixed defect"),
}


def load_example(name):
    for key, value in EXAMPLES[name].items():
        st.session_state[key] = value


# First run: start with the low-risk example values
if "age" not in st.session_state:
    load_example("low")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("About the model")
    st.write("**Random Forest** with 500 trees, trained on 237 patients of "
             "the UCI Cleveland Heart Disease dataset.")
    st.write("Test accuracy: **0.85** (60 patients)  \n"
             "5-fold cross-validation: **0.809 ± 0.075**  \n"
             "Recall for heart disease: **0.79**")
    st.header("Demo examples")
    st.caption("Real patients from our test set")
    st.button("High-risk patient (sick)", on_click=load_example, args=("high",))
    st.button("Low-risk patient (healthy)", on_click=load_example, args=("low",))
    st.button("Borderline patient (sick, missed)", on_click=load_example,
              args=("borderline",))
    st.caption("Team 21 · Introduction to Machine Learning")

# ---------- Main page ----------
st.title("❤️ Heart Disease Predictor")
st.write("Enter a patient's clinical and exercise-test data. The model predicts "
         "whether the patient has **heart disease** (narrowing of the heart "
         "arteries) or **no heart disease**.")

col1, col2 = st.columns(2)
with col1:
    st.number_input("Age (years)", 20, 100, key="age")
    st.selectbox("Sex", list(SEX), key="sex")
    st.selectbox("Chest pain type (cp)", list(CP), key="cp")
    st.number_input("Resting blood pressure, mm Hg (trestbps)",
                    80, 220, key="trestbps")
    st.number_input("Cholesterol, mg/dl (chol)", 100, 600, key="chol")
    st.selectbox("Fasting blood sugar > 120 mg/dl (fbs)", list(YES_NO), key="fbs")
    st.selectbox("Resting ECG (restecg)", list(RESTECG), key="restecg")
with col2:
    st.number_input("Max heart rate during exercise (thalach)",
                    60, 220, key="thalach")
    st.selectbox("Chest pain during exercise (exang)", list(YES_NO), key="exang")
    st.number_input("ST depression during exercise (oldpeak)",
                    0.0, 7.0, step=0.1, key="oldpeak")
    st.selectbox("Slope of the ST segment (slope)", list(SLOPE), key="slope")
    st.selectbox("Number of major vessels on fluoroscopy (ca)",
                 [0, 1, 2, 3], key="ca")
    st.selectbox("Thallium stress test (thal)", list(THAL), key="thal")

if st.button("Predict", type="primary", width="stretch"):
    s = st.session_state
    patient = {
        "age": s.age, "sex": SEX[s.sex], "cp": CP[s.cp],
        "trestbps": s.trestbps, "chol": s.chol, "fbs": YES_NO[s.fbs],
        "restecg": RESTECG[s.restecg], "thalach": s.thalach,
        "exang": YES_NO[s.exang], "oldpeak": s.oldpeak,
        "slope": SLOPE[s.slope], "ca": s.ca, "thal": THAL[s.thal],
    }

    # Same preprocessing as in training, then the saved scaler
    X = prepare_new_patient(patient, feature_columns)
    X_scaled = X.copy()
    X_scaled[NUM_COLS] = scaler.transform(X[NUM_COLS])

    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0][1]

    if prediction == 1:
        st.error("### Prediction: Heart disease")
    else:
        st.success("### Prediction: No heart disease")
    st.write(f"Probability of heart disease: **{probability:.0%}** "
             f"({probability * 500:.0f} of the 500 trees voted for heart disease). "
             "The model predicts heart disease when this is 50% or more.")
    st.progress(float(probability))

    with st.expander("Features the model computed from your inputs"):
        st.write(f"RiskScore (number of risk factors, 0–4): "
                 f"**{int(X['RiskScore'].iloc[0])}**")
        st.write(f"HR_percent (max heart rate / (220 − age)): "
                 f"**{X['HR_percent'].iloc[0]:.2f}**")

st.caption("Educational project only, not a medical diagnosis.")
