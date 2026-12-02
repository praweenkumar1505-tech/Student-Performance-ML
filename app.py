import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Student Performance Predictor")
st.title("Student Performance Predictor")

# Update this filename to match your saved model file (e.g., "model.pkl")
MODEL_PATH = "model.pkl"


@st.cache_resource
def load_artifact(path):
    loaded = joblib.load(path)
    if isinstance(loaded, dict):
        # Find the estimator inside the dictionary regardless of its key name
        estimator = loaded.get("model") or next(
            (v for v in loaded.values() if hasattr(v, "predict")), None
        )
        scaler = loaded.get("scaler")
        if estimator is None:
            raise ValueError(
                f"No object with .predict() found in dictionary keys: {list(loaded.keys())}"
            )
        return estimator, scaler
    return loaded, None


model, scaler = load_artifact(MODEL_PATH)

# Input fields matching your app layout
hours_studied = st.number_input("Hours Studied", min_value=0.0, value=8.0, step=1.0)
previous_scores = st.number_input("Previous Scores", min_value=0.0, value=80.0, step=1.0)
extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])
sleep_hours = st.number_input("Sleep Hours", min_value=0.0, value=8.0, step=1.0)
sample_papers = st.number_input(
    "Sample Question Papers Practiced", min_value=0.0, value=5.0, step=1.0
)

if st.button("Predict"):
    extracurricular_encoded = 1 if extracurricular == "Yes" else 0
    features = np.array(
        [[
            hours_studied,
            previous_scores,
            extracurricular_encoded,
            sleep_hours,
            sample_papers,
        ]]
    )

    if scaler is not None:
        features = scaler.transform(features)

    raw_pred = model.predict(features)[0]
    st.success(f"Predicted Performance Index: {raw_pred:.2f}")
# from flask import Flask, render_template, request
# import joblib
# import numpy as np
#
# app = Flask(__name__)
#
# # Load the trained model
# model = joblib.load("student_performance_model.pkl")
#
# @app.route("/", methods=["GET", "POST"])
# def index():
#   prediction = None
#   form_data = {}
#
#   if request.method == "POST":
#     try:
#       # Extract values from the HTML form
#       hours_studied = float(request.form["hours_studied"])
#       previous_scores = float(request.form["previous_scores"])
#       extracurricular = int(
#           request.form["extracurricular"]
#       )  # 1 for Yes, 0 for No
#       sleep_hours = float(request.form["sleep_hours"])
#       sample_papers = float(request.form["sample_papers"])
#
#       # Keep form values to repopulate inputs after submit
#       form_data = {
#           "hours_studied": int(hours_studied),
#           "previous_scores": int(previous_scores),
#           "extracurricular": str(extracurricular),
#           "sleep_hours": int(sleep_hours),
#           "sample_papers": int(sample_papers),
#       }
#
#       # Arrange features in the exact order used during training
#       features = np.array([[
#           hours_studied,
#           previous_scores,
#           extracurricular,
#           sleep_hours,
#           sample_papers,
#       ]])
#
#       # Predict and clamp score between 0 and 100
#       raw_pred = model.predict(features)[0]
#       prediction = round(max(0.0, min(100.0, float(raw_pred))), 2)
#
#     except Exception as e:
#       prediction = f"Error: {str(e)}"
#
#   return render_template(
#       "index.html", prediction=prediction, form_data=form_data
#   )
#
#
# if __name__ == "__main__":
#   app.run(debug=True)