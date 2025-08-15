import streamlit as st, joblib, pandas as pd, numpy as np
from pathlib import Path

st.set_page_config(page_title="Iris Classifier (Supervised)", page_icon="🌼", layout="centered")
st.title("🌼 Iris Classifier (Logistic Regression)")
st.write("Klasifikasi spesies Iris (setosa/versicolor/virginica) menggunakan supervised learning.")

model_path = Path(__file__).resolve().parents[1] / "models" / "iris_logreg_pipeline.joblib"
pipe = joblib.load(model_path)

with st.sidebar:
    st.header("Input Fitur")
    sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, value=5.1, step=0.1)
    sepal_width  = st.number_input("Sepal width (cm)",  min_value=0.0, value=3.5, step=0.1)
    petal_length = st.number_input("Petal length (cm)", min_value=0.0, value=1.4, step=0.1)
    petal_width  = st.number_input("Petal width (cm)",  min_value=0.0, value=0.2, step=0.1)
    if st.button("Prediksi"):
        X = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        pred = int(pipe.predict(X)[0])
        proba = pipe.predict_proba(X)[0]
        label = ["setosa", "versicolor", "virginica"][pred]
        st.success(f"Prediksi: {label} (kelas {pred})")
        st.write("Probabilitas:", { "setosa": float(proba[0]), "versicolor": float(proba[1]), "virginica": float(proba[2]) })

st.subheader("Akurasi Model & Confusion Matrix")
import json
metrics_path = Path(__file__).resolve().parents[1] / "models" / "metrics.json"
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text())
    st.write(f"Accuracy: {metrics.get('accuracy', None):.4f}")
    cm = np.array(metrics.get("confusion_matrix", []))
    if cm.size:
        st.dataframe(pd.DataFrame(cm, index=["setosa","versicolor","virginica"], columns=["setosa","versicolor","virginica"]))
