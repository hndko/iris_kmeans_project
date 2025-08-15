import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "iris_full.csv"
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "iris_logreg_pipeline.joblib"
METRICS_PATH = Path(__file__).resolve().parents[1] / "models" / "metrics.json"

def train():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["target"]).values
    y = df["target"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred).tolist()
    joblib.dump(pipe, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({"accuracy": acc, "report": report, "confusion_matrix": cm}, indent=2))
    print(f"Saved model to {MODEL_PATH}")
    print(f"Accuracy: {acc:.4f}")

if __name__ == "__main__":
    train()
