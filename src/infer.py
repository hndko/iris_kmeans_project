import sys, numpy as np, joblib
from pathlib import Path
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "iris_logreg_pipeline.joblib"

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python src/infer.py <sepal length> <sepal width> <petal length> <petal width>")
        sys.exit(1)
    feats = np.array([float(x) for x in sys.argv[1:5]]).reshape(1, -1)
    pipe = joblib.load(MODEL_PATH)
    pred = int(pipe.predict(feats)[0])
    proba = pipe.predict_proba(feats).tolist()[0]
    print({"pred": pred, "proba": proba})
