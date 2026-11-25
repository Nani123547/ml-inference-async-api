"""Train offline from scikit-learn's bundled public Iris dataset."""
import json
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent


def main():
    data = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, stratify=data.target, random_state=42
    )
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, random_state=42))
    pipeline.fit(x_train, y_train)
    metrics = {
        "dataset": "scikit-learn bundled public Iris (150 rows)",
        "source": "https://archive.ics.uci.edu/dataset/53/iris",
        "split_seed": 42,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "held_out_accuracy": float(accuracy_score(y_test, pipeline.predict(x_test))),
        "note": "Small educational holdout, not evidence of production performance.",
    }
    target = ROOT / "models"
    target.mkdir(exist_ok=True)
    artifact = target / "iris.joblib"
    joblib.dump({
        "pipeline": pipeline,
        "labels": data.target_names.tolist(),
        "version": "iris-logreg-v1",
    }, artifact, compress=3)
    (target / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**metrics, "artifact_bytes": artifact.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
