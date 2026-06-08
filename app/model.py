from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "iris.joblib"


class IrisPredictor:
    def __init__(self, path: Path = MODEL_PATH):
        # Only load this repository's trusted artifact, never an uploaded pickle.
        artifact = joblib.load(path)
        self.pipeline = artifact["pipeline"]
        self.labels = artifact["labels"]
        self.version = artifact["version"]

    def __call__(self, features: list[float]) -> dict:
        probabilities = self.pipeline.predict_proba([features])[0]
        index = int(probabilities.argmax())
        return {
            "species": self.labels[index],
            "probability": round(float(probabilities[index]), 6),
            "model_version": self.version,
        }
