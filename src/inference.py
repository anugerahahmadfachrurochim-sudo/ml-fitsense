from pathlib import Path
import joblib
import pandas as pd
from .features import build_features
from .models import ALL_FEATURES


class ActivityPredictor:
    def __init__(self, model_dir: Path):
        self.calorie = joblib.load(model_dir / "calorie_model.joblib")
        self.intensity = joblib.load(model_dir / "intensity_model.joblib")

    def predict(self, activity: dict) -> dict:
        frame = build_features(pd.DataFrame([activity]))
        intensity = self.intensity.predict(frame[ALL_FEATURES])[0]
        probabilities = self.intensity.predict_proba(frame[ALL_FEATURES])[0]
        return {
            "calories": float(self.calorie.predict(frame[ALL_FEATURES])[0]),
            "intensity": intensity,
            "confidence": float(max(probabilities)),
        }
