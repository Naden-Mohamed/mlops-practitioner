import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from prodml.config.config import get_settings

settings = get_settings()


class SentimentAnalyzer:
    def __init__(self, model_bundle_path: Path = settings.model_path) -> None:
        self.model_bundle_path = model_bundle_path
        with open(self.model_bundle_path, "rb") as f:
            self.feature_pipeline, self.model = pickle.load(f)

    def predict_one(self, text: str) -> np.ndarray:
        """Applies exact feature transformation matrix adjustments and returns predictions."""
        X = self.feature_pipeline.transform(text)
        return self.model.predict(X)

    def predict_batch(self, texts: list[str]) -> list[np.ndarray]:
        X = self.feature_pipeline.transform(texts)
        return [self.model.predict(X)]


if __name__ == "__main__":
    sample_payload = pd.DataFrame(
        [{"I have cold right now": "negative", "I love ice cream": "positive"}]
    )

    # pipeline = DurationPredictor("lr_baseline.pkl")
    # predictions = pipeline.predict_one(sample_payload)
    # print(f"Predicted Duration: {predictions[0]:.2f} minutes")
