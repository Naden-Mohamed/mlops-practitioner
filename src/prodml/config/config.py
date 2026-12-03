import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="PRODML_")
    app_name: str = "prodml"
    app_version: str = "0.1.0"
    root_logger: Literal[10] = logging.DEBUG
    model_path: Path = ROOT / "models" / "sentiment_lr.joblib"
    onnx_model_path: Path = (
        ROOT / "tmp_path" / "sentiment_lr.onnx"
    )  # Tests shouldn't write to production paths ("models/")
    dataset_path: Path = ROOT / "data" / "Egypt_Tourism_Sentiment_Analysis.csv"
    test_size: float = 0.2
    random_seed: int = 42
    max_features: int = 5000


@lru_cache
def get_settings() -> Settings:
    return Settings()
