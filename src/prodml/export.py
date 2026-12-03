from pathlib import Path
from typing import Any, cast

import numpy as np
from onnx import ModelProto
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from prodml.config.config import get_settings
from prodml.features import FeaturePipeline
from prodml.predict import SentimentAnalyzer


def export_to_onnx(pickle_path: Path, onnx_path: Path):
    sentiment_analyzer = SentimentAnalyzer(pickle_path)
    num_features = len(sentiment_analyzer.feature_pipeline.dv.feature_names_)
    initial_type = [("float_input", FloatTensorType([None, num_features]))]
    onnx_model = cast(
        ModelProto,
        convert_sklearn(
            sentiment_analyzer.model, initial_types=initial_type, target_opset=17
        ),
    )

    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    return onnx_model


def vectorize_for_onnx(feature_pipeline: FeaturePipeline) -> np.ndarray:
    """Run the (non-ONNX) DictVectorizer step and densify for onnxruntime."""
    X = feature_pipeline.full_pipeline()
    dense_X = cast(Any, X).toarray() if hasattr(X, "toarray") else X
    return np.asarray(dense_X, dtype=np.float32)


if __name__ == "__main__":
    settings = get_settings()
    export_to_onnx(settings.model_path, settings.onnx_model_path)
    print("Exported lr_baseline.onnx")
