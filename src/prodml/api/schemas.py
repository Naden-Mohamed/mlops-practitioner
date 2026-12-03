from pydantic import BaseModel


class PredictRequest(BaseModel):
    review: str


class PredictionResponse(BaseModel):
    label: str
    probabilities: dict[str, float]
    model_version: str
    correlation_id: str | None = None
    latency_ms: float
    batch_variants: int | None = None
