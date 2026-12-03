import time

from fastapi import APIRouter, HTTPException, Request

from prodml.api.schemas import PredictionResponse, PredictRequest
from prodml.config.logging_conf import get_correlation_id

route = APIRouter()


@route.get("/health/live")
def check_health():
    return {"status": "process is up"}


@route.get("/health/ready")
def load_model(request: Request):
    if request.app.state.model:
        return {"status": "model is loaded"}
    else:
        raise AttributeError()


@route.post("/predict")
def predict(request: Request, data: PredictRequest) -> PredictionResponse:
    start_time = time.perf_counter()

    if not data.review:
        request.app.state.logger.warning(
            "Input value not found",
        )

    try:
        prediction = request.app.state.model.predict(data.review)
    except Exception:
        request.app.state.logger.exception("Model prediction failure")
        raise HTTPException(status_code=500, detail="Prediction failed")

    latency_ms = (time.perf_counter() - start_time) * 1000

    request.app.state.logger.info(
        "Prediction served successfully",
        extra={
            "extra_fields": {
                "prediction": prediction,
                "latency_ms": round(latency_ms, 2),
            }
        },
    )

    return PredictionResponse(
        label=prediction,
        probabilities=prediction,  # output probabilities from predict function
        model_version=request.app.state.model.name,
        correlation_id=get_correlation_id(),
        latency_ms=latency_ms,
    )
