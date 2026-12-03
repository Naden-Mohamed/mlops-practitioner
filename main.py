import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from prodml.api.middleware import CorrelationIDMiddleware
from prodml.api.routes import route
from prodml.config.config import get_settings
from prodml.config.logging_conf import get_correlation_id, setup_logging
from prodml.predict import SentimentAnalyzer

settings = get_settings()
setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    sentiment_analyzer = SentimentAnalyzer(model_bundle_path=settings.model_path)
    app.state.feature_pipeline, app.state.model = (
        sentiment_analyzer.feature_pipeline,
        sentiment_analyzer.model,
    )
    app.state.logger = logging.getLogger("prodml.api")

    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(CorrelationIDMiddleware)
app.include_router(route)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = [
        {
            "field": ".".join(str(p) for p in err["loc"] if p != "body"),
            "message": err["msg"],
        }
        for err in exc.errors()
    ]

    app.state.logger.warning(
        "Validation error",
        extra={"extra_fields": {"errors": errors, "path": request.url.path}},
    )
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "detail": errors,
            "correlation_id": get_correlation_id(),
        },
    )


@app.get("/")
async def root():
    return {"message": "Welcome to the main API entrypoint!"}
