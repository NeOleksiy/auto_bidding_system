"""Read-only logistic pConv API. No bidding or budget mutation happens here."""

import logging
import os
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from autobidding.predictor import Predictor

Category = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp: Annotated[int, Field(strict=True, ge=0, le=10**12)]
    campaign: Category
    cat1: Category
    cat2: Category
    cat3: Category
    cat4: Category
    cat5: Category
    cat6: Category
    cat7: Category
    cat8: Category
    cat9: Category


class PredictionResponse(BaseModel):
    pconv: float = Field(ge=0, le=1)
    model_version: str
    horizon_days: int = 30


def create_app(model_path: Path | None = None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = None
        path = model_path or Path(os.environ.get("PCONV_MODEL_PATH", "models/serving/logistic.npz"))
        try:
            app.state.predictor = Predictor(path)
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
            logging.getLogger(__name__).exception("Logistic model is unavailable")
        yield

    app = FastAPI(title="Auto Bidding pConv", version="1.0.0", lifespan=lifespan)
    app.state.requests = 0
    app.state.errors = 0
    app.state.seconds = 0.0

    @app.middleware("http")
    async def measure(request: Request, call_next):
        if request.url.path != "/v1/predict":
            return await call_next(request)
        start = time.perf_counter()
        app.state.requests += 1
        try:
            response = await call_next(request)
            if response.status_code >= 400:
                app.state.errors += 1
            return response
        except Exception:
            app.state.errors += 1
            raise
        finally:
            app.state.seconds += time.perf_counter() - start

    def model():
        if app.state.predictor is None:
            raise HTTPException(status_code=503, detail="Model is not ready")
        return app.state.predictor

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        predictor = model()
        return {"status": "ready", "model_version": predictor.version, "horizon_days": 30}

    @app.post("/v1/predict", response_model=PredictionResponse)
    async def predict(context: PredictionRequest):
        predictor = model()
        return PredictionResponse(
            pconv=predictor.predict(context.model_dump()), model_version=predictor.version
        )

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        return (
            f"pconv_requests_total {app.state.requests}\n"
            f"pconv_errors_total {app.state.errors}\n"
            f"pconv_duration_seconds_sum {app.state.seconds}\n"
        )

    return app


app = create_app()
