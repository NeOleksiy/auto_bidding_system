"""Logistic pConv and campaign rounds with persistent LinUCB and budget control."""

import logging
import os
import sqlite3
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi import Path as ApiPath
from fastapi.responses import JSONResponse, PlainTextResponse

from autobidding.campaigns import CampaignError, CampaignStore
from autobidding.contracts import (
    AuctionOutcome,
    CampaignConfig,
    PredictionRequest,
    PredictionResponse,
    RewardRequest,
    RoundRequest,
)
from autobidding.predictor import Predictor

CampaignID = Annotated[int, ApiPath(ge=0, le=2**63 - 1)]
RoundID = Annotated[str, ApiPath(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")]


def create_app(model_path: Path | None = None, state_path: Path | None = None, clock=time.time):
    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = None
        path = model_path or Path(os.environ.get("PCONV_MODEL_PATH", "models/serving/logistic.npz"))
        try:
            app.state.predictor = Predictor(path)
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
            logging.getLogger(__name__).exception("Logistic model is unavailable")
        app.state.store = None
        try:
            app.state.store = CampaignStore(
                state_path or Path(os.environ.get("BIDDING_DB_PATH", "data/campaigns.sqlite3")),
                clock,
            )
        except (OSError, sqlite3.Error):
            logging.getLogger(__name__).exception("Campaign storage is unavailable")
        try:
            yield
        finally:
            if app.state.store is not None:
                app.state.store.close()

    app = FastAPI(title="Auto Bidding", version="1.1.0", lifespan=lifespan)
    app.state.round_metrics = {"requests": 0, "errors": 0, "seconds": 0.0}
    app.state.requests = 0
    app.state.errors = 0
    app.state.seconds = 0.0

    @app.middleware("http")
    async def measure(request: Request, call_next):
        if request.url.path.startswith("/v1/campaigns/"):
            start = time.perf_counter()
            app.state.round_metrics["requests"] += 1
            try:
                response = await call_next(request)
                if response.status_code >= 400:
                    app.state.round_metrics["errors"] += 1
                return response
            except Exception:
                app.state.round_metrics["errors"] += 1
                raise
            finally:
                app.state.round_metrics["seconds"] += time.perf_counter() - start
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

    def store():
        if app.state.store is None:
            raise HTTPException(status_code=503, detail="Campaign storage is not ready")
        return app.state.store

    @app.exception_handler(CampaignError)
    async def campaign_error(request, error):
        return JSONResponse(status_code=error.status, content={"detail": error.message})

    @app.exception_handler(sqlite3.Error)
    async def storage_error(request, error):
        logging.getLogger(__name__).warning("Campaign transaction failed: %s", error)
        return JSONResponse(
            status_code=503,
            content={"detail": "Campaign storage unavailable; retry the same request"},
            headers={"Retry-After": "1"},
        )

    @app.put(
        "/v1/campaigns/{campaign_id}",
        summary="Create a campaign with fixed budget and LinUCB settings",
    )
    def create_campaign(campaign_id: CampaignID, config: CampaignConfig):
        return store().create(campaign_id, config.model_dump(), model().version)

    @app.get(
        "/v1/campaigns/{campaign_id}", summary="Current UTC-day budget and LinUCB observations"
    )
    def campaign_status(campaign_id: CampaignID):
        return store().status(campaign_id)

    @app.post(
        "/v1/campaigns/{campaign_id}/round",
        summary="Predict pConv, select a LinUCB arm and reserve the bid",
    )
    def campaign_round(campaign_id: CampaignID, body: RoundRequest):
        if body.context.campaign != campaign_id:
            raise HTTPException(status_code=422, detail="Context campaign must match the path")
        predictor = model()
        context = body.context.model_dump()
        return store().decide(
            campaign_id, body.round_id, context, predictor.predict(context), predictor.version
        )

    @app.post(
        "/v1/campaigns/{campaign_id}/rounds/{round_id}/outcome",
        summary="Settle the auction and release its reservation",
    )
    def auction_outcome(campaign_id: CampaignID, round_id: RoundID, body: AuctionOutcome):
        return store().settle(campaign_id, round_id, body.model_dump())

    @app.post(
        "/v1/campaigns/{campaign_id}/rounds/{round_id}/reward",
        summary="Update LinUCB after the 30-day conversion window",
    )
    def conversion_reward(campaign_id: CampaignID, round_id: RoundID, body: RewardRequest):
        return store().reward(campaign_id, round_id, body.model_dump())

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        predictor = model()
        store()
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
            f"campaign_requests_total {app.state.round_metrics['requests']}\n"
            f"campaign_errors_total {app.state.round_metrics['errors']}\n"
            f"campaign_duration_seconds_sum {app.state.round_metrics['seconds']}\n"
        )

    return app


app = create_app()
