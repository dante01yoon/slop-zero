from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from worker.config import WorkerSettings
from worker.config import settings as default_settings
from worker.core.deslop import DeslopPlan, build_deslop_plan
from worker.core.language import LangOption, detect_language
from worker.core.llm import LLMClient, TextTooLongError
from worker.core.meaning import MeaningCheckError, MeaningGuard
from worker.core.pipeline import (
    HumanizeRequest,
    HumanizeResponse,
    HumanizerPipeline,
    RewriteSegmentRequest,
    RewriteSegmentResponse,
)
from worker.core.similarity import SimilarityGuard
from worker.detectors.ensemble import DetectorEnsemble, EnsembleReport
from worker.rewriters.registry import build_llm_client, build_rewriters
from worker.watchdog import IdleWatchdog

logger = logging.getLogger(__name__)


class EvaluateRequest(BaseModel):
    text: str = Field(min_length=1)
    lang: LangOption = "auto"
    target_avg_pct: float = Field(default=25.0, ge=0.0, le=100.0)
    target_max_pct: float = Field(default=35.0, ge=0.0, le=100.0)


def create_app(
    cfg: WorkerSettings | None = None,
    ensemble: DetectorEnsemble | None = None,
    llm: LLMClient | None = None,
    similarity: SimilarityGuard | None = None,
    preload_models: bool = True,
) -> FastAPI:
    cfg = cfg or default_settings
    watchdog = IdleWatchdog(cfg.idle_shutdown_minutes, cfg.idle_shutdown_trigger_file)
    semaphore = asyncio.Semaphore(cfg.max_concurrent_jobs)

    det_ensemble = ensemble or DetectorEnsemble.from_names(
        cfg.enabled_detector_list,
        perplexity_model=cfg.perplexity_model,
        fast_detectgpt_multilingual_model=cfg.fast_detectgpt_multilingual_model,
        preload=False,
    )
    sim_guard = similarity or SimilarityGuard(
        cfg.similarity_model, cfg.similarity_multilingual_model
    )
    llm_client = llm or build_llm_client(cfg)
    rewriters = build_rewriters(cfg)
    meaning = MeaningGuard(sim_guard, cfg.meaning_model)
    pipeline = HumanizerPipeline(
        llm=llm_client,
        ensemble=det_ensemble,
        similarity=sim_guard,
        rewriters=rewriters,
        meaning=meaning,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if preload_models:
            # Models for other languages load on first use, so English-only workers never pay for them
            for det in (d for d in det_ensemble.detectors if "en" in d.languages):
                try:
                    det.load()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Preload failed for %s: %s", det.name, exc)
            sim_guard.load()
            try:
                meaning.load()
            except MeaningCheckError as exc:
                logger.warning("%s Rewrites will fail until it loads.", exc)
        watchdog.start()
        try:
            yield
        finally:
            await watchdog.stop()

    app = FastAPI(title="slop-zero GPU Worker", version="0.3.0", lifespan=lifespan)

    @app.exception_handler(httpx.HTTPError)
    async def llm_unavailable(_request: Request, exc: httpx.HTTPError) -> JSONResponse:
        body = f": {exc.response.text[:500]}" if isinstance(exc, httpx.HTTPStatusError) else ""
        detail = f"LLM endpoint {cfg.ollama_base_url} ({cfg.ollama_model}) failed: {exc!r}{body}"
        return JSONResponse(status_code=502, content={"detail": detail})

    @app.exception_handler(TextTooLongError)
    async def text_too_long(_request: Request, exc: TextTooLongError) -> JSONResponse:
        return JSONResponse(status_code=413, content={"detail": str(exc)})

    @app.exception_handler(MeaningCheckError)
    async def meaning_check_failed(_request: Request, exc: MeaningCheckError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    def verify_auth(authorization: str | None = Header(default=None)) -> None:
        if not cfg.slop_zero_api_key:
            return
        expected = f"Bearer {cfg.slop_zero_api_key}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": cfg.ollama_model,
            "detectors": [d.name for d in det_ensemble.detectors],
            "rewriters": list(rewriters.keys()),
        }

    @app.get("/v1/status", dependencies=[Depends(verify_auth)])
    async def status() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": cfg.ollama_model,
            "detectors": [d.name for d in det_ensemble.detectors],
            "idle_elapsed_seconds": watchdog.idle_elapsed_seconds,
            "seconds_until_shutdown": watchdog.seconds_until_shutdown,
        }

    @app.post("/v1/evaluate", response_model=EnsembleReport, dependencies=[Depends(verify_auth)])
    async def evaluate(req: EvaluateRequest) -> EnsembleReport:
        watchdog.begin_request()
        try:
            async with semaphore:
                return await asyncio.to_thread(
                    det_ensemble.evaluate,
                    req.text,
                    req.target_avg_pct,
                    req.target_max_pct,
                    None if req.lang == "auto" else req.lang,
                )
        finally:
            watchdog.end_request()

    @app.post("/v1/humanize", response_model=HumanizeResponse, dependencies=[Depends(verify_auth)])
    async def humanize(req: HumanizeRequest) -> HumanizeResponse:
        watchdog.begin_request()
        try:
            async with semaphore:
                return await pipeline.humanize(req)
        finally:
            watchdog.end_request()

    @app.post(
        "/v1/rewrite-segment",
        response_model=RewriteSegmentResponse,
        dependencies=[Depends(verify_auth)],
    )
    async def rewrite_segment(req: RewriteSegmentRequest) -> RewriteSegmentResponse:
        watchdog.begin_request()
        try:
            async with semaphore:
                return await pipeline.rewrite_segment(req)
        finally:
            watchdog.end_request()

    @app.post("/v1/suggest-edits", response_model=DeslopPlan, dependencies=[Depends(verify_auth)])
    async def suggest_edits(req: EvaluateRequest) -> DeslopPlan:
        watchdog.begin_request()
        try:
            return build_deslop_plan(
                req.text, detect_language(req.text) if req.lang == "auto" else req.lang
            )
        finally:
            watchdog.end_request()

    @app.post("/v1/shutdown", dependencies=[Depends(verify_auth)])
    async def shutdown_now() -> dict[str, str]:
        watchdog.trigger_shutdown("manual_api_request")
        return {"status": "shutdown_scheduled"}

    return app


app = create_app(preload_models=True)
