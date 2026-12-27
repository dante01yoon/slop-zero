from __future__ import annotations

import sys
from types import SimpleNamespace

import httpx
import pytest

from worker.api import create_app
from worker.config import WorkerSettings
from worker.core.meaning import MeaningGuard
from worker.core.similarity import SimilarityGuard
from worker.detectors.ensemble import DetectorEnsemble
from worker.detectors.slop_heuristics import SlopHeuristicsDetector

SOURCE = "Teams delve into caching to foster seamless speed."
REWRITE = "Teams use caching to go faster."


async def _rewrite(*_: object, **__: object) -> str:
    return REWRITE


def _out_of_memory(*_: object, **__: object) -> None:
    raise RuntimeError("CUDA out of memory")


async def test_worker_returns_an_error_when_the_meaning_model_cannot_load(monkeypatch: pytest.MonkeyPatch) -> None:
    broken = SimpleNamespace(from_pretrained=_out_of_memory)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModelForSequenceClassification=broken, AutoTokenizer=broken),
    )
    monkeypatch.setattr("worker.core.llm.LLMClient.complete", _rewrite)
    monkeypatch.setattr("worker.detectors.hf_classifiers._pick_device", lambda: "cpu")
    similarity = SimilarityGuard()
    similarity._fallback_mode = True
    app = create_app(
        WorkerSettings(_env_file=None, slop_zero_api_key="", idle_shutdown_minutes=0),
        ensemble=DetectorEnsemble([SlopHeuristicsDetector()]),
        similarity=similarity,
        preload_models=False,
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/v1/humanize", json={"text": SOURCE, "min_similarity": 0.0})

    assert res.status_code == 503
    assert "CUDA out of memory" in res.json()["detail"]
    assert REWRITE not in res.text


def test_missing_packages_still_skip_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    similarity = SimilarityGuard()
    similarity._fallback_mode = True
    assert MeaningGuard(similarity, "any/model").check(SOURCE, REWRITE) is None
