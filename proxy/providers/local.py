from __future__ import annotations

import httpx

from proxy.providers.base import ComputeProvider, WorkerInstanceInfo


class LocalProvider(ComputeProvider):
    """Runs the worker API inside this process, so no server, VM, or port is needed."""

    name = "local"

    def __init__(
        self,
        llm_base_url: str,
        llm_model: str,
        llm_api_key: str = "",
        detectors: str = "slop_heuristics",
        llm_context_tokens: int = 4096,
        llm_keep_alive: str = "1m",
    ) -> None:
        # Imported here so remote-only users never construct the worker app
        from worker.api import create_app
        from worker.config import WorkerSettings

        self.llm_base_url = llm_base_url
        self.llm_model = llm_model
        app = create_app(
            WorkerSettings(
                slop_zero_api_key="",
                ollama_base_url=llm_base_url,
                ollama_model=llm_model,
                ollama_api_key=llm_api_key,
                llm_context_tokens=llm_context_tokens,
                llm_keep_alive=llm_keep_alive,
                enabled_detectors=detectors,
                idle_shutdown_minutes=0,
            ),
            preload_models=False,
        )
        self.transport = httpx.ASGITransport(app=app)

    async def describe(self) -> WorkerInstanceInfo:
        return WorkerInstanceInfo(
            provider=self.name,
            name="in-process",
            status="RUNNING",
            endpoint_url="http://slop-zero.local",
            metadata={"llm_base_url": self.llm_base_url, "llm_model": self.llm_model},
        )

    async def start(self) -> WorkerInstanceInfo:
        return await self.describe()

    async def stop(self) -> WorkerInstanceInfo:
        """Nothing is billed locally, so there is nothing to stop."""
        return await self.describe()
