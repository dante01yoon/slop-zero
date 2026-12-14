from __future__ import annotations

import httpx

from proxy.providers.base import ComputeProvider, ProviderError, WorkerInstanceInfo


class HTTPStaticProvider(ComputeProvider):
    """Generic HTTP provider for Railway, Render, Fly.io, RunPod, Tailscale, or self-hosted servers.

    Optionally supports start/stop webhook URLs for serverless or custom wake/sleep controllers.
    """

    name = "http"

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        start_webhook_url: str = "",
        stop_webhook_url: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.start_webhook_url = start_webhook_url.strip()
        self.stop_webhook_url = stop_webhook_url.strip()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def describe(self) -> WorkerInstanceInfo:
        status = "STOPPED"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self.base_url}/health")
                if r.status_code == 200:
                    status = "RUNNING"
        except httpx.HTTPError:
            status = "STOPPED"
        return WorkerInstanceInfo(
            provider=self.name,
            name=self.base_url,
            status=status,
            endpoint_url=self.base_url,
            metadata={
                "has_start_webhook": bool(self.start_webhook_url),
                "has_stop_webhook": bool(self.stop_webhook_url),
            },
        )

    async def start(self) -> WorkerInstanceInfo:
        if self.start_webhook_url:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(self.start_webhook_url, headers=self._headers())
                if resp.status_code >= 400:
                    raise ProviderError(f"Start webhook failed ({resp.status_code}): {resp.text}")
        return await self.describe()

    async def stop(self) -> WorkerInstanceInfo:
        if self.stop_webhook_url:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(self.stop_webhook_url, headers=self._headers())
                if resp.status_code >= 400:
                    raise ProviderError(f"Stop webhook failed ({resp.status_code}): {resp.text}")
            return WorkerInstanceInfo(
                provider=self.name,
                name=self.base_url,
                status="STOPPED",
                endpoint_url=self.base_url,
            )
        # Fallback: ask the worker API itself to trigger shutdown if supported
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                await client.post(f"{self.base_url}/v1/shutdown", headers=self._headers())
        except httpx.HTTPError:
            pass
        return WorkerInstanceInfo(
            provider=self.name,
            name=self.base_url,
            status="STOPPING",
            endpoint_url=self.base_url,
        )
