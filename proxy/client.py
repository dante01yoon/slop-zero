from __future__ import annotations

import asyncio
import time
from typing import Any, Literal

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

from proxy.providers import (
    AWSComputeProvider,
    ComputeProvider,
    GCPComputeProvider,
    HTTPStaticProvider,
    LocalProvider,
    WorkerInstanceInfo,
)

ProviderName = Literal["auto", "gcp", "aws", "http", "local"]


class ProxySettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    slop_zero_api_key: str = ""
    compute_provider: ProviderName = "auto"

    # Local mode: any OpenAI-compatible chat endpoint, used only for rewriting
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen3.5:4b-q4_K_M"
    llm_api_key: str = ""
    # Ollama only. A loaded model caches every prompt it has seen (3 GB grew to 9 GB in about 50 calls),
    # so unload it after each call.
    llm_context_tokens: int = 4096
    llm_keep_alive: str = "0"
    # Every name except slop_heuristics needs the `worker` extra (PyTorch)
    local_detectors: str = "slop_heuristics"

    # Generic / Railway / RunPod / Tailscale / self-hosted HTTP endpoint
    worker_base_url: str = ""
    worker_port: int = 8765
    worker_start_webhook_url: str = ""
    worker_stop_webhook_url: str = ""

    # GCP Spot VM settings
    gcp_project_id: str = ""
    gcp_zone: str = "us-central1-a"
    gcp_vm_name: str = "slop-zero-spot-l4"
    gcp_gcloud_config: str = ""

    # AWS EC2 GPU settings
    aws_instance_id: str = ""
    aws_region: str = "us-east-1"
    aws_profile: str = ""

    wake_timeout_seconds: int = 180
    request_timeout_seconds: float = 180.0


def build_provider(settings: ProxySettings) -> ComputeProvider:
    """Instantiate the configured ComputeProvider (or auto-detect from environment variables)."""
    choice = settings.compute_provider
    if choice == "auto":
        if settings.gcp_project_id:
            choice = "gcp"
        elif settings.aws_instance_id:
            choice = "aws"
        elif settings.worker_base_url:
            choice = "http"
        else:
            choice = "local"

    if choice == "local":
        return LocalProvider(
            llm_base_url=settings.llm_base_url,
            llm_model=settings.llm_model,
            llm_api_key=settings.llm_api_key,
            detectors=settings.local_detectors,
            llm_context_tokens=settings.llm_context_tokens,
            llm_keep_alive=settings.llm_keep_alive,
        )

    if choice == "gcp":
        if not settings.gcp_project_id:
            raise RuntimeError("COMPUTE_PROVIDER=gcp requires GCP_PROJECT_ID.")
        return GCPComputeProvider(
            project_id=settings.gcp_project_id,
            zone=settings.gcp_zone,
            vm_name=settings.gcp_vm_name,
            worker_port=settings.worker_port,
            gcloud_config=settings.gcp_gcloud_config,
            static_base_url=settings.worker_base_url,
        )

    if choice == "aws":
        if not settings.aws_instance_id:
            raise RuntimeError("COMPUTE_PROVIDER=aws requires AWS_INSTANCE_ID.")
        return AWSComputeProvider(
            instance_id=settings.aws_instance_id,
            region=settings.aws_region,
            worker_port=settings.worker_port,
            aws_profile=settings.aws_profile,
            static_base_url=settings.worker_base_url,
        )

    if choice == "http":
        if not settings.worker_base_url:
            raise RuntimeError("COMPUTE_PROVIDER=http requires WORKER_BASE_URL (e.g. Railway/Render/Fly/local URL).")
        return HTTPStaticProvider(
            base_url=settings.worker_base_url,
            api_key=settings.slop_zero_api_key,
            start_webhook_url=settings.worker_start_webhook_url,
            stop_webhook_url=settings.worker_stop_webhook_url,
        )

    raise ValueError(f"Unsupported compute_provider: {choice}")


class WorkerProxyClient:
    """Cloud-agnostic proxy that routes MCP/HTTP calls to any ComputeProvider with auto-wake."""

    def __init__(
        self,
        settings: ProxySettings | None = None,
        provider: ComputeProvider | None = None,
    ) -> None:
        self.settings = settings or ProxySettings()
        self._provider = provider

    @property
    def provider(self) -> ComputeProvider:
        if self._provider is None:
            self._provider = build_provider(self.settings)
        return self._provider

    def _headers(self) -> dict[str, str]:
        if not self.settings.slop_zero_api_key:
            return {}
        return {"Authorization": f"Bearer {self.settings.slop_zero_api_key}"}

    async def _is_healthy(self, base_url: str) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0, transport=self.provider.transport) as client:
                r = await client.get(f"{base_url}/health")
                return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def _resolve_base_url(self, auto_wake: bool = True) -> str:
        info = await self.provider.describe()
        if info.status == "RUNNING" and info.endpoint_url and await self._is_healthy(info.endpoint_url):
            return info.endpoint_url

        if not auto_wake:
            raise RuntimeError(
                f"Worker '{info.name}' ({info.provider}) is currently {info.status}. "
                "Call wake_worker() or pass auto_wake=True."
            )

        wake_res = await self.wake()
        return wake_res["base_url"]

    async def wake(self) -> dict[str, Any]:
        info: WorkerInstanceInfo = await self.provider.describe()
        if info.status not in ("RUNNING", "STARTING"):
            info = await self.provider.start()

        deadline = time.monotonic() + self.settings.wake_timeout_seconds
        while time.monotonic() < deadline:
            if info.endpoint_url and await self._is_healthy(info.endpoint_url):
                return {
                    "provider": info.provider,
                    "name": info.name,
                    "status": "RUNNING",
                    "base_url": info.endpoint_url,
                    "metadata": info.metadata,
                }
            await asyncio.sleep(4)
            info = await self.provider.describe()

        raise TimeoutError(
            f"Timed out after {self.settings.wake_timeout_seconds}s waiting for "
            f"{info.provider} worker '{info.name}' to pass /health."
        )

    async def stop(self) -> dict[str, Any]:
        info = await self.provider.stop()
        return {
            "provider": info.provider,
            "name": info.name,
            "status": info.status,
            "metadata": info.metadata,
        }

    async def status(self) -> dict[str, Any]:
        info = await self.provider.describe()
        result: dict[str, Any] = {
            "provider": info.provider,
            "instance": {
                "name": info.name,
                "status": info.status,
                "endpoint_url": info.endpoint_url,
                "metadata": info.metadata,
            },
        }
        if info.endpoint_url and await self._is_healthy(info.endpoint_url):
            async with httpx.AsyncClient(timeout=10.0, transport=self.provider.transport) as client:
                r = await client.get(f"{info.endpoint_url}/v1/status", headers=self._headers())
                if r.status_code == 200:
                    result["worker"] = r.json()
                    result["base_url"] = info.endpoint_url
                    return result
        result["worker"] = {"status": "offline"}
        return result

    async def post_json(self, path: str, payload: dict[str, Any], auto_wake: bool = True) -> dict[str, Any]:
        base_url = await self._resolve_base_url(auto_wake=auto_wake)
        async with httpx.AsyncClient(
            timeout=self.settings.request_timeout_seconds, transport=self.provider.transport
        ) as client:
            resp = await client.post(
                f"{base_url}{path}",
                json=payload,
                headers=self._headers(),
            )
            if resp.is_error:
                raise RuntimeError(f"Worker returned {resp.status_code}: {resp.text}")
            return resp.json()
