from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

from proxy.gcp_vm import GCPVMController, VMInfo


class ProxySettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    slop_zero_api_key: str = ""
    gcp_project_id: str = ""
    gcp_zone: str = "us-central1-a"
    gcp_vm_name: str = "slop-zero-spot-l4"
    worker_port: int = 8765
    # Optional static URL (e.g. Tailscale http://slop-zero-spot-l4:8765 or local http://127.0.0.1:8765)
    worker_base_url: str = ""
    wake_timeout_seconds: int = 180
    request_timeout_seconds: float = 180.0


class WorkerProxyClient:
    """Routes requests to the remote GCP Spot worker, auto-starting it when stopped."""

    def __init__(
        self,
        settings: ProxySettings | None = None,
        vm_controller: GCPVMController | None = None,
    ) -> None:
        self.settings = settings or ProxySettings()
        self._vm = vm_controller
        if self._vm is None and self.settings.gcp_project_id:
            self._vm = GCPVMController(
                project_id=self.settings.gcp_project_id,
                zone=self.settings.gcp_zone,
                vm_name=self.settings.gcp_vm_name,
            )

    def _headers(self) -> dict[str, str]:
        if not self.settings.slop_zero_api_key:
            return {}
        return {"Authorization": f"Bearer {self.settings.slop_zero_api_key}"}

    def _url_from_ip(self, ip: str) -> str:
        return f"http://{ip}:{self.settings.worker_port}"

    async def _is_healthy(self, base_url: str) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{base_url}/health")
                return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def _resolve_base_url(self, auto_wake: bool = True) -> str:
        if self.settings.worker_base_url:
            base_url = self.settings.worker_base_url.rstrip("/")
            if await self._is_healthy(base_url):
                return base_url
            # If a static URL (e.g. Tailscale) is set AND GCP VM is configured, still allow auto-wake!
            if not auto_wake or self._vm is None:
                return base_url
            await self.wake()
            return base_url

        if self._vm is None:
            raise RuntimeError(
                "Neither WORKER_BASE_URL nor GCP_PROJECT_ID is configured. Set them in .env."
            )

        info = await self._vm.describe()
        if info.status == "RUNNING" and info.external_ip:
            base_url = self._url_from_ip(info.external_ip)
            if await self._is_healthy(base_url):
                return base_url

        if not auto_wake:
            raise RuntimeError(
                f"GCP Spot VM '{info.name}' is currently {info.status}. "
                "Call wake_worker() or pass auto_wake=True."
            )

        wake_res = await self.wake()
        return wake_res["base_url"]

    async def wake(self) -> dict[str, Any]:
        if self._vm is None:
            if self.settings.worker_base_url:
                healthy = await self._is_healthy(self.settings.worker_base_url.rstrip("/"))
                return {
                    "status": "RUNNING" if healthy else "UNREACHABLE",
                    "base_url": self.settings.worker_base_url.rstrip("/"),
                }
            raise RuntimeError("GCP_PROJECT_ID is not configured.")

        info: VMInfo = await self._vm.describe()
        if info.status not in ("RUNNING", "STAGING", "PROVISIONING"):
            info = await self._vm.start()

        deadline = time.monotonic() + self.settings.wake_timeout_seconds
        base_url = self.settings.worker_base_url.rstrip("/") if self.settings.worker_base_url else ""

        while time.monotonic() < deadline:
            if not base_url:
                info = await self._vm.describe()
                if info.status == "RUNNING" and info.external_ip:
                    base_url = self._url_from_ip(info.external_ip)
            if base_url and await self._is_healthy(base_url):
                return {
                    "status": "RUNNING",
                    "vm_name": info.name,
                    "zone": info.zone,
                    "base_url": base_url,
                }
            await asyncio.sleep(4)

        raise TimeoutError(
            f"Timed out after {self.settings.wake_timeout_seconds}s waiting for Spot VM "
            f"'{info.name}' to pass /health."
        )

    async def stop(self) -> dict[str, Any]:
        if self._vm is None:
            raise RuntimeError("GCP_PROJECT_ID is not configured; cannot stop remote VM.")
        info = await self._vm.stop()
        return {"vm_name": info.name, "zone": info.zone, "status": info.status}

    async def status(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        base_url = self.settings.worker_base_url.rstrip("/") if self.settings.worker_base_url else ""

        if self._vm is not None:
            info = await self._vm.describe()
            result["vm"] = {
                "name": info.name,
                "zone": info.zone,
                "project_id": info.project_id,
                "status": info.status,
                "external_ip": info.external_ip,
            }
            if not base_url and info.status == "RUNNING" and info.external_ip:
                base_url = self._url_from_ip(info.external_ip)

        if base_url and await self._is_healthy(base_url):
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(f"{base_url}/v1/status", headers=self._headers())
                if r.status_code == 200:
                    result["worker"] = r.json()
                    result["base_url"] = base_url
        else:
            result["worker"] = {"status": "offline"}
        return result

    async def post_json(self, path: str, payload: dict[str, Any], auto_wake: bool = True) -> dict[str, Any]:
        base_url = await self._resolve_base_url(auto_wake=auto_wake)
        async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
            resp = await client.post(
                f"{base_url}{path}",
                json=payload,
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()
