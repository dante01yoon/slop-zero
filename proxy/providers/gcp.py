from __future__ import annotations

import asyncio
import json

from proxy.providers.base import ComputeProvider, ProviderError, WorkerInstanceInfo

GCP_STATUS_MAP = {
    "RUNNING": "RUNNING",
    "TERMINATED": "STOPPED",
    "STOPPED": "STOPPED",
    "STAGING": "STARTING",
    "PROVISIONING": "STARTING",
    "STOPPING": "STOPPING",
    "SUSPENDING": "STOPPING",
    "SUSPENDED": "STOPPED",
}


class GCPComputeProvider(ComputeProvider):
    """GCP Spot / Compute Engine provider backed by `gcloud compute instances`."""

    name = "gcp"

    def __init__(
        self,
        project_id: str,
        zone: str,
        vm_name: str,
        worker_port: int = 8765,
        gcloud_config: str = "",
        static_base_url: str = "",
    ) -> None:
        self.project_id = project_id
        self.zone = zone
        self.vm_name = vm_name
        self.worker_port = worker_port
        self.gcloud_config = gcloud_config
        self.static_base_url = static_base_url.rstrip("/")

    async def _run_gcloud(self, *args: str) -> str:
        cmd = [
            "gcloud",
            "compute",
            "instances",
            *args,
            self.vm_name,
            f"--project={self.project_id}",
            f"--zone={self.zone}",
            "--quiet",
        ]
        if self.gcloud_config:
            cmd.append(f"--configuration={self.gcloud_config}")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace").strip()
            raise ProviderError(f"gcloud failed ({proc.returncode}): {err}")
        return stdout.decode("utf-8", errors="replace").strip()

    async def describe(self) -> WorkerInstanceInfo:
        raw = await self._run_gcloud("describe", "--format=json")
        data = json.loads(raw)
        raw_status = str(data.get("status", "UNKNOWN")).upper()
        external_ip = None
        for iface in data.get("networkInterfaces", []):
            for cfg in iface.get("accessConfigs", []):
                if cfg.get("natIP"):
                    external_ip = cfg["natIP"]
                    break
            if external_ip:
                break

        endpoint = self.static_base_url or (f"http://{external_ip}:{self.worker_port}" if external_ip else None)
        return WorkerInstanceInfo(
            provider=self.name,
            name=self.vm_name,
            status=GCP_STATUS_MAP.get(raw_status, "UNKNOWN"),
            endpoint_url=endpoint,
            metadata={
                "project_id": self.project_id,
                "zone": self.zone,
                "raw_status": raw_status,
                "external_ip": external_ip,
            },
        )

    async def start(self) -> WorkerInstanceInfo:
        await self._run_gcloud("start")
        return await self.describe()

    async def stop(self) -> WorkerInstanceInfo:
        await self._run_gcloud("stop")
        return await self.describe()
