from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass


@dataclass
class VMInfo:
    name: str
    zone: str
    project_id: str
    status: str  # RUNNING, TERMINATED, STAGING, STOPPING, PROVISIONING, etc.
    external_ip: str | None


class GCPVMError(RuntimeError):
    """Raised when a gcloud compute command fails."""


class GCPVMController:
    """Thin async wrapper around `gcloud compute instances` for Spot VM lifecycle."""

    def __init__(self, project_id: str, zone: str, vm_name: str) -> None:
        self.project_id = project_id
        self.zone = zone
        self.vm_name = vm_name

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
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace").strip()
            raise GCPVMError(f"gcloud failed ({proc.returncode}): {err}")
        return stdout.decode("utf-8", errors="replace").strip()

    async def describe(self) -> VMInfo:
        raw = await self._run_gcloud("describe", "--format=json")
        data = json.loads(raw)
        status = data.get("status", "UNKNOWN")
        external_ip = None
        for iface in data.get("networkInterfaces", []):
            for cfg in iface.get("accessConfigs", []):
                if cfg.get("natIP"):
                    external_ip = cfg["natIP"]
                    break
            if external_ip:
                break
        return VMInfo(
            name=self.vm_name,
            zone=self.zone,
            project_id=self.project_id,
            status=status,
            external_ip=external_ip,
        )

    async def start(self) -> VMInfo:
        await self._run_gcloud("start")
        return await self.describe()

    async def stop(self) -> VMInfo:
        await self._run_gcloud("stop")
        return await self.describe()
