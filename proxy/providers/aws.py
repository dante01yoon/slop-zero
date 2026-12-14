from __future__ import annotations

import asyncio
import json

from proxy.providers.base import ComputeProvider, ProviderError, WorkerInstanceInfo

AWS_STATUS_MAP = {
    "running": "RUNNING",
    "stopped": "STOPPED",
    "terminated": "STOPPED",
    "pending": "STARTING",
    "stopping": "STOPPING",
    "shutting-down": "STOPPING",
}


class AWSComputeProvider(ComputeProvider):
    """AWS EC2 GPU instance provider backed by `aws ec2` CLI."""

    name = "aws"

    def __init__(
        self,
        instance_id: str,
        region: str = "us-east-1",
        worker_port: int = 8765,
        aws_profile: str = "",
        static_base_url: str = "",
    ) -> None:
        self.instance_id = instance_id
        self.region = region
        self.worker_port = worker_port
        self.aws_profile = aws_profile
        self.static_base_url = static_base_url.rstrip("/")

    async def _run_aws(self, *args: str) -> str:
        cmd = ["aws", "ec2", *args, "--region", self.region, "--output", "json"]
        if self.aws_profile:
            cmd.extend(["--profile", self.aws_profile])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace").strip()
            raise ProviderError(f"aws ec2 failed ({proc.returncode}): {err}")
        return stdout.decode("utf-8", errors="replace").strip()

    async def describe(self) -> WorkerInstanceInfo:
        raw = await self._run_aws("describe-instances", "--instance-ids", self.instance_id)
        data = json.loads(raw)
        reservations = data.get("Reservations", [])
        if not reservations or not reservations[0].get("Instances"):
            raise ProviderError(f"AWS instance '{self.instance_id}' not found in {self.region}")
        inst = reservations[0]["Instances"][0]
        raw_state = str(inst.get("State", {}).get("Name", "unknown")).lower()
        public_ip = inst.get("PublicIpAddress")
        endpoint = self.static_base_url or (f"http://{public_ip}:{self.worker_port}" if public_ip else None)
        return WorkerInstanceInfo(
            provider=self.name,
            name=self.instance_id,
            status=AWS_STATUS_MAP.get(raw_state, "UNKNOWN"),
            endpoint_url=endpoint,
            metadata={
                "region": self.region,
                "instance_type": inst.get("InstanceType"),
                "raw_status": raw_state,
                "public_ip": public_ip,
            },
        )

    async def start(self) -> WorkerInstanceInfo:
        await self._run_aws("start-instances", "--instance-ids", self.instance_id)
        return await self.describe()

    async def stop(self) -> WorkerInstanceInfo:
        await self._run_aws("stop-instances", "--instance-ids", self.instance_id)
        return await self.describe()
