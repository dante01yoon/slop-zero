from __future__ import annotations

from proxy.client import ProxySettings, WorkerProxyClient
from proxy.gcp_vm import VMInfo


class FakeVMController:
    def __init__(self, initial_status: str = "TERMINATED") -> None:
        self.status = initial_status
        self.start_calls = 0
        self.stop_calls = 0

    async def describe(self) -> VMInfo:
        return VMInfo(
            name="slop-zero-spot-l4",
            zone="us-central1-a",
            project_id="demo-proj",
            status=self.status,
            external_ip="34.10.20.30" if self.status == "RUNNING" else None,
        )

    async def start(self) -> VMInfo:
        self.start_calls += 1
        self.status = "RUNNING"
        return await self.describe()

    async def stop(self) -> VMInfo:
        self.stop_calls += 1
        self.status = "TERMINATED"
        return await self.describe()


async def test_proxy_auto_wakes_stopped_spot_vm() -> None:
    vm = FakeVMController(initial_status="TERMINATED")
    cfg = ProxySettings(
        gcp_project_id="demo-proj",
        gcp_zone="us-central1-a",
        gcp_vm_name="slop-zero-spot-l4",
        worker_port=8765,
        wake_timeout_seconds=10,
    )
    client = WorkerProxyClient(settings=cfg, vm_controller=vm)  # type: ignore[arg-type]

    async def fake_healthy(url: str) -> bool:
        return url == "http://34.10.20.30:8765"

    client._is_healthy = fake_healthy  # type: ignore[method-assign]

    resolved = await client._resolve_base_url(auto_wake=True)
    assert resolved == "http://34.10.20.30:8765"
    assert vm.start_calls == 1

    stop_res = await client.stop()
    assert stop_res["status"] == "TERMINATED"
    assert vm.stop_calls == 1
