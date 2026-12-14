from __future__ import annotations

from proxy.client import ProxySettings, WorkerProxyClient, build_provider
from proxy.providers import (
    AWSComputeProvider,
    ComputeProvider,
    GCPComputeProvider,
    HTTPStaticProvider,
    WorkerInstanceInfo,
)


class FakeProvider(ComputeProvider):
    name = "fake"

    def __init__(self, initial_status: str = "STOPPED") -> None:
        self.status = initial_status
        self.start_calls = 0
        self.stop_calls = 0

    async def describe(self) -> WorkerInstanceInfo:
        return WorkerInstanceInfo(
            provider=self.name,
            name="demo-worker",
            status=self.status,
            endpoint_url="http://34.10.20.30:8765" if self.status == "RUNNING" else None,
        )

    async def start(self) -> WorkerInstanceInfo:
        self.start_calls += 1
        self.status = "RUNNING"
        return await self.describe()

    async def stop(self) -> WorkerInstanceInfo:
        self.stop_calls += 1
        self.status = "STOPPED"
        return await self.describe()


async def test_proxy_auto_wakes_and_stops_any_provider() -> None:
    provider = FakeProvider(initial_status="STOPPED")
    cfg = ProxySettings(wake_timeout_seconds=10)
    client = WorkerProxyClient(settings=cfg, provider=provider)

    async def fake_healthy(url: str) -> bool:
        return url == "http://34.10.20.30:8765"

    client._is_healthy = fake_healthy  # type: ignore[method-assign]

    resolved = await client._resolve_base_url(auto_wake=True)
    assert resolved == "http://34.10.20.30:8765"
    assert provider.start_calls == 1

    stop_res = await client.stop()
    assert stop_res["status"] == "STOPPED"
    assert provider.stop_calls == 1


def test_provider_auto_selection_for_gcp_aws_and_railway() -> None:
    gcp = build_provider(ProxySettings(compute_provider="auto", gcp_project_id="my-gcp-proj"))
    assert isinstance(gcp, GCPComputeProvider)

    aws = build_provider(ProxySettings(compute_provider="auto", aws_instance_id="i-0123456789abcdef0"))
    assert isinstance(aws, AWSComputeProvider)

    railway = build_provider(
        ProxySettings(compute_provider="auto", worker_base_url="https://slop-zero.up.railway.app")
    )
    assert isinstance(railway, HTTPStaticProvider)
    assert railway.base_url == "https://slop-zero.up.railway.app"
