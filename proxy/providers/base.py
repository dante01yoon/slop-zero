from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx


class ProviderError(RuntimeError):
    """Raised when a cloud compute provider operation fails."""


@dataclass
class WorkerInstanceInfo:
    """Normalized state returned by any ComputeProvider implementation."""

    provider: str
    name: str
    status: str  # RUNNING | STOPPED | STARTING | STOPPING | UNKNOWN
    endpoint_url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ComputeProvider(ABC):
    """Common interface for starting, stopping, and locating a slop-zero worker.

    Implement this ABC to plug in any cloud (GCP, AWS, Railway, RunPod, Modal, Azure, etc.).
    """

    name: str
    # None means a normal network connection to `endpoint_url`
    transport: httpx.AsyncBaseTransport | None = None

    @abstractmethod
    async def describe(self) -> WorkerInstanceInfo:
        """Return current worker status and reachable HTTP base URL (if running)."""

    @abstractmethod
    async def start(self) -> WorkerInstanceInfo:
        """Start or wake the remote worker and return updated instance info."""

    @abstractmethod
    async def stop(self) -> WorkerInstanceInfo:
        """Stop or sleep the remote worker to halt compute billing."""
