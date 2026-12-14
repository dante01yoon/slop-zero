from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)


class IdleWatchdog:
    """Writes a shutdown trigger file when no API traffic arrives for N minutes.

    A tiny host systemd/cron watcher on the GCP Spot VM monitors the trigger file
    and runs `sudo shutdown -h now` so GPU billing drops to $0 automatically.
    """

    def __init__(self, idle_minutes: int, trigger_file: str) -> None:
        self.idle_seconds = max(0, idle_minutes) * 60
        self.trigger_file = Path(trigger_file)
        self.last_activity = time.monotonic()
        self._active_requests = 0
        self._task: asyncio.Task[None] | None = None

    def touch(self) -> None:
        self.last_activity = time.monotonic()

    def begin_request(self) -> None:
        self._active_requests += 1
        self.touch()

    def end_request(self) -> None:
        self._active_requests = max(0, self._active_requests - 1)
        self.touch()

    @property
    def idle_elapsed_seconds(self) -> float:
        return round(time.monotonic() - self.last_activity, 1)

    @property
    def seconds_until_shutdown(self) -> float | None:
        if self.idle_seconds <= 0:
            return None
        return round(max(0.0, self.idle_seconds - self.idle_elapsed_seconds), 1)

    def trigger_shutdown(self, reason: str = "idle_timeout") -> None:
        logger.warning("Triggering VM shutdown (%s) -> %s", reason, self.trigger_file)
        try:
            self.trigger_file.parent.mkdir(parents=True, exist_ok=True)
            self.trigger_file.write_text(f"{reason}\n", encoding="utf-8")
        except OSError as exc:
            logger.error("Failed to write shutdown trigger file: %s", exc)

    def start(self) -> None:
        if self.idle_seconds <= 0:
            logger.info("Idle watchdog disabled (IDLE_SHUTDOWN_MINUTES=0).")
            return
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(15)
            if self._active_requests > 0:
                self.touch()
                continue
            if self.idle_elapsed_seconds >= self.idle_seconds:
                self.trigger_shutdown("idle_timeout")
                return
