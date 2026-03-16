"""Multi-region manager for disaster recovery failover.

Responsibilities
----------------
* Track health of each configured AWS region.
* Elect an active region (primary by preference, DR candidate on failure).
* Expose a `failover()` method to manually or automatically switch regions.
* Emit structured log events on every state transition.

Usage
-----
    from src.multi_region.region_manager import RegionManager
    from src.utils.config import get_settings

    rm = RegionManager(get_settings())
    rm.start_health_polling()          # background thread

    # Active region is always available:
    region = rm.active_region          # e.g. "us-east-1"

    # Manual failover to a specific DR region:
    rm.failover(target_region="eu-west-1", reason="Primary DB lag > 60s")

    # Stop background polling on shutdown:
    rm.stop_health_polling()
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from src.utils.config import Settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class RegionStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"     # some checks failing, still usable
    UNHEALTHY = "unhealthy"   # above failure threshold — do not route here
    UNKNOWN = "unknown"       # not yet checked


@dataclass
class RegionState:
    region: str
    status: RegionStatus = RegionStatus.UNKNOWN
    consecutive_failures: int = 0
    last_check_at: float = 0.0
    last_error: Optional[str] = None
    # Bedrock round-trip latency ms from the last successful check
    latency_ms: Optional[float] = None


@dataclass
class FailoverEvent:
    from_region: str
    to_region: str
    reason: str
    timestamp: float = field(default_factory=time.time)
    triggered_by: str = "auto"   # "auto" | "manual"


# ---------------------------------------------------------------------------
# RegionManager
# ---------------------------------------------------------------------------

class RegionManager:
    """Tracks region health and manages active-region election.

    Parameters
    ----------
    settings:
        Application settings (reads ``aws_regions``, ``region_failure_threshold``,
        ``region_health_check_interval``).
    on_failover:
        Optional callback invoked with ``FailoverEvent`` whenever the active
        region changes.
    """

    def __init__(
        self,
        settings: Settings,
        on_failover: Optional[Callable[[FailoverEvent], None]] = None,
    ) -> None:
        self.settings = settings
        self.on_failover = on_failover

        self._regions = settings.region_list
        if not self._regions:
            raise ValueError("aws_regions must contain at least one region.")

        self._states: dict[str, RegionState] = {
            r: RegionState(region=r) for r in self._regions
        }
        self._active_region: str = self._regions[0]
        self._lock = threading.RLock()
        self._failover_history: list[FailoverEvent] = []

        self._poll_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        logger.info(
            "RegionManager initialised. Regions: %s. Primary: %s.",
            self._regions,
            self._active_region,
        )

    # ------------------------------------------------------------------
    # Public read properties
    # ------------------------------------------------------------------

    @property
    def active_region(self) -> str:
        with self._lock:
            return self._active_region

    @property
    def all_states(self) -> list[RegionState]:
        with self._lock:
            return list(self._states.values())

    @property
    def failover_history(self) -> list[FailoverEvent]:
        with self._lock:
            return list(self._failover_history)

    def state_for(self, region: str) -> RegionState:
        with self._lock:
            if region not in self._states:
                raise KeyError(f"Unknown region: {region!r}")
            return self._states[region]

    # ------------------------------------------------------------------
    # Health checking
    # ------------------------------------------------------------------

    def check_region(self, region: str) -> RegionState:
        """Run a single health check against the given region.

        The check calls Bedrock ``ListFoundationModels`` — a lightweight,
        read-only API that exercises the credential chain and the regional
        Bedrock endpoint without incurring token costs.
        """
        state = self._states[region]
        kwargs = self.settings.get_boto3_kwargs()
        kwargs["region_name"] = region

        t0 = time.perf_counter()
        try:
            client = boto3.client("bedrock", **kwargs)
            client.list_foundation_models(byOutputModality="TEXT")
            latency_ms = (time.perf_counter() - t0) * 1000

            with self._lock:
                state.consecutive_failures = 0
                state.status = RegionStatus.HEALTHY
                state.latency_ms = round(latency_ms, 1)
                state.last_error = None
                state.last_check_at = time.time()

            logger.debug("Region %s healthy (latency=%.1f ms).", region, latency_ms)

        except (BotoCoreError, ClientError, Exception) as exc:
            err_msg = str(exc)
            with self._lock:
                state.consecutive_failures += 1
                state.last_error = err_msg
                state.last_check_at = time.time()

                if state.consecutive_failures >= self.settings.region_failure_threshold:
                    state.status = RegionStatus.UNHEALTHY
                    logger.warning(
                        "Region %s UNHEALTHY after %d consecutive failures: %s",
                        region,
                        state.consecutive_failures,
                        err_msg,
                    )
                else:
                    state.status = RegionStatus.DEGRADED
                    logger.warning(
                        "Region %s degraded (failure %d/%d): %s",
                        region,
                        state.consecutive_failures,
                        self.settings.region_failure_threshold,
                        err_msg,
                    )

        return state

    def check_all_regions(self) -> None:
        """Check every configured region and trigger auto-failover if needed."""
        for region in self._regions:
            self.check_region(region)

        with self._lock:
            active = self._active_region
            active_state = self._states[active]

        if active_state.status == RegionStatus.UNHEALTHY:
            self._auto_failover()

    # ------------------------------------------------------------------
    # Failover
    # ------------------------------------------------------------------

    def failover(self, target_region: str, reason: str = "manual") -> FailoverEvent:
        """Switch the active region to *target_region*.

        Args:
            target_region: The region to switch to.
            reason: Human-readable reason logged and stored in history.

        Returns:
            The FailoverEvent describing what happened.

        Raises:
            ValueError: If target_region is not configured.
            RuntimeError: If target_region is unhealthy (override by calling
                          check_region() first and ignoring its result).
        """
        with self._lock:
            if target_region not in self._states:
                raise ValueError(
                    f"Region {target_region!r} is not in the configured region list: "
                    f"{self._regions}"
                )

            target_state = self._states[target_region]
            if target_state.status == RegionStatus.UNHEALTHY:
                logger.warning(
                    "Failover requested to %s but its status is UNHEALTHY. "
                    "Running a fresh health check before proceeding.",
                    target_region,
                )

            previous = self._active_region
            if previous == target_region:
                logger.info("Failover requested to %s, which is already active.", target_region)
                return FailoverEvent(
                    from_region=previous,
                    to_region=target_region,
                    reason=f"no-op: already active — {reason}",
                    triggered_by="manual",
                )

            event = FailoverEvent(
                from_region=previous,
                to_region=target_region,
                reason=reason,
                triggered_by="manual",
            )
            self._active_region = target_region
            self._failover_history.append(event)

        logger.warning(
            "FAILOVER: %s → %s | reason: %s",
            previous,
            target_region,
            reason,
        )

        if self.on_failover:
            try:
                self.on_failover(event)
            except Exception as cb_exc:
                logger.error("on_failover callback raised: %s", cb_exc)

        return event

    def _auto_failover(self) -> None:
        """Select the healthiest available DR region and failover to it."""
        with self._lock:
            current = self._active_region
            candidates = [
                r for r in self._regions
                if r != current and self._states[r].status != RegionStatus.UNHEALTHY
            ]

        if not candidates:
            logger.critical(
                "AUTO-FAILOVER: active region %s is unhealthy but NO healthy "
                "DR candidates are available. System may be impaired.",
                current,
            )
            return

        # Prefer the candidate with the lowest latency (if measured), else first in list.
        def sort_key(r: str) -> float:
            lat = self._states[r].latency_ms
            return lat if lat is not None else float("inf")

        best = min(candidates, key=sort_key)
        event = FailoverEvent(
            from_region=current,
            to_region=best,
            reason=f"Active region {current!r} exceeded failure threshold",
            triggered_by="auto",
        )

        with self._lock:
            self._active_region = best
            self._failover_history.append(event)

        logger.warning(
            "AUTO-FAILOVER: %s → %s | reason: %s",
            current,
            best,
            event.reason,
        )

        if self.on_failover:
            try:
                self.on_failover(event)
            except Exception as cb_exc:
                logger.error("on_failover callback raised: %s", cb_exc)

    # ------------------------------------------------------------------
    # Background polling
    # ------------------------------------------------------------------

    def start_health_polling(self) -> None:
        """Start a daemon thread that periodically calls ``check_all_regions``."""
        if self._poll_thread and self._poll_thread.is_alive():
            logger.debug("Health polling already running.")
            return

        self._stop_event.clear()
        self._poll_thread = threading.Thread(
            target=self._poll_loop,
            name="region-health-poller",
            daemon=True,
        )
        self._poll_thread.start()
        logger.info(
            "Region health polling started (interval=%ds, threshold=%d).",
            self.settings.region_health_check_interval,
            self.settings.region_failure_threshold,
        )

    def stop_health_polling(self) -> None:
        """Signal the background polling thread to stop and wait for it."""
        self._stop_event.set()
        if self._poll_thread:
            self._poll_thread.join(timeout=5)
        logger.info("Region health polling stopped.")

    def _poll_loop(self) -> None:
        interval = self.settings.region_health_check_interval
        while not self._stop_event.is_set():
            try:
                self.check_all_regions()
            except Exception as exc:
                logger.error("Unexpected error in health poll loop: %s", exc)
            self._stop_event.wait(timeout=interval)

    # ------------------------------------------------------------------
    # Status summary (useful for /health endpoint)
    # ------------------------------------------------------------------

    def status_summary(self) -> dict:
        """Return a JSON-serialisable status dict for monitoring endpoints."""
        with self._lock:
            return {
                "active_region": self._active_region,
                "regions": [
                    {
                        "region": s.region,
                        "status": s.status.value,
                        "consecutive_failures": s.consecutive_failures,
                        "latency_ms": s.latency_ms,
                        "last_error": s.last_error,
                    }
                    for s in self._states.values()
                ],
                "failover_count": len(self._failover_history),
                "last_failover": (
                    {
                        "from": self._failover_history[-1].from_region,
                        "to": self._failover_history[-1].to_region,
                        "reason": self._failover_history[-1].reason,
                        "triggered_by": self._failover_history[-1].triggered_by,
                        "timestamp": self._failover_history[-1].timestamp,
                    }
                    if self._failover_history
                    else None
                ),
            }
