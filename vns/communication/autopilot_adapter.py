"""Autopilot adapter: send VNS position estimates to PX4/ArduPilot via MAVLink.

This is the isolated SEND layer for milestone M4. It marshals an
:class:`AutopilotCommand` (optionally augmented with a
:class:`FusedNavigationState`) into a MAVLink ``GPS_INPUT`` message and
transmits it on a MAVLink connection.

Design notes
------------
* ``pymavlink`` is a *deferred* dependency and is imported lazily inside
  :meth:`AutopilotAdapter.connect`. The module therefore imports cleanly even
  when pymavlink is not installed, and unit tests mock the connection.
* The user decision for the initial integration is to inject on *every camera
  frame* (not only on low-rate fixes). :meth:`AutopilotAdapter.send` is
  therefore designed to be cheap and safe to call per frame: it does no I/O
  beyond a single ``gps_input_send`` and never raises on a normal disconnected
  state when ``raise_if_disconnected`` is ``False`` (the default).
* Per-frame-vs-fixed-Hz throttling is deferred to the integration phase.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .messages import AutopilotCommand
from .mavlink_messages import build_gps_input
from .injection_gate import (
    InjectionDecision,
    InjectionGateConfig,
    evaluate_injection,
    horizontal_uncertainty,
)
from ..localization.fusion.measurements import FusedNavigationState


@dataclass(frozen=True)
class ConnectionConfig:
    """Connection parameters for a MAVLink autopilot link.

    ``device`` is a pymavlink connection string, e.g. ``"udp:127.0.0.1:14550"``,
    ``"tcp:127.0.0.1:5760"`` or a serial path like ``"/dev/ttyUSB0"``.
    """

    device: str = "udp:127.0.0.1:14550"
    baud: int = 57600
    source_system: int = 1
    source_component: int = 1
    # GPS_INPUT addressing / nominal metadata.
    gps_id: int = 0
    satellites_visible: int = 10
    # Whether send() should raise when called while disconnected. Defaults to
    # False so per-frame calls are safe and cheap even before connect().
    raise_if_disconnected: bool = False


class AutopilotAdapter:
    """Marshals VNS estimates to MAVLink ``GPS_INPUT`` and transmits them.

    The real transport uses ``pymavlink``; tests inject a mock connection via
    the ``connection_factory`` constructor argument (or by patching
    ``pymavlink.mavutil``).
    """

    def __init__(
        self,
        config: ConnectionConfig | None = None,
        connection_factory: Callable[[ConnectionConfig], Any] | None = None,
        gate: InjectionGateConfig | None = None,
    ) -> None:
        self.config = config or ConnectionConfig()
        self._connection_factory = connection_factory
        # Position-quality gate (Faz 4 / M8). Defaults to a conservative,
        # enabled gate; pass InjectionGateConfig(enabled=False) to opt out.
        self.gate = gate if gate is not None else InjectionGateConfig()
        self._conn: Any | None = None
        self._sent_count = 0
        self._blocked_count = 0
        self._last_decision: InjectionDecision | None = None

    # -- lifecycle ---------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._conn is not None

    @property
    def sent_count(self) -> int:
        """Number of GPS_INPUT packets successfully handed to the link."""
        return self._sent_count

    @property
    def blocked_count(self) -> int:
        """Number of estimates rejected by the injection quality gate (no-send)."""
        return self._blocked_count

    @property
    def last_decision(self) -> InjectionDecision | None:
        """Most recent injection-gate decision (eligible/blocked + reason)."""
        return self._last_decision

    def connect(self) -> "AutopilotAdapter":
        """Open the MAVLink connection. Idempotent: a no-op if already open.

        ``pymavlink`` is imported here (lazily) so that importing this module
        does not require pymavlink to be installed.
        """
        if self._conn is not None:
            return self

        if self._connection_factory is not None:
            self._conn = self._connection_factory(self.config)
            return self

        try:
            from pymavlink import mavutil  # type: ignore import-not-found
        except ImportError as exc:  # pragma: no cover - exercised via mock path
            raise RuntimeError(
                "pymavlink is required for a live autopilot connection but is "
                "not installed. Install pymavlink or pass a connection_factory "
                "(e.g. in tests)."
            ) from exc

        self._conn = mavutil.mavlink_connection(
            self.config.device,
            baud=self.config.baud,
            source_system=self.config.source_system,
            source_component=self.config.source_component,
        )
        return self

    def disconnect(self) -> None:
        """Close the MAVLink connection. Idempotent: a no-op if already closed."""
        conn = self._conn
        self._conn = None
        if conn is None:
            return
        close = getattr(conn, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> "AutopilotAdapter":
        return self.connect()

    def __exit__(self, *exc: object) -> None:
        self.disconnect()

    # -- send --------------------------------------------------------------

    def send(
        self,
        command: AutopilotCommand,
        fused_state: FusedNavigationState | None = None,
    ) -> dict[str, Any] | None:
        """Marshal ``command`` to a ``GPS_INPUT`` packet and transmit it.

        Safe and cheap to call on every camera frame. Returns the packet dict
        that was sent, or ``None`` if the adapter is disconnected and
        ``config.raise_if_disconnected`` is ``False``.

        Raises
        ------
        RuntimeError
            If disconnected and ``config.raise_if_disconnected`` is ``True``.
        ValueError
            If ``command`` is not a ``gps_injection`` command.
        """
        if command.command_type != "gps_injection":
            raise ValueError(
                f"AutopilotAdapter.send expects a 'gps_injection' command, "
                f"got {command.command_type!r}"
            )

        if self._conn is None:
            if self.config.raise_if_disconnected:
                raise RuntimeError("AutopilotAdapter.send called while disconnected")
            return None

        # Position-quality gate (Faz 4 / M8): never inject an estimate that is
        # not a committed fix or whose horizontal uncertainty is too large. A
        # blocked estimate is a *no-send* (safer than a packet the autopilot
        # might trust). Disconnected sends short-circuit above, unaffected.
        payload = command.payload
        decision = evaluate_injection(
            status=payload.get("status"),
            horizontal_uncertainty_m=horizontal_uncertainty(
                payload.get("error_m"),
                fused_state.uncertainty_m if fused_state is not None else None,
            ),
            config=self.gate,
        )
        self._last_decision = decision
        if not decision.eligible:
            self._blocked_count += 1
            return None

        packet = build_gps_input(
            command,
            fused_state,
            gps_id=self.config.gps_id,
            satellites_visible=self.config.satellites_visible,
        )

        mav = getattr(self._conn, "mav", None)
        if mav is None:
            raise RuntimeError(
                "MAVLink connection has no 'mav' attribute; cannot send GPS_INPUT."
            )
        mav.gps_input_send(**packet)
        self._sent_count += 1
        return packet


__all__ = [
    "ConnectionConfig",
    "AutopilotAdapter",
]
