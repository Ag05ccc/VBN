"""Telemetry router: the intermediary fan-out for decoded autopilot telemetry.

This is the ROUTING layer for milestone M4. It sits between the
:class:`~vns.communication.telemetry_receiver.MAVLinkTelemetryReceiver`
(which decodes raw MAVLink into VNS boundary objects) and the downstream
consumers, decoupling them so neither side needs to know about the other.

Intended consumers (wiring DEFERRED to the integration phase)
-------------------------------------------------------------
* **M6 realistic-camera module** -- subscribes to ``NavigationState`` to drive
  attitude-aware view rendering from the freshest autopilot pose.
* **M2 high_rate INS path** -- subscribes to ``ImuSample`` (and optionally
  ``NavigationState``) to propagate dead-reckoning at the autopilot output rate.
* **Fusion** -- subscribes to ``NavigationState`` (and/or ``ImuSample``) as an
  external measurement/prediction input.

The router is pure Python: no MAVLink, no I/O. It is therefore unit-testable
with fake messages and safe to import anywhere.

Message kinds
-------------
A consumer subscribes for a specific *kind* of message. The default kind for a
message object is its class name (e.g. ``"NavigationState"``, ``"ImuSample"``),
resolved automatically by :meth:`TelemetryRouter.publish`. A consumer may also
subscribe with ``msg_kind=None`` (or :data:`ANY_KIND`) to receive *every*
published message regardless of type.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Sentinel kind: a subscription registered under this receives every message.
ANY_KIND = "*"

# A consumer callback. Receives the published message object; return is ignored.
Callback = Callable[[Any], Any]


def message_kind(message: Any) -> str:
    """Return the routing kind for a message object.

    Defaults to the object's class name, which matches the canonical boundary
    types (``NavigationState``, ``ImuSample``). Centralised here so receiver and
    router agree on the key.
    """
    return type(message).__name__


class TelemetryRouter:
    """Publish/subscribe fan-out for decoded telemetry boundary objects.

    A single router instance is shared by the receiver (the publisher) and the
    consumers (subscribers). Dispatch is synchronous and in subscription order.
    A subscriber that raises is logged and skipped so one bad consumer cannot
    break delivery to the others.
    """

    def __init__(self) -> None:
        # kind -> list of callbacks (list preserves subscription order and
        # allows the same callback to subscribe to multiple kinds).
        self._subscribers: dict[str, list[Callback]] = {}

    # -- subscription ------------------------------------------------------

    def subscribe(self, callback: Callback, msg_kind: str | type | None = None) -> Callback:
        """Register ``callback`` to receive messages of ``msg_kind``.

        Parameters
        ----------
        callback:
            Called with the published message object on every matching publish.
        msg_kind:
            The kind to subscribe to. May be:
            * a string kind (e.g. ``"NavigationState"``),
            * a class (its ``__name__`` is used, e.g. ``ImuSample``),
            * ``None`` -- subscribe to *all* messages (equivalent to
              :data:`ANY_KIND`).

        Returns ``callback`` unchanged so it can be used as a decorator. A
        callback may subscribe to the same kind only once; duplicate
        subscriptions for the same (kind, callback) pair are ignored.
        """
        kind = self._resolve_kind(msg_kind)
        handlers = self._subscribers.setdefault(kind, [])
        if callback not in handlers:
            handlers.append(callback)
        return callback

    def unsubscribe(self, callback: Callback, msg_kind: str | type | None = None) -> bool:
        """Remove ``callback`` from ``msg_kind`` (or all kinds if not given).

        Returns ``True`` if at least one subscription was removed.
        """
        removed = False
        if msg_kind is None:
            # Remove from every kind (including ANY_KIND).
            for kind, handlers in list(self._subscribers.items()):
                if callback in handlers:
                    handlers.remove(callback)
                    removed = True
                if not handlers:
                    del self._subscribers[kind]
            return removed

        kind = self._resolve_kind(msg_kind)
        handlers = self._subscribers.get(kind)
        if handlers and callback in handlers:
            handlers.remove(callback)
            removed = True
            if not handlers:
                del self._subscribers[kind]
        return removed

    def subscriber_count(self, msg_kind: str | type | None = None) -> int:
        """Number of distinct callbacks that would receive ``msg_kind``.

        With ``msg_kind`` given, counts handlers for that kind PLUS the
        ANY_KIND handlers (since those also receive it), without double-counting
        a callback subscribed to both. With ``msg_kind=None`` returns the total
        number of (kind, callback) registrations.
        """
        if msg_kind is None:
            return sum(len(h) for h in self._subscribers.values())
        kind = self._resolve_kind(msg_kind)
        if kind == ANY_KIND:
            return len(self._subscribers.get(ANY_KIND, []))
        # Dedupe by identity (callbacks need not be hashable).
        recipients = {id(h) for h in self._subscribers.get(kind, [])}
        recipients.update(id(h) for h in self._subscribers.get(ANY_KIND, []))
        return len(recipients)

    # -- publish -----------------------------------------------------------

    def publish(self, message: Any, msg_kind: str | type | None = None) -> int:
        """Dispatch ``message`` to all matching subscribers.

        The kind is taken from ``msg_kind`` when supplied, otherwise inferred
        from the message's class name. Handlers registered for the resolved kind
        AND handlers registered for :data:`ANY_KIND` are invoked (each callback
        at most once, even if subscribed to both). A handler that raises is
        logged and skipped.

        Returns the number of handlers invoked.
        """
        kind = self._resolve_kind(msg_kind) if msg_kind is not None else message_kind(message)

        # Build the recipient list: kind-specific first (subscription order),
        # then ANY_KIND handlers not already included.
        seen: set[int] = set()
        recipients: list[Callback] = []
        for handler in self._subscribers.get(kind, []):
            if id(handler) not in seen:
                seen.add(id(handler))
                recipients.append(handler)
        if kind != ANY_KIND:
            for handler in self._subscribers.get(ANY_KIND, []):
                if id(handler) not in seen:
                    seen.add(id(handler))
                    recipients.append(handler)

        delivered = 0
        for handler in recipients:
            try:
                handler(message)
                delivered += 1
            except Exception:  # noqa: BLE001 - isolate one bad consumer
                logger.exception(
                    "TelemetryRouter subscriber %r raised handling kind %r",
                    handler,
                    kind,
                )
        return delivered

    def publish_all(self, messages: Any) -> int:
        """Publish an iterable of messages, inferring each one's kind.

        Convenience for forwarding a batch from
        :meth:`MAVLinkTelemetryReceiver.poll`. Returns the total number of
        handler invocations across all messages.
        """
        total = 0
        for message in messages:
            total += self.publish(message)
        return total

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _resolve_kind(msg_kind: str | type | None) -> str:
        if msg_kind is None:
            return ANY_KIND
        if isinstance(msg_kind, type):
            return msg_kind.__name__
        return str(msg_kind)


__all__ = [
    "TelemetryRouter",
    "ANY_KIND",
    "message_kind",
]
