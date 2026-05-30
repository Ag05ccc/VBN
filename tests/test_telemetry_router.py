"""Tests for TelemetryRouter: pure-Python pub/sub with fake messages."""

from dataclasses import dataclass

import pytest

from vns.communication.messages import ImuSample, NavigationState
from vns.communication.telemetry_router import ANY_KIND, TelemetryRouter, message_kind


# -- fake/sample messages ----------------------------------------------------


def _nav(t=1.0):
    return NavigationState(t_sec=t, lat=41.0, lon=29.0, alt_m=150.0, heading_deg=90.0)


def _imu(t=1.0):
    return ImuSample(t_sec=t, accel_x=0.0, accel_y=0.0, accel_z=-9.8,
                     gyro_x=0.0, gyro_y=0.0, gyro_z=0.0)


@dataclass
class _Recorder:
    name: str
    seen: list = None

    def __post_init__(self):
        self.seen = []

    def __call__(self, message):
        self.seen.append(message)


# -- kind helper -------------------------------------------------------------


def test_message_kind_is_class_name():
    assert message_kind(_nav()) == "NavigationState"
    assert message_kind(_imu()) == "ImuSample"


# -- basic subscribe/publish -------------------------------------------------


def test_publish_delivers_to_kind_subscriber():
    router = TelemetryRouter()
    rec = _Recorder("nav")
    router.subscribe(rec, "NavigationState")
    nav = _nav()
    delivered = router.publish(nav)
    assert delivered == 1
    assert rec.seen == [nav]


def test_subscribe_by_class_object():
    router = TelemetryRouter()
    rec = _Recorder("nav")
    router.subscribe(rec, NavigationState)  # class, not string
    router.publish(_nav())
    assert len(rec.seen) == 1


def test_multiple_consumers_each_get_the_message():
    router = TelemetryRouter()
    a, b, c = _Recorder("a"), _Recorder("b"), _Recorder("c")
    router.subscribe(a, "NavigationState")
    router.subscribe(b, "NavigationState")
    router.subscribe(c, "NavigationState")
    nav = _nav()
    delivered = router.publish(nav)
    assert delivered == 3
    assert a.seen == [nav] and b.seen == [nav] and c.seen == [nav]


def test_wrong_kind_filtering():
    router = TelemetryRouter()
    nav_rec = _Recorder("nav")
    imu_rec = _Recorder("imu")
    router.subscribe(nav_rec, "NavigationState")
    router.subscribe(imu_rec, "ImuSample")

    router.publish(_nav())
    router.publish(_imu())

    assert len(nav_rec.seen) == 1 and isinstance(nav_rec.seen[0], NavigationState)
    assert len(imu_rec.seen) == 1 and isinstance(imu_rec.seen[0], ImuSample)


def test_publish_with_no_subscribers_returns_zero():
    router = TelemetryRouter()
    assert router.publish(_nav()) == 0


# -- ANY_KIND wildcard -------------------------------------------------------


def test_any_kind_subscriber_receives_all():
    router = TelemetryRouter()
    sink = _Recorder("sink")
    router.subscribe(sink)  # msg_kind=None -> ANY_KIND
    router.publish(_nav())
    router.publish(_imu())
    assert len(sink.seen) == 2


def test_any_kind_via_constant():
    router = TelemetryRouter()
    sink = _Recorder("sink")
    router.subscribe(sink, ANY_KIND)
    router.publish(_imu())
    assert len(sink.seen) == 1


def test_kind_and_any_subscribers_both_invoked_without_double_count():
    router = TelemetryRouter()
    specific = _Recorder("specific")
    wildcard = _Recorder("wildcard")
    router.subscribe(specific, "NavigationState")
    router.subscribe(wildcard)
    delivered = router.publish(_nav())
    assert delivered == 2
    assert len(specific.seen) == 1 and len(wildcard.seen) == 1


def test_callback_subscribed_to_kind_and_any_invoked_once():
    router = TelemetryRouter()
    rec = _Recorder("dual")
    router.subscribe(rec, "NavigationState")
    router.subscribe(rec, ANY_KIND)
    delivered = router.publish(_nav())
    # Same callback registered to both -> invoked exactly once.
    assert delivered == 1
    assert len(rec.seen) == 1


# -- unsubscribe -------------------------------------------------------------


def test_unsubscribe_stops_delivery():
    router = TelemetryRouter()
    rec = _Recorder("nav")
    router.subscribe(rec, "NavigationState")
    assert router.unsubscribe(rec, "NavigationState") is True
    router.publish(_nav())
    assert rec.seen == []


def test_unsubscribe_unknown_returns_false():
    router = TelemetryRouter()
    rec = _Recorder("nav")
    assert router.unsubscribe(rec, "NavigationState") is False


def test_unsubscribe_all_kinds_when_kind_omitted():
    router = TelemetryRouter()
    rec = _Recorder("dual")
    router.subscribe(rec, "NavigationState")
    router.subscribe(rec, "ImuSample")
    assert router.unsubscribe(rec) is True
    router.publish(_nav())
    router.publish(_imu())
    assert rec.seen == []


def test_duplicate_subscribe_is_ignored():
    router = TelemetryRouter()
    rec = _Recorder("nav")
    router.subscribe(rec, "NavigationState")
    router.subscribe(rec, "NavigationState")
    delivered = router.publish(_nav())
    assert delivered == 1
    assert len(rec.seen) == 1


# -- isolation: a raising consumer does not break others ---------------------


def test_raising_consumer_does_not_break_others():
    router = TelemetryRouter()
    good_before = _Recorder("before")

    def bad(_message):
        raise ValueError("boom")

    good_after = _Recorder("after")
    router.subscribe(good_before, "NavigationState")
    router.subscribe(bad, "NavigationState")
    router.subscribe(good_after, "NavigationState")

    nav = _nav()
    delivered = router.publish(nav)
    # Two good consumers delivered; the bad one is counted as not-delivered.
    assert delivered == 2
    assert good_before.seen == [nav]
    assert good_after.seen == [nav]


# -- subscriber_count + publish_all ------------------------------------------


def test_subscriber_count_includes_wildcard():
    router = TelemetryRouter()
    router.subscribe(_Recorder("a"), "NavigationState")
    router.subscribe(_Recorder("w"), ANY_KIND)
    # specific kind sees its own + wildcard
    assert router.subscriber_count("NavigationState") == 2
    # a kind with only the wildcard
    assert router.subscriber_count("ImuSample") == 1
    # total registrations
    assert router.subscriber_count() == 2


def test_publish_all_forwards_batch_and_counts_invocations():
    router = TelemetryRouter()
    nav_rec = _Recorder("nav")
    imu_rec = _Recorder("imu")
    router.subscribe(nav_rec, "NavigationState")
    router.subscribe(imu_rec, "ImuSample")

    total = router.publish_all([_nav(), _imu(), _nav()])
    assert total == 3
    assert len(nav_rec.seen) == 2
    assert len(imu_rec.seen) == 1


def test_publish_explicit_kind_override():
    router = TelemetryRouter()
    rec = _Recorder("custom")
    router.subscribe(rec, "custom_kind")
    # Publish a NavigationState but route it under an explicit custom kind.
    delivered = router.publish(_nav(), msg_kind="custom_kind")
    assert delivered == 1
    assert len(rec.seen) == 1
