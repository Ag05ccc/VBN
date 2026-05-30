from vns.core.geo import haversine_m
from vns.runtime.footprint import camera_footprint_polygon


def test_camera_footprint_polygon_returns_square_around_position():
    footprint = camera_footprint_polygon(
        lat=38.0,
        lon=35.0,
        alt_m=100.0,
        fov_deg=60.0,
        heading_deg=0.0,
    )

    assert len(footprint) == 4
    north_edge = (footprint[0]["lat"] + footprint[1]["lat"]) / 2
    south_edge = (footprint[2]["lat"] + footprint[3]["lat"]) / 2
    assert north_edge > 38.0
    assert south_edge < 38.0

    width_m = haversine_m(
        footprint[0]["lat"],
        footprint[0]["lon"],
        footprint[1]["lat"],
        footprint[1]["lon"],
    )
    assert 110.0 < width_m < 120.0


def test_camera_footprint_heading_rotates_polygon():
    north_up = camera_footprint_polygon(
        lat=38.0,
        lon=35.0,
        alt_m=100.0,
        fov_deg=60.0,
        heading_deg=0.0,
    )
    east_up = camera_footprint_polygon(
        lat=38.0,
        lon=35.0,
        alt_m=100.0,
        fov_deg=60.0,
        heading_deg=90.0,
    )

    assert north_up[0]["lat"] > north_up[3]["lat"]
    assert east_up[0]["lon"] > east_up[3]["lon"]
