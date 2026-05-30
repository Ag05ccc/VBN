from vns.simulation.routes import ROUTE_BUILDERS, cross_route, lawnmower_route, rectangular_route


def test_rectangular_route_stays_inside_aoi():
    route = rectangular_route(10.0, 12.0, 20.0, 24.0, margin=0.1)

    assert route == [
        (10.2, 20.4),
        (11.8, 20.4),
        (11.8, 23.6),
        (10.2, 23.6),
    ]


def test_lawnmower_route_uses_requested_number_of_legs():
    route = lawnmower_route(10.0, 12.0, 20.0, 24.0, margin=0.0, n_legs=3)

    assert len(route) == 6
    assert route[0] == (10.0, 20.0)
    assert route[1] == (12.0, 20.0)
    assert route[2] == (12.0, 22.0)
    assert route[3] == (10.0, 22.0)


def test_cross_route_revisits_center():
    route = cross_route(10.0, 12.0, 20.0, 24.0, margin=0.0)

    assert len(route) == 8
    assert route[0] == route[2] == route[4] == route[6] == (11.0, 22.0)


def test_route_builders_exports_expected_profiles():
    assert set(ROUTE_BUILDERS) == {"rectangle", "diagonal", "lawnmower", "figure8", "cross"}
