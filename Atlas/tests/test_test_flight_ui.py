import importlib.util
from pathlib import Path

from PIL import Image

from atlas.tiles.database import TileDatabase


def _load_tile_viewer():
    path = Path(__file__).resolve().parents[1] / "scripts" / "tile_viewer.py"
    spec = importlib.util.spec_from_file_location("atlas_tile_viewer", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


tile_viewer = _load_tile_viewer()


def test_atlas_viewer_exposes_test_flight_controls(tmp_path):
    db = TileDatabase(tmp_path / "tiles.sqlite")

    html = tile_viewer.make_html(str(db.db_path))

    assert "/api/test-flight/start" in html
    assert "startTestFlight" in html
    assert "Camera Frame" in html
    assert "VBN Test Flight" in html
    assert "setupCollapsiblePanels" in html
    assert "flight-until-done" in html
    assert "flight-lightglue-viz" in html
    assert "flight-top-k" in html
    assert "LightGlue Matches" in html
    assert "e.code !== 'Space'" in html
    assert "togglePauseTestFlight" in html
    assert "isTypingTarget" in html
    assert "match-viz" in html
    assert "flight-verify" in html
    assert "/api/routes/save" in html
    assert "Default Line" in html
    assert "Backend Monitor" in html
    assert "/backend" in html
    assert "Detailed View" in html
    assert "/match-detail" in html
    assert "transform: rotate(-90deg)" in html
    assert "compareAreaLayer" in html
    assert "cropSizeText" in html
    assert "estimatedFootprintLayer" in html
    assert "matched camera footprint" in html


def test_datatest_viewer_exposes_low_rate_and_fusion_controls():
    html = tile_viewer.make_datatest_html()

    assert "Low-Rate Params" in html
    assert "r-search-radius" in html
    assert "r-max-search-radius" in html
    assert "r-topk" in html
    assert "r-lg-viz" in html
    assert "r-verify" in html
    assert "Fusion Params" in html
    assert "r-low-rate-n" in html
    assert "r-fusion-gate-k" in html
    assert "r-low-rate-uncert" in html
    assert "r-low-rate-on-loss" in html
    assert "include_match_debug" in html


def test_atlas_backend_monitor_page_and_status_are_available(tmp_path, monkeypatch):
    db = TileDatabase(tmp_path / "tiles.sqlite")
    monkeypatch.setattr(tile_viewer, "DB_PATH", db.db_path)

    html = tile_viewer.make_backend_html()
    status = tile_viewer.backend_status()

    assert "Atlas Backend Monitor" in html
    assert "/api/backend/status" in html
    assert "log-message" in html
    assert "test_flight" in status
    assert "logs" in status
    assert status["atlas"]["db"]["path"] == str(db.db_path)


def test_low_rate_query_response_uses_vns_query(monkeypatch):
    def fake_query_image(**kwargs):
        return {
            "config_path": "configs/atlas_local_dinov3_vlad.yaml",
            "image_path": kwargs["image_path"],
            "top_k": kwargs["top_k"],
            "descriptor_dim": 65536,
            "true_location": (38.0, 34.0),
            "matches": [
                {
                    "rank": 0,
                    "tile_id": 1,
                    "lat_center": 38.0,
                    "lon_center": 34.0,
                    "distance": 0.0,
                    "error_m": 0.0,
                }
            ],
        }

    import vns.cli.query_low_rate as query_low_rate

    monkeypatch.setattr(query_low_rate, "query_image", fake_query_image)

    data, code = tile_viewer.low_rate_query_response({
        "config": "atlas_local_dinov3_vlad",
        "image": "query.png",
        "top_k": 3,
        "use_gpu": False,
    })

    assert code == 200
    assert data["descriptor_dim"] == 65536
    assert data["matches"][0]["tile_id"] == 1


def test_atlas_match_detail_page_is_available(tmp_path):
    db = TileDatabase(tmp_path / "tiles.sqlite")

    html = tile_viewer.make_match_detail_html(str(db.db_path))

    assert "Atlas Match Detail" in html
    assert "/api/test-flight/state" in html
    assert "togglePauseFromDetail" in html
    assert "e.code !== 'Space'" in html
    assert "Reference Views" in html
    assert "camera footprint" in html
    assert "matched camera footprint" in html
    assert "VBN estimate" in html
    assert "transform: rotate(-90deg)" in html
    assert "map-side" in html
    assert "cropSizeText" in html
    assert "match-img" in html
    assert "Camera / Compared Map Matches" in html
    assert "fillOpacity: 0.16" in html
    assert "fillOpacity: 0.18" in html


def test_atlas_viewer_uses_downloaded_tile_native_zoom(tmp_path):
    db = TileDatabase(tmp_path / "tiles.sqlite")
    db.insert_tile(14, 1, 1, 38.0, 34.0, "missing14.png")
    db.insert_tile(15, 2, 2, 38.1, 34.1, "missing15.png")

    html = tile_viewer.make_html(str(db.db_path))

    assert "minZoom: 14" in html
    assert "maxNativeZoom: 15" in html


def test_resolve_tile_image_path_uses_database_image_path(tmp_path):
    db = TileDatabase(tmp_path / "tiles.sqlite")
    tile_path = tmp_path / "custom_tile.png"
    Image.new("RGB", (8, 8), (20, 40, 60)).save(tile_path)
    db.insert_tile(15, 123, 456, 38.0, 34.0, str(tile_path))

    assert tile_viewer.resolve_tile_image_path(str(db.db_path), 15, 123, 456) == tile_path


def test_default_route_uses_largest_highest_zoom_region():
    route = tile_viewer.default_route_from_regions(
        [
            {
                "zoom": 14,
                "count": 1000,
                "lat_min": 10.0,
                "lat_max": 11.0,
                "lon_min": 20.0,
                "lon_max": 22.0,
            },
            {
                "zoom": 15,
                "count": 20,
                "lat_min": 38.0,
                "lat_max": 38.1,
                "lon_min": 34.0,
                "lon_max": 34.4,
            },
        ]
    )

    assert route["name"] == "Default Line"
    assert route["readonly"] is True
    assert route["points"][0]["lon"] < route["points"][1]["lon"]
    assert route["points"][0]["lat"] == route["points"][1]["lat"]


def test_named_route_library_can_save_and_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(tile_viewer, "ROUTES_PATH", tmp_path / "routes.json")

    route = tile_viewer.save_named_route(
        "A",
        [(38.0, 34.0), (38.1, 34.1)],
    )
    loaded = tile_viewer.get_named_route("A")
    deleted = tile_viewer.delete_named_route("A")

    assert route["name"] == "A"
    assert loaded["points"][0]["lat"] == 38.0
    assert deleted is True
    assert tile_viewer.get_named_route("A") is None


def test_route_payload_accepts_common_waypoint_shapes():
    route = tile_viewer._parse_route_payload(
        {
            "waypoints": [
                {"lat": 38.0, "lon": 34.0},
                {"lat": "38.1", "lng": "34.1"},
                [38.2, 34.2],
            ]
        }
    )

    assert route == [(38.0, 34.0), (38.1, 34.1), (38.2, 34.2)]


def test_route_config_aoi_error_reports_dataset_mismatch(monkeypatch):
    monkeypatch.setattr(tile_viewer, "resolve_config_path", lambda name: name)
    monkeypatch.setattr(
        tile_viewer,
        "load_config",
        lambda path: {
            "area_of_interest": {
                "lat_min": 38.62,
                "lat_max": 38.70,
                "lon_min": 34.80,
                "lon_max": 34.92,
            }
        },
    )

    error = tile_viewer._route_config_aoi_error(
        "atlas_local_dinov3_vlad",
        [(39.30, 30.90), (39.40, 31.00)],
    )

    assert error is not None
    assert "outside the selected dataset AOI" in error
    assert "atlas_local_dinov3_vlad" in error


def test_route_config_aoi_error_accepts_route_inside_dataset(monkeypatch):
    monkeypatch.setattr(tile_viewer, "resolve_config_path", lambda name: name)
    monkeypatch.setattr(
        tile_viewer,
        "load_config",
        lambda path: {
            "area_of_interest": {
                "lat_min": 38.62,
                "lat_max": 38.70,
                "lon_min": 34.80,
                "lon_max": 34.92,
            }
        },
    )

    error = tile_viewer._route_config_aoi_error(
        "atlas_local_dinov3_vlad",
        [(38.65, 34.84), (38.67, 34.88)],
    )

    assert error is None


def test_test_flight_session_rejects_missing_route():
    session = tile_viewer.AtlasTestFlightSession()

    data, code = session.start({"route": [{"lat": 38.0, "lon": 34.0}]})

    assert code == 400
    assert "Route" in data["error"]
