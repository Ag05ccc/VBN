import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from vns.debug.dataset_inspection import inspect_dataset
from vns.features.store import FeatureStore
from vns.tiles.database import TileDatabase


def _write_config(tmp_path: Path, db_path: Path, store_path: Path, index_path: Path, metadata_path: Path) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
area_of_interest:
  name: inspect_test
tiles:
  zoom: 17
database:
  path: "{db_path}"
features:
  store_path: "{store_path}"
matching:
  index_path: "{index_path}"
  metadata_path: "{metadata_path}"
""",
        encoding="utf-8",
    )
    return config_path


def test_inspect_dataset_reports_ready_artifacts(tmp_path: Path):
    db_path = tmp_path / "tiles.sqlite"
    db = TileDatabase(db_path)
    db.insert_tile(17, 1, 1, 10.0, 20.0, "tile.png")

    store_path = tmp_path / "features.h5"
    FeatureStore(store_path).save(
        np.array([[1.0, 0.0]], dtype=np.float32),
        [1],
        overwrite=True,
    )

    index_path = tmp_path / "faiss.index"
    index_path.write_bytes(b"fake")
    metadata_path = tmp_path / "faiss_meta.npy"
    np.save(metadata_path, {"tile_ids": np.array([1])})

    config_path = _write_config(tmp_path, db_path, store_path, index_path, metadata_path)
    report = inspect_dataset(config_path)

    assert report.dataset_name == "inspect_test"
    assert report.tile_db.total_tiles == 1
    assert report.tile_db.by_zoom == {17: 1}
    assert report.features.count == 1
    assert report.features.embedding_dim == 2
    assert report.index.metadata_count == 1
    assert report.ready_for_localization


def test_inspect_dataset_json_cli(tmp_path: Path):
    db_path = tmp_path / "missing.sqlite"
    store_path = tmp_path / "missing.h5"
    index_path = tmp_path / "missing.index"
    metadata_path = tmp_path / "missing.npy"
    config_path = _write_config(tmp_path, db_path, store_path, index_path, metadata_path)

    result = subprocess.run(
        [sys.executable, "scripts/inspect_dataset.py", "--config", str(config_path), "--json"],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=True,
    )
    data = json.loads(result.stdout)

    assert data["dataset_name"] == "inspect_test"
    assert not data["ready_for_localization"]
