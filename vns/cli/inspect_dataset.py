"""CLI for inspecting VNS dataset artifacts."""

from __future__ import annotations

import argparse
import json

from vns.debug.dataset_inspection import inspect_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect VNS dataset artifacts.")
    parser.add_argument("--config", default="atlas_local", help="Config path or profile name.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text.")
    return parser.parse_args()


def format_report(report) -> str:
    lines = [
        f"Dataset: {report.dataset_name}",
        f"Config : {report.config_path}",
        "",
        "Tiles:",
        f"  DB exists : {report.tile_db.exists}",
        f"  DB path   : {report.tile_db.path}",
        f"  Count     : {report.tile_db.total_tiles}",
        f"  By zoom   : {report.tile_db.by_zoom or {}}",
        "",
        "Features:",
        f"  Exists    : {report.features.exists}",
        f"  Path      : {report.features.path}",
        f"  Count     : {report.features.count}",
        f"  Dim       : {report.features.embedding_dim}",
        "",
        "FAISS:",
        f"  Index     : {report.index.index_exists}  {report.index.index_path}",
        f"  Metadata  : {report.index.metadata_exists}  {report.index.metadata_path}",
        f"  Vectors   : {report.index.metadata_count}",
        "",
        f"Ready      : {report.ready_for_localization}",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    report = inspect_dataset(args.config)
    if args.json:
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    else:
        print(format_report(report))


if __name__ == "__main__":
    main()
