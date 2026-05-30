#!/usr/bin/env python3
"""Legacy wrapper for `vns-prepare-dataset`."""

from vns.cli.prepare_dataset import (
    build_crop_index_command,
    build_options,
    log_plan,
    main,
    run_crop_index_command,
)


if __name__ == "__main__":
    main()
