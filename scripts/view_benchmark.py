#!/usr/bin/env python3
"""Legacy wrapper for `vns-view-benchmark`."""

from vns.cli.view_benchmark import main, parse_args

__all__ = ["main", "parse_args"]


if __name__ == "__main__":
    main()
