#!/usr/bin/env python3
"""Legacy wrapper for `vns-run-benchmark`."""

from vns.cli.run_benchmark import main, parse_args

__all__ = ["main", "parse_args"]


if __name__ == "__main__":
    main()
