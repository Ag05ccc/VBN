#!/usr/bin/env python3
"""Legacy wrapper for `vns-inspect-dataset`."""

from vns.cli.inspect_dataset import format_report as _format_report
from vns.cli.inspect_dataset import main, parse_args


if __name__ == "__main__":
    main()
