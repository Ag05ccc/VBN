"""Test path setup for running Atlas tests from repo root or Atlas root."""

from pathlib import Path
import sys

ATLAS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ATLAS_ROOT.parent
if str(ATLAS_ROOT) not in sys.path:
    sys.path.insert(0, str(ATLAS_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
