#!/usr/bin/env python3
"""Standalone entrypoint for `python scripts/swarmhunt.py <keygen|register|claim|run-canary|submit>`."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from swarm_hunt.canary_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
