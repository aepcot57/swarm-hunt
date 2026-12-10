"""Allow `python -m swarm_hunt ...` execution."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
