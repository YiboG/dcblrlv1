"""Compatibility entry point for the offline workstation audit."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from workstation_exchange.audit import FILES, audit_directory, load_json, main

if __name__ == "__main__":
    raise SystemExit(main())
