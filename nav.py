"""Run the isolated source tree with an existing or dedicated Python environment."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cot_navigation.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
