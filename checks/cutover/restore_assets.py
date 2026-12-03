"""Command-line alias for the native historical asset restore tool."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from cot_navigation.tools.restore_assets import main


if __name__ == '__main__':
    main()
