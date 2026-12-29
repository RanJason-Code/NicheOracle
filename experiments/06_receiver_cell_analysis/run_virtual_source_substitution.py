"""Apply the Chip2 receiver readout to recomputed source-substitution features."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _receiver import run


if __name__ == "__main__":
    run(substitute=True)
