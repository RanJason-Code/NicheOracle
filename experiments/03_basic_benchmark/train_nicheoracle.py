"""Train NicheOracle (QSGF) on a Basic spatial perturbation benchmark split (Figure 2)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _train import run

if __name__ == "__main__":
    run("basic", "m_spacseq", architecture="qsgf")
