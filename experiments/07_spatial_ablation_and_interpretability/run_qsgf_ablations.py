"""Train from-scratch QSGF component ablations (Figure 6b: w/o spatial, w/o graph, w/o field, Single-scale, w/o gate)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _train import run

if __name__ == "__main__":
    # Override via --architecture {qsgf,no_spatial,no_graph,no_field,single_scale,no_gate,static_niche,no_state_query}
    run("basic", "m_spacseq", architecture="no_spatial")
