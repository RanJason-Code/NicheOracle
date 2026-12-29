"""Reproduce Figure 4 and Figure 5 case-study outputs."""

from _runner import run

STAGES = {
    "niche_swap": "05_niche_swap_and_screening/run_niche_swap.py",
    "tcell_screen": "05_niche_swap_and_screening/run_tcell_spatial_screen.py",
    "receiver_readout": "06_receiver_cell_analysis/run_receiver_readout.py",
    "source_substitution": "06_receiver_cell_analysis/run_virtual_source_substitution.py",
}


if __name__ == "__main__":
    raise SystemExit(run(__doc__, STAGES))
