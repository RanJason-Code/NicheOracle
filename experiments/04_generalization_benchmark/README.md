# Generalization benchmark

Run `run_unseen_target.py`, `run_unseen_cell_type.py` or `run_unseen_niche.py` once per frozen split. Use the M, SubQ and SP YAMLs for held-out targets, M for held-out cell types and SubQ for held-out niches. The experiment verifies disjoint holdout values across fit and test rows. Include one `niche` label per row for the niche experiment. Use Pool A to prepare SubQ model inputs and Pool B for the evaluation reference.
