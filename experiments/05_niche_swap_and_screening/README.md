# Niche swapping and spatial screening

`run_niche_swap.py` reads `rows` and `donor_rows` from `--pairs` and exports native, swapped and paired-difference predictions. `run_tcell_spatial_screen.py` uses the frozen M001 T-cell screening index in `--screen`. Supply the registered row indices, coordinates, aligned matched `reference` expression and the frozen `genes` vector containing `Icam1`. The output contains the predicted expression and effect maps at the registered coordinates.
