# Counterfactual pairing

Run `bash experiments/01_counterfactual_pairing/run_pairing.sh --config configs/m_spacseq.yaml`. Target and control TSVs need `x`, `y`, `slice`, `cell_type`, and `niche`. Coordinates use the units specified by the dataset contract. For SubQ include the `pool` column in the control table. The NPZ stores candidates indexed within the supplied control table, soft weights, distances, costs and effective sample sizes. Pool suffixes identify independent SubQ inputs and evaluation references.
