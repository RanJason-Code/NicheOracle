# scVI pretraining

Install the `scvi` extra to run `run_pretrain_scvi.py`. It consumes a prepared count `.h5ad` and an NPZ with integer `train_rows` and `validation_rows`. `run_fit_decoder.py` takes aligned `latent`, `expression`, `train_rows` and `validation_rows` arrays and saves a log-decoder state dictionary. Use the frozen cached latent arrays and decoder weights when following the archived experiment split.
