"""Optional 64-d NB scVI pretraining and standalone LogDecoder fitting."""

from .scvi_vae import fit_log_decoder, pretrain_scvi

__all__ = ["pretrain_scvi", "fit_log_decoder"]
