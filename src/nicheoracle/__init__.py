"""Core NicheOracle models, counterfactual soft pairing, and QSGF geometry."""

from .api import NicheOracle, NicheOracleConfig
from .geometry.qsgf import (
    BIO_FLOOR_UM,
    RING_CAPS,
    attach_multiscale_features,
    attach_qsgf_features,
    build_exposure_field,
    build_local_neighbors,
    build_multiscale_geometry,
    build_qsgf_geometry,
)
from .model.backbone import NeighborhoodEncoder, SpatialFlow, heun_integrate, integrate
from .model.decoder import LogDecoder
from .model.graph import GraphFlow, GraphLayer, graph_geometry, group0, merge_group0
from .model.perturbation import ESMGuide, ExternalGuide, GOGuide
from .model.qsgf import QSGF_VARIANTS, QSGFFlow
from .pairing.soft_pairing import compute_neighborhood_profiles, counterfactual_soft_pairing

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "NicheOracle",
    "NicheOracleConfig",
    "QSGFFlow",
    "QSGF_VARIANTS",
    "NeighborhoodEncoder",
    "SpatialFlow",
    "heun_integrate",
    "integrate",
    "graph_geometry",
    "GraphLayer",
    "GraphFlow",
    "group0",
    "merge_group0",
    "GOGuide",
    "ExternalGuide",
    "ESMGuide",
    "LogDecoder",
    "counterfactual_soft_pairing",
    "compute_neighborhood_profiles",
    "BIO_FLOOR_UM",
    "RING_CAPS",
    "build_qsgf_geometry",
    "build_exposure_field",
    "attach_qsgf_features",
    "build_local_neighbors",
    "build_multiscale_geometry",
    "attach_multiscale_features",
]
