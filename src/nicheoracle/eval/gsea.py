"""Weighted preranked GSEA with shared size-matched Monte Carlo nulls."""

import ctypes
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from scipy import sparse

from .gene_metrics import _correlation, _top_scores


def _load_native(path):
    library = ctypes.CDLL(str(Path(path).resolve()))
    integer = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    floating = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    library.make_background.argtypes = [ctypes.c_int, integer, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    library.make_background.restype = ctypes.c_void_p
    library.free_background.argtypes = [ctypes.c_void_p]
    library.free_background.restype = None
    library.score_gsea.argtypes = [ctypes.c_void_p, floating, integer, integer, integer, ctypes.c_int,
                                   floating, floating, floating, floating]
    library.score_gsea.restype = None
    return library


def _enrichment(weights, hits):
    hit_weights = weights[hits]
    cumulative = np.cumsum(hit_weights, axis=-1)
    total = cumulative[..., -1:]
    misses = (hits - np.arange(hits.shape[-1])) * (1.0 / (len(weights) - hits.shape[-1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = 1.0 / total
        before = np.concatenate([np.zeros_like(total), cumulative[..., :-1]], axis=-1) * inverse - misses
        after = cumulative * inverse - misses
    low = np.minimum(0.0, before.min(axis=-1))
    high = np.maximum(0.0, after.max(axis=-1))
    return np.where(total[..., 0] > 0, np.where(high > -low, high, low), np.nan)


def _uint32_draws(seed):
    """Yield the raw stream from a single-word-seeded std::mt19937."""
    generator = np.random.RandomState(seed)
    while True:
        yield from generator.randint(0, 2 ** 32, size=65_536, dtype=np.uint32).tolist()


def _uniform_below(draws, limit):
    product = next(draws) * limit
    if product & 0xFFFFFFFF < limit:
        threshold = (2 ** 32) % limit
        while product & 0xFFFFFFFF < threshold:
            product = next(draws) * limit
    return product >> 32


def _null_background(size, pathway_sizes, permutations, seed):
    """Match the GCC 11 shuffle and shared permutation prefixes in the paper build."""
    draws = _uint32_draws(seed)
    order = list(range(size))
    dtype = np.uint16 if size < 65_536 else np.intp
    samples = {width: np.empty((permutations, width), dtype=dtype) for width in pathway_sizes}
    paired = size ** 2 <= 0xFFFFFFFF
    start = 1 if size % 2 else 2
    for permutation in range(permutations):
        if paired:
            if start == 2:
                other = _uniform_below(draws, 2)
                order[1], order[other] = order[other], order[1]
            for index in range(start, size, 2):
                bound = index + 2
                first, second = divmod(_uniform_below(draws, (index + 1) * bound), bound)
                order[index], order[first] = order[first], order[index]
                order[index + 1], order[second] = order[second], order[index + 1]
        else:
            for index in range(1, size):
                other = _uniform_below(draws, index + 1)
                order[index], order[other] = order[other], order[index]
        for width, hits in samples.items():
            hits[permutation] = np.sort(order[:width])
    return samples


class PrerankedGSEA:
    """Score effects using a gene-by-pathway membership matrix or named gene sets."""

    def __init__(self, pathways, genes, seed=20261113, permutations=1000, native_path=None):
        self.genes = np.asarray(genes, dtype=str)
        if self.genes.ndim != 1 or len(np.unique(self.genes)) != len(self.genes) or permutations < 1:
            raise ValueError("GSEA requires unique gene names and positive permutations")
        self.n = len(self.genes)
        if isinstance(pathways, Mapping):
            self.pathway_names = np.array(list(pathways), dtype=str)
            lookup = {gene: index for index, gene in enumerate(self.genes)}
            members = [sorted({lookup[gene] for gene in entries if gene in lookup}) for entries in pathways.values()]
            self.offsets = np.asarray([0, *np.cumsum([len(group) for group in members])], dtype=np.int32)
            self.members = np.asarray([index for group in members for index in group], dtype=np.int32)
        else:
            membership = sparse.csc_matrix(pathways, copy=True)
            membership.sum_duplicates()
            membership.eliminate_zeros()
            if membership.shape[0] != self.n:
                raise ValueError("membership must have one row per gene")
            self.pathway_names = np.arange(membership.shape[1]).astype(str)
            self.members = np.ascontiguousarray(membership.indices, dtype=np.int32)
            self.offsets = np.ascontiguousarray(membership.indptr, dtype=np.int32)
        self.sizes = np.unique(np.diff(self.offsets))
        if not len(self.sizes) or self.sizes[0] < 1 or self.sizes[-1] >= self.n:
            raise ValueError("each pathway must include between 1 and n_genes - 1 genes")
        self._background = None
        bundled = Path(__file__).with_name("gsea_native.so")
        self._library = _load_native(native_path or bundled) if native_path is not None or bundled.is_file() else None
        if self._library is not None:
            if self.n >= 65536:
                raise ValueError("the native engine requires fewer than 65536 genes")
            self._background = self._library.make_background(self.n, self.sizes, len(self.sizes), permutations, seed)
        else:
            self._null = _null_background(self.n, self.sizes, permutations, seed)

    def close(self):
        if getattr(self, "_background", None):
            self._library.free_background(self._background)
            self._background = None

    def __del__(self):
        self.close()

    def score(self, effect):
        effect = np.asarray(effect, dtype=float)
        if effect.shape != (self.n,) or not np.isfinite(effect).all():
            raise ValueError("GSEA requires a finite effect vector aligned to genes")
        order = np.lexsort((self.genes, -effect))
        rank = np.empty(self.n, dtype=np.int32)
        rank[order] = np.arange(self.n, dtype=np.int32)
        weights = np.ascontiguousarray(abs(effect[order]), dtype=np.float64)
        es, nes = (np.empty(len(self.pathway_names)) for _ in range(2))
        positive, negative = (np.empty(len(self.sizes)) for _ in range(2))
        if self._library is not None:
            if not self._background:
                raise RuntimeError("native GSEA background is closed")
            self._library.score_gsea(self._background, weights, rank, self.members, self.offsets,
                                     len(es), es, nes, positive, negative)
        else:
            for index, size in enumerate(self.sizes):
                null = _enrichment(weights, self._null[size])
                above, below = null[null >= 0], null[null < 0]
                positive[index] = above.mean() if len(above) else np.nan
                negative[index] = -below.mean() if len(below) else np.nan
            for index, (start, stop) in enumerate(zip(self.offsets[:-1], self.offsets[1:])):
                es[index] = _enrichment(weights, np.sort(rank[self.members[start:stop]]))
            groups = np.searchsorted(self.sizes, np.diff(self.offsets))
            with np.errstate(divide="ignore", invalid="ignore"):
                nes[:] = es / np.where(es >= 0, positive[groups], negative[groups])
        return es, nes, positive, negative


def compute_nes_metrics(truth, predicted, names=None):
    truth, predicted = np.asarray(truth, float), np.asarray(predicted, float)
    names = np.arange(len(truth)) if names is None else np.asarray(names)
    if truth.ndim != 1 or predicted.shape != truth.shape or names.shape != truth.shape:
        raise ValueError("NES values and pathway names must be aligned vectors")
    top, signed = _top_scores(truth, predicted, names, 0)
    return dict(nes_pcc=_correlation(truth, predicted), nes_spearman=_correlation(truth, predicted, rank=True),
                nes_rmse=np.sqrt(np.mean((truth - predicted) ** 2)), nes_top50_jaccard=top,
                nes_signed_top50_f1=signed)
