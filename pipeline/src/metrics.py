"""NicheOracle official 15-metric spatial perturbation benchmark evaluator.

Computes all 15 manuscript metrics:
  - 6 gene metrics (target-equal macro mean)
  - 5 Reactome GSEA NES aggregate metrics (target-equal macro mean)
  - 2 spatial gene concordance metrics (L4A, L4B; slice-equal mean)
  - 2 spatial per-position pathway NES metrics (path_L4A, path_L4B; slice-equal mean)

Automatically accelerates GSEA via bundled native/gsea_native.so + native/null_gpu.so
when available, with exact GCC-11-matched pure-NumPy PrerankedGSEA fallback.
"""

from __future__ import annotations

import ctypes as ct
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr


def pc_cols(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean(0)
    b = b - b.mean(0)
    aa = np.sum(a * a, axis=0)
    bb = np.sum(b * b, axis=0)
    den = np.sqrt(aa * bb)
    return np.divide(
        np.sum(a * b, axis=0),
        den,
        out=np.full(np.shape(den), np.nan, dtype=np.float64),
        where=(aa > 1e-12) & (bb > 1e-12) & (den > 1e-12),
    )


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else float("nan")


def compute_gene_metrics(
    obs_mean: np.ndarray,
    pred_mean: np.ndarray,
    ref_mean: np.ndarray,
    pred_nonneg_mean: np.ndarray,
    gene_labels: np.ndarray,
) -> dict[str, float]:
    da = obs_mean - ref_mean
    db = pred_mean - ref_mean
    la = np.log(obs_mean + 1e-6) - np.log(ref_mean + 1e-6)
    lb = np.log(pred_nonneg_mean + 1e-6) - np.log(ref_mean + 1e-6)
    n = min(50, len(obs_mean))
    ia = set(np.lexsort((gene_labels, -np.abs(da)))[:n])
    ib = set(np.lexsort((gene_labels, -np.abs(db)))[:n])
    hit = len(ia & ib)
    mask = np.abs(da) > 0.1
    return dict(
        pcc_delta=_corr(da, db),
        effect_rmse=float(np.sqrt(np.mean((obs_mean - pred_mean) ** 2))),
        lfc_spearman=float(spearmanr(la, lb).statistic) if np.std(la) > 1e-12 and np.std(lb) > 1e-12 else float("nan"),
        sign_acc_0_1=float(np.mean(np.sign(da[mask]) == np.sign(db[mask]))) if mask.any() else float("nan"),
        top50_jaccard=hit / (2 * n - hit),
        signed_top50_f1=sum(
            np.sign(da[j]) == np.sign(db[j]) and abs(da[j]) > 1e-12 and abs(db[j]) > 1e-12
            for j in ia & ib
        ) / n,
    )


def compute_nes_metrics(obs_nes: np.ndarray, pred_nes: np.ndarray, pathway_names: np.ndarray) -> dict[str, float]:
    n = min(50, len(obs_nes))
    ia = set(np.lexsort((pathway_names, -np.abs(obs_nes)))[:n])
    ib = set(np.lexsort((pathway_names, -np.abs(pred_nes)))[:n])
    hit = len(ia & ib)
    return dict(
        nes_pcc=_corr(obs_nes, pred_nes),
        nes_rmse=float(np.sqrt(np.mean((obs_nes - pred_nes) ** 2))),
        nes_spearman=float(spearmanr(obs_nes, pred_nes).statistic)
        if np.std(obs_nes) > 1e-12 and np.std(pred_nes) > 1e-12
        else float("nan"),
        nes_top50_jaccard=hit / (2 * n - hit),
        nes_signed_top50_f1=sum(
            np.sign(obs_nes[j]) == np.sign(pred_nes[j]) and abs(obs_nes[j]) > 0 and abs(pred_nes[j]) > 0
            for j in ia & ib
        ) / n,
    )


def _enrichment(weights: np.ndarray, hits: np.ndarray) -> np.ndarray:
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


def _uint32_draws(seed: int):
    generator = np.random.RandomState(seed)
    while True:
        yield from generator.randint(0, 2**32, size=65_536, dtype=np.uint32).tolist()


def _uniform_below(draws, limit: int) -> int:
    product = next(draws) * limit
    if product & 0xFFFFFFFF < limit:
        threshold = (2**32) % limit
        while product & 0xFFFFFFFF < threshold:
            product = next(draws) * limit
    return product >> 32


def _null_background(size: int, pathway_sizes: np.ndarray, permutations: int, seed: int) -> dict[int, np.ndarray]:
    draws = _uint32_draws(seed)
    order = list(range(size))
    dtype = np.uint16 if size < 65_536 else np.intp
    samples = {int(width): np.empty((permutations, int(width)), dtype=dtype) for width in pathway_sizes}
    paired = size**2 <= 0xFFFFFFFF
    start = 1 if size % 2 else 2
    for perm in range(permutations):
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
            hits[perm] = np.sort(order[:width])
    return samples


class PrerankedGSEA:
    """Weighted preranked GSEA (p=1) using native/gsea_native.so when available or pure-NumPy fallback."""

    def __init__(
        self,
        membership_csc: sparse.csc_matrix,
        genes: np.ndarray,
        *,
        seed: int = 20261113,
        permutations: int = 1000,
        native_so: Path | None = None,
    ):
        self.genes = np.asarray(genes, dtype=str)
        self.n = len(self.genes)
        mm = sparse.csc_matrix(membership_csc, copy=True)
        mm.sum_duplicates()
        mm.eliminate_zeros()
        assert mm.shape[0] == self.n
        self.members = np.ascontiguousarray(mm.indices, dtype=np.int32)
        self.offsets = np.ascontiguousarray(mm.indptr, dtype=np.int32)
        self.sizes = np.unique(np.diff(self.offsets)).astype(np.int32)
        self.pathways = mm.shape[1]
        self.bg = None
        self.lib = None
        self._null = None

        if native_so is not None and Path(native_so).is_file():
            try:
                lib = ct.CDLL(str(Path(native_so).resolve()))
                iptr = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
                fptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
                lib.make_background.argtypes = [ct.c_int, iptr, ct.c_int, ct.c_int, ct.c_uint]
                lib.make_background.restype = ct.c_void_p
                lib.free_background.argtypes = [ct.c_void_p]
                lib.free_background.restype = None
                lib.score_gsea.argtypes = [ct.c_void_p, fptr, iptr, iptr, iptr, ct.c_int, fptr, fptr, fptr, fptr]
                lib.score_gsea.restype = None
                self.lib = lib
                self.bg = lib.make_background(self.n, self.sizes, len(self.sizes), permutations, seed)
            except OSError:
                self.lib = None
                self.bg = None

        if self.lib is None and permutations > 0:
            self._null = _null_background(self.n, self.sizes, permutations, seed)

    def close(self) -> None:
        if self.bg and self.lib is not None:
            self.lib.free_background(self.bg)
            self.bg = None

    def __del__(self) -> None:
        self.close()

    def score(self, effect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        effect = np.asarray(effect, dtype=np.float64)
        order = np.lexsort((self.genes, -effect))
        rank = np.empty(self.n, dtype=np.int32)
        rank[order] = np.arange(self.n, dtype=np.int32)
        weights = np.ascontiguousarray(np.abs(effect[order]), dtype=np.float64)

        es = np.empty(self.pathways, dtype=np.float64)
        nes = np.empty(self.pathways, dtype=np.float64)
        pos = np.empty(len(self.sizes), dtype=np.float64)
        neg = np.empty(len(self.sizes), dtype=np.float64)

        if self.lib is not None:
            self.lib.score_gsea(self.bg, weights, rank, self.members, self.offsets, self.pathways, es, nes, pos, neg)
            return es, nes

        for idx, (start, stop) in enumerate(zip(self.offsets[:-1], self.offsets[1:])):
            es[idx] = _enrichment(weights, np.sort(rank[self.members[start:stop]]))
        if self._null is None:
            return es, np.full_like(es, np.nan)
        for idx, size in enumerate(self.sizes):
            null = _enrichment(weights, self._null[int(size)])
            above, below = null[null >= 0], null[null < 0]
            pos[idx] = above.mean() if len(above) else np.nan
            neg[idx] = -below.mean() if len(below) else np.nan
        groups = np.searchsorted(self.sizes, np.diff(self.offsets))
        with np.errstate(divide="ignore", invalid="ignore"):
            nes[:] = es / np.where(es >= 0, pos[groups], neg[groups])
        return es, nes


class GPUBatchedGSEA:
    """Optional GPU-accelerated batch GSEA using native/gsea_native.so + native/null_gpu.so."""

    def __init__(self, reference: PrerankedGSEA, membership_csc: sparse.csc_matrix, genes: np.ndarray, null_gpu_so: Path):
        if reference.lib is None or reference.bg is None:
            raise RuntimeError("GPUBatchedGSEA requires native/gsea_native.so")
        self.genes = np.asarray(genes, dtype=str)
        self.fast_es = PrerankedGSEA(membership_csc, genes, permutations=0, native_so=Path(reference.lib._name))
        self.sizes = reference.sizes
        self.lookup = np.searchsorted(self.sizes, np.diff(reference.offsets))
        void = ct.c_void_p
        reference.lib.copy_background.argtypes = [void, ct.c_int, void]
        offsets = np.r_[0, np.cumsum(self.sizes.astype("int64") * 1000)[:-1]].astype("int32")
        hits = np.empty(int(self.sizes.sum()) * 1000, dtype="uint16")
        for j, k in enumerate(self.sizes):
            a = np.empty((1000, int(k)), dtype="uint16")
            reference.lib.copy_background(reference.bg, j, a.ctypes.data)
            hits[offsets[j] : offsets[j] + a.size] = a.T.reshape(-1)
        self.lib = ct.CDLL(str(Path(null_gpu_so).resolve()))
        self.lib.setup.argtypes = [ct.POINTER(void), void, ct.c_int, void, void, ct.c_int, ct.c_int, ct.c_int]
        self.lib.score_batch.argtypes = [void, void, void, ct.c_int]
        self.ptr = void()
        rc = self.lib.setup(
            ct.byref(self.ptr), hits.ctypes.data, hits.size, offsets.ctypes.data,
            self.sizes.ctypes.data, len(self.sizes), len(self.genes), 64,
        )
        if rc != 0:
            raise RuntimeError(f"null_gpu.so setup failed with code {rc}")

    def score(self, vectors: np.ndarray) -> np.ndarray:
        assert 0 < len(vectors) <= 64
        effects = np.asarray(vectors, dtype="float64")
        weights = np.empty_like(effects)
        es = np.empty((len(effects), self.fast_es.pathways), dtype="float64")
        for j, v in enumerate(effects):
            weights[j] = np.abs(v[np.lexsort((self.genes, -v))])
            es[j] = self.fast_es.score(v)[0]
        means = np.empty((len(effects), len(self.sizes), 2), dtype="float64")
        assert self.lib.score_batch(self.ptr, weights.ctypes.data, means.ctypes.data, len(effects)) == 0
        with np.errstate(divide="ignore", invalid="ignore"):
            return es / means[np.arange(len(effects))[:, None], self.lookup[None, :], (es < 0).astype(int)]

    def close(self) -> None:
        self.fast_es.close()


METRIC_ORDER = [
    ("gene", "pcc_delta", "Gene Delta PCC", "↑"),
    ("gene", "effect_rmse", "Gene Effect RMSE", "↓"),
    ("gene", "lfc_spearman", "Gene LFC Spearman", "↑"),
    ("gene", "sign_acc_0_1", "Gene Sign Accuracy (|d|>0.1)", "↑"),
    ("gene", "top50_jaccard", "Gene Top-50 Jaccard", "↑"),
    ("gene", "signed_top50_f1", "Gene Signed Top-50 F1", "↑"),
    ("pathway", "nes_pcc", "Pathway NES PCC", "↑"),
    ("pathway", "nes_rmse", "Pathway NES RMSE", "↓"),
    ("pathway", "nes_spearman", "Pathway NES Spearman", "↑"),
    ("pathway", "nes_top50_jaccard", "Pathway NES Top-50 Jaccard", "↑"),
    ("pathway", "nes_signed_top50_f1", "Pathway NES Signed Top-50 F1", "↑"),
    ("spatial", "L4A", "Spatial Gene L4A PCC", "↑"),
    ("spatial", "L4B", "Spatial Gene L4B PCC", "↑"),
    ("spatial_nes", "path_L4A", "Spatial Pathway L4A PCC", "↑"),
    ("spatial_nes", "path_L4B", "Spatial Pathway L4B PCC", "↑"),
]


def evaluate_predictions(
    pred_dir: Path,
    paired_dir: Path,
    vae_dir: Path,
    expr_root: Path,
    eval_contract_dir: Path,
    native_dir: Path,
    folds: list[str],
    *,
    min_unit_positions: int = 20,
    min_pathways: int = 50,
    gsea_seed: int = 20261113,
    gsea_permutations: int = 1000,
    skip_spatial_nes: bool = False,
    obs_snes_cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate SubQ Full-Pool Basic predictions across subQ-1..5 on all 15 official metrics."""
    pred_dir = Path(pred_dir)
    paired_dir = Path(paired_dir)
    eval_contract_dir = Path(eval_contract_dir)

    genes = np.asarray(np.load(Path(vae_dir) / "shared_representation/genes.npy", allow_pickle=True).astype(str), dtype=str)
    panel = pd.read_csv(eval_contract_dir / "genes_5000.csv")
    lookup = dict(zip(panel["gene_id"].astype(str), panel["gene_symbol"].astype(str)))
    symbols = np.asarray([lookup.get(str(g), str(g)) for g in genes], dtype=str)

    mm = sparse.load_npz(eval_contract_dir / "pathway_membership.npz").tocsc()
    pathway_names = np.asarray(json.loads((eval_contract_dir / "pathways.json").read_text(encoding="utf-8")), dtype=str)
    keep_p = np.load(eval_contract_dir / "keep_unique_pathways.npy").astype(np.int64)

    native_cpu = Path(native_dir) / "gsea_native.so"
    native_gpu = Path(native_dir) / "null_gpu.so"
    engine = PrerankedGSEA(mm, genes, seed=gsea_seed, permutations=gsea_permutations, native_so=native_cpu)

    gpu = None
    if not skip_spatial_nes and native_gpu.is_file() and engine.lib is not None:
        try:
            gpu = GPUBatchedGSEA(engine, mm, genes, native_gpu)
        except Exception as exc:
            print(f"[WARN] GPU GSEA unavailable ({exc}); falling back to CPU for spatial NES.", flush=True)

    rows = []
    try:
        for fold in folds:
            contract = paired_dir / fold
            rec = pd.read_parquet(contract / "records.parquet")
            indices = np.load(contract / "test_primary_indices.npy").astype(np.int64)
            selected = rec.iloc[indices]
            spots = selected["index"].astype(str).to_numpy()

            expr = np.load(Path(expr_root) / fold / "expression.npy", mmap_mode="r")
            obs = np.asarray(expr[indices], dtype=np.float64)
            ref = np.zeros_like(obs)
            with np.load(contract / "soft_pairing.npz") as pair:
                cands = pair["candidates"][indices]
                wts = pair["weights"][indices]
            for ca, ww in zip(cands.T, wts.T):
                ok = (ca >= 0) & (ww > 0)
                ref[ok] += np.asarray(expr[len(rec) + ca[ok]], dtype=np.float64) * ww[ok, None]

            pred_file = pred_dir / f"NicheOracle__{fold}.npz"
            with np.load(pred_file, allow_pickle=True) as z:
                ix = pd.Index(z["spots"].astype(str)).get_indexer(spots)
                assert (ix >= 0).all() and len(np.unique(ix)) == len(ix), f"Spot alignment failed: {pred_file}"
                np.testing.assert_array_equal(z["genes"].astype(str), genes)
                pred = z["prediction"][ix].astype(np.float64)
                assert np.isfinite(pred).all(), f"Non-finite prediction in {pred_file}"

            pools = [
                (str(target), f"{fold}/{target}/{niche}", idx)
                for (target, niche), idx in selected.groupby(["gene", "niche"]).indices.items()
                if len(idx) >= min_unit_positions
            ]

            # 1) 6 Gene metrics + 5 Aggregate Reactome GSEA NES metrics
            for target, uid, ix_u in pools:
                keep_g = (symbols != target) & (genes != target)
                a = obs[ix_u].mean(0)
                r = ref[ix_u].mean(0)
                b = pred[ix_u].mean(0)
                bp = np.maximum(pred[ix_u], 0.0).mean(0)
                for k, v in compute_gene_metrics(a[keep_g], b[keep_g], r[keep_g], bp[keep_g], genes[keep_g]).items():
                    rows.append(dict(fold=fold, unit=uid, group=target, domain="gene", metric=k, value=v))

                obs_nes = engine.score(a - r)[1]
                pred_nes = engine.score(b - r)[1]
                fin = np.isfinite(obs_nes) & np.isfinite(pred_nes)
                if fin.sum() >= min_pathways:
                    for k, v in compute_nes_metrics(obs_nes[fin], pred_nes[fin], pathway_names[fin]).items():
                        rows.append(dict(fold=fold, unit=uid, group=target, domain="pathway", metric=k, value=v))

            # 2) 2 Spatial gene metrics (L4A, L4B)
            for level in ("L4A", "L4B"):
                truth = obs if level == "L4A" else obs - ref
                est = pred if level == "L4A" else pred - ref
                cors = np.concatenate([pc_cols(truth[:, j : j + 128], est[:, j : j + 128]) for j in range(0, len(genes), 128)])
                rows.append(dict(
                    fold=fold,
                    unit=fold,
                    group=fold,
                    domain="spatial",
                    metric=level,
                    value=float(cors[np.isfinite(cors)].mean()),
                ))

            # 3) 2 Spatial per-position pathway NES metrics (path_L4A, path_L4B)
            if not skip_spatial_nes:
                def _score_pos(mat: np.ndarray, cache_file: Path | None = None) -> np.ndarray:
                    if cache_file is not None and cache_file.exists():
                        arr = np.load(cache_file, mmap_mode="r")
                        if arr.shape == (len(mat), 2, len(keep_p)):
                            return arr
                    blocks = []
                    if gpu is not None:
                        for s0 in range(0, len(mat), 32):
                            part = mat[s0 : s0 + 32].astype(np.float64)
                            eff = np.stack((part, part - ref[s0 : s0 + 32]), axis=1).reshape(-1, len(genes))
                            res = gpu.score(eff)[:, keep_p]
                            blocks.append(res.reshape(len(part), 2, len(keep_p)))
                    else:
                        for i in range(len(mat)):
                            v0 = engine.score(mat[i])[1][keep_p]
                            v1 = engine.score(mat[i] - ref[i])[1][keep_p]
                            blocks.append(np.stack((v0, v1), axis=0)[None])
                    arr = np.concatenate(blocks, axis=0)
                    if cache_file is not None:
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        np.save(cache_file, arr)
                    return arr

                obs_cache = (obs_snes_cache_dir / f"Observed_{fold}.npy") if obs_snes_cache_dir is not None else None
                t_snes = _score_pos(obs, cache_file=obs_cache)
                p_snes = _score_pos(pred, cache_file=None)
                for ch, level in enumerate(("path_L4A", "path_L4B")):
                    pcor = pc_cols(t_snes[:, ch], p_snes[:, ch])
                    rows.append(dict(
                        fold=fold,
                        unit=fold,
                        group=fold,
                        domain="spatial_nes",
                        metric=level,
                        value=float(pcor[np.isfinite(pcor)].mean()),
                    ))
            print(f"[EVAL] {fold} done ({len(spots)} spots, {len(pools)} units)", flush=True)
    finally:
        engine.close()
        if gpu is not None:
            gpu.close()

    per_unit_df = pd.DataFrame(rows)

    ref_table_path = eval_contract_dir / "paper_reference_metrics.tsv"
    paper_ref = {}
    if ref_table_path.exists():
        ref_df = pd.read_csv(ref_table_path, sep="\t")
        paper_ref = dict(zip(ref_df["metric"].astype(str), ref_df["score"].astype(float)))

    summary_rows = []
    for dom, key, label, direction in METRIC_ORDER:
        sub = per_unit_df[(per_unit_df["domain"] == dom) & (per_unit_df["metric"] == key)]
        if sub.empty:
            continue
        group_means = sub.groupby("group")["value"].mean()
        val = float(group_means.mean())
        ref_val = paper_ref.get(key, float("nan"))
        summary_rows.append(dict(
            domain=dom,
            metric_key=key,
            metric_label=label,
            direction=direction,
            n_groups=int(len(group_means)),
            score=val,
            paper_ref=ref_val,
            abs_diff=abs(val - ref_val) if np.isfinite(ref_val) else float("nan"),
        ))
    summary_df = pd.DataFrame(summary_rows)
    return per_unit_df, summary_df
