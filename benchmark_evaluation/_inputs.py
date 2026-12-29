"""Load aligned expression arrays and frozen pathway membership."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from aggregate_ranks import read_tsv


@contextmanager
def gsea_engine(args, genes, names, membership):
    from nicheoracle.eval.gsea import PrerankedGSEA

    sets = {name: genes[list(members)] for name, members in zip(names, membership)}
    engine = PrerankedGSEA(sets, genes, seed=args.seed, permutations=args.permutations,
                           native_path=args.native.resolve())
    try:
        yield engine
    finally:
        engine.close()


def input_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--prediction", action="append", required=True, metavar="[METHOD=]PATH")
    for flag in ("observed", "reference", "genes", "pathway_membership", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--units", "--metadata", dest="metadata", required=True, type=Path)
    parser.add_argument("--native", type=Path, default=Path(__file__).with_name("gsea_native.so"))
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--permutations", type=int, default=1000)
    return parser


def load_inputs(args):
    def matrix(path, field):
        loaded = np.load(path, mmap_mode="r", allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            with loaded as archive:
                if "rows" in archive.files and "row" in metadata[0]:
                    rows = np.array([int(row["row"]) for row in metadata])
                    if not np.array_equal(archive["rows"], rows):
                        raise ValueError(f"Row indices in {path} differ from metadata")
                return archive[field]
        return loaded

    genes = np.asarray(args.genes.read_text(encoding="utf-8").splitlines(), dtype=str)
    if len(genes) != len(set(genes)) or not all(genes):
        raise ValueError("Gene identifiers must be unique and nonempty")
    metadata = read_tsv(args.metadata)
    if not metadata or any(not row.get("sample") for row in metadata):
        raise ValueError("Metadata requires one sample identifier per position")
    if "position" in metadata[0] and len({(row["sample"], row["position"]) for row in metadata}) != len(metadata):
        raise ValueError("Duplicate (sample, position) identifiers")
    reference, observed = matrix(args.reference, "reference"), matrix(args.observed, "observed")
    predicted = {}
    for prediction in args.prediction:
        method, separator, path = prediction.partition("=")
        if not separator:
            path, method = prediction, Path(prediction).stem
        if not method or method in predicted:
            raise ValueError(f"Invalid or duplicate method {method!r}")
        predicted[method] = matrix(path, "prediction")
    shape = (len(metadata), len(genes))
    if any(value.shape != shape for value in (reference, observed, *predicted.values())):
        raise ValueError(f"Every matrix must have shape {shape} in metadata and gene order")
    gene_indices = {gene: index for index, gene in enumerate(genes)}
    pathways = {}
    for row in read_tsv(args.pathway_membership):
        if row["gene"] in gene_indices:
            pathways.setdefault(row["pathway"], set()).add(gene_indices[row["gene"]])
    unique = {}
    for name, members in sorted(pathways.items()):
        if 5 <= len(members) < len(genes):
            unique.setdefault(tuple(sorted(members)), name)
    if not unique:
        raise ValueError("No eligible pathways on the frozen gene axis")
    names = np.asarray(list(unique.values()))
    return genes, metadata, observed, reference, predicted, names, list(unique)
