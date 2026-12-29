import numpy as np
import pandas as pd
import pytest

from nicheoracle.eval.gene_metrics import compute_gene_metrics, effect_metrics, morans_i, spatial_graph, vector_metrics
from nicheoracle.eval.gsea import PrerankedGSEA, compute_nes_metrics
from nicheoracle.eval.spatial_metrics import compute_group_ranks, compute_spatial_concordance


def test_six_formal_gene_metrics_and_moran():
    observed = np.arange(1, 62, dtype=float)
    baseline = np.full_like(observed, 10.5)
    metrics = compute_gene_metrics(observed, observed, baseline)
    assert metrics == pytest.approx(dict(pcc_delta=1, effect_rmse=0, lfc_spearman=1, sign_acc_0_1=1,
                                         top50_jaccard=1, signed_top50_f1=1))
    reversed_effect = compute_gene_metrics(np.array([1, 2, 3]), np.array([3, 2, 1]), np.full(3, 2))
    assert reversed_effect["sign_acc_0_1"] == 0
    assert reversed_effect["signed_top50_f1"] == 0
    assert vector_metrics(observed, observed)["r2"] == pytest.approx(1)
    assert effect_metrics(observed, observed)["cosine"] == pytest.approx(1)
    graph = spatial_graph([[0, 0], [1, 0]], symmetric=True)
    assert morans_i([1, 2], graph) == pytest.approx(-1)


def test_preranked_gsea_exact_running_statistic_and_shared_nulls():
    genes = np.array(["f", "a", "c", "d", "e", "b"])
    sets = dict(first=["a", "f"], last=["d", "e"], middle=["b", "c"])
    effect = np.array([5, 5, 2, -3, -7, 4])
    engine = PrerankedGSEA(sets, genes, permutations=200)
    result = engine.score(effect)
    same = PrerankedGSEA(sets, genes, permutations=200).score(effect)
    for actual, expected in zip(result, same):
        np.testing.assert_array_equal(actual, expected)
    es, nes, positive, negative = result
    assert es.tolist() == pytest.approx([1, -1, -0.5])
    assert nes[0] == pytest.approx(es[0] / positive[0])
    assert nes[1] == pytest.approx(es[1] / negative[0])
    assert np.isnan(engine.score(np.zeros(6))[1]).all()
    metrics = compute_nes_metrics(nes, nes, engine.pathway_names)
    assert metrics == pytest.approx(dict(nes_pcc=1, nes_spearman=1, nes_rmse=0, nes_top50_jaccard=1,
                                         nes_signed_top50_f1=1))


def test_spatial_expression_effect_and_position_level_pathways():
    positions = np.arange(1, 8, dtype=float)
    baseline = np.column_stack([positions * 8, positions ** 2, positions, positions * 2])
    effects = np.column_stack([positions, -positions, positions ** 0.5, -0.5 * positions ** 1.5])
    observed, predicted = baseline + effects, baseline - effects
    scores = compute_spatial_concordance(observed, predicted, baseline)
    assert scores["L4A"] > 0.9
    assert scores["L4B"] == pytest.approx(-1)
    engine = PrerankedGSEA({"path": ["a", "c"]}, ["a", "b", "c", "d"], permutations=200)
    scores = compute_spatial_concordance(observed, observed, baseline, gsea=engine, return_per_slice=True)
    assert scores["L4A"] == pytest.approx(1)
    assert scores["L4B"] == pytest.approx(1)
    assert scores["path_L4A"] == pytest.approx(1)
    assert scores["path_L4B"] == pytest.approx(1)
    assert len(scores["per_slice"]) == 1


def test_group_first_ranking_and_ties():
    scores = pd.DataFrame([(metric, group, method, score) for metric in ("pcc_delta", "effect_rmse")
                           for group, values in (("small", (3, 2, 2)), ("large", (0, 1, 2)))
                           for method, score in zip("abc", values)], columns=["metric", "group", "method", "score"])
    groups, summary = compute_group_ranks(scores)
    assert groups[(groups.metric == "pcc_delta") & (groups.group == "small")]["rank"].tolist() == [1, 2, 2]
    assert groups[(groups.metric == "effect_rmse") & (groups.group == "small")]["rank"].tolist() == [3, 1, 1]
    assert summary.query("metric == 'pcc_delta' and method == 'c'").mean_rank.item() == pytest.approx(1.5)
