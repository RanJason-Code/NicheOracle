"""Validate the frozen NicheOracle manuscript tables offline using only the Python standard library."""

import csv
import sys
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reproduction" / "tables"

METRICS = {
    "pcc_delta", "effect_rmse", "lfc_spearman", "sign_acc_0_1", "top50_jaccard",
    "signed_top50_f1", "nes_pcc", "nes_rmse", "nes_spearman", "nes_top50_jaccard",
    "nes_signed_top50_f1", "L4A", "L4B", "path_L4A", "path_L4B",
}
LOWER_IS_BETTER = {"effect_rmse", "nes_rmse"}


def read_tsv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def competition_ranks(scores, *, ascending=False):
    ordered = sorted(scores.items(), key=lambda item: (item[1] if ascending else -item[1], item[0]))
    ranks = {}
    prev_val = None
    prev_rank = 0
    for idx, (method, val) in enumerate(ordered, start=1):
        if prev_val is not None and isclose(val, prev_val, rel_tol=1e-12, abs_tol=1e-15):
            ranks[method] = prev_rank
        else:
            ranks[method] = idx
            prev_val = val
            prev_rank = idx
    return ranks


def check_coverage(rows, scenes):
    combos = {(row["scenario"], row["metric"]) for row in rows}
    require(combos == {(s, m) for s in scenes for m in METRICS}, f"Unexpected coverage: {len(combos)}")
    groups = {}
    for row in rows:
        g = groups.setdefault((row["scenario"], row["metric"]), {})
        method = row["method"]
        require(method not in g, f"Duplicate row for {row['scenario']}/{row['metric']}/{method}")
        g[method] = row
    wins = 0
    for (_, metric), scores in groups.items():
        ranks = competition_ranks(
            {m: float(r["score"]) for m, r in scores.items() if r["score"] != ""},
            ascending=metric in LOWER_IS_BETTER,
        )
        for m, rk in ranks.items():
            require(isclose(float(scores[m]["score_rank"]), float(rk), abs_tol=1e-6), f"Rank mismatch for {metric}/{m}")
        wins += int(ranks.get("NicheOracle") == 1)
    return wins, len(combos)


def verify():
    # 1. Basic benchmark (Figure 2)
    basic_scenes = ("M_basic", "SubQ_full_pool_basic", "PM_basic", "SP_basic")
    basic = read_tsv(TABLES / "Basic_15metrics.tsv")
    wins, total = check_coverage(basic, basic_scenes)
    require(wins == 58 and total == 60, f"Expected 58/60 Basic wins, got {wins}/{total}")

    fig2 = read_tsv(TABLES / "Figure2_rank.tsv")
    require(fig2[0]["method"] == "NicheOracle", "NicheOracle must rank #1 in Figure 2")
    rm_basic = float(fig2[0]["mean_rank"])
    require(isclose(rm_basic, 1.3365897435897436, rel_tol=1e-9), f"Unexpected Figure 2 mean rank: {rm_basic}")
    print(f"Figure 2 (Basic): 4 datasets x 15 metrics = {total}; NicheOracle ranks #1 in {wins}/{total}; Rm = {rm_basic:.6f}")

    # 2. Generalization benchmark (Figure 3 — strictly test-excluded scVI across all 5 scenarios)
    gen_scenes = ("M_unseen_target", "SP_unseen_target", "SubQ_unseen_target", "M_unseen_cell_type", "SubQ_unseen_niche")
    gen = read_tsv(TABLES / "Generalization_15metrics.tsv")
    gwins, gtotal = check_coverage(gen, gen_scenes)
    require(gwins == 71 and gtotal == 75, f"Expected 71/75 Generalization summary wins, got {gwins}/{gtotal}")

    fig3 = read_tsv(TABLES / "Figure3_rank.tsv")
    expected_panels = {
        "Unseen targets (M, SP, SubQ)": 1.1839094650205761,
        "Unseen cell types (M003)": 1.6965517241379309,
        "Unseen niches (SubQ)": 1.8466666666666667,
    }
    print(f"Figure 3 (Generalization, strict scVI): 5 scenarios x 15 metrics = {gtotal}; NicheOracle summary #1 in {gwins}/{gtotal}")
    for panel, expected_rm in expected_panels.items():
        panel_rows = [r for r in fig3 if r["panel"] == panel]
        require(panel_rows and panel_rows[0]["method"] == "NicheOracle", f"NicheOracle must lead {panel}")
        rm = float(panel_rows[0]["mean_rank"])
        require(isclose(rm, expected_rm, rel_tol=1e-9), f"Unexpected {panel} mean rank: {rm}")
        print(f"  {panel}: Rm = {rm:.6f} (#1/{len(panel_rows)})")

    # 3. All 9 scenarios ranked #1
    sr = read_tsv(TABLES / "scenario_ranks.tsv")
    leaders = {r["scenario"]: r["method"] for r in sr if int(float(r["rank"])) == 1}
    require(len(leaders) == 9 and all(m == "NicheOracle" for m in leaders.values()), f"Expected NicheOracle #1 in 9/9 scenarios, got {leaders}")
    print("Scenario summary: NicheOracle ranks #1 in 9/9 benchmark scenarios.")

    # 4. Figure 6 QSGF component ablation
    abl_ranks = read_tsv(TABLES / "QSGF_ablation_mean_ranks_M_SP.tsv")
    first_col = next(iter(abl_ranks[0].keys()))
    require(abl_ranks[0][first_col] == "NicheOracle", "Full NicheOracle must lead Figure 6 component ablation")
    print(f"Figure 6 (QSGF ablation): full NicheOracle mean rank = {float(abl_ranks[0]['Mean']):.4f} (vs {float(abl_ranks[-1]['Mean']):.4f} w/o spatial)")


if __name__ == "__main__":
    try:
        verify()
    except ValueError as error:
        sys.exit(f"Verification failed: {error}")
