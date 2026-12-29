"""Tests for NicheOracle paper checkpoint loading (CleanM_Raw / QSGF flows & model containers)."""

import torch

from nicheoracle import NicheOracle, NicheOracleConfig
from nicheoracle.model.perturbation import GOGuide


def test_load_paper_checkpoint_flows_and_model_containers(tmp_path):
    import numpy as np

    rng = np.random.default_rng(5)
    guide = GOGuide(rng.normal(size=(7, 256)).astype(np.float32), seen=[0, 1, 2, 3])
    cfg = NicheOracleConfig(n_genes=40, n_labels=7, n_types=4, n_center_types=4, comp_dim=15, architecture="qsgf")
    orig = NicheOracle(cfg, guide=guide)

    # 1. Multi-slice `flows` container format (as saved by CleanM_Raw trainers)
    flows_ckpt = tmp_path / "cleanm_raw_multi.pt"
    torch.save(
        dict(
            flows={"M001": orig.flow.state_dict(), "M002": orig.flow.state_dict()},
            decoder={f"net.{k}": v for k, v in orig.decoder.state_dict().items()},
            config={"arm": "G11"},
        ),
        flows_ckpt,
    )
    loaded_m1 = NicheOracle.load_paper_checkpoint(flows_ckpt, slice_id="M001")
    assert loaded_m1.config.architecture == "qsgf"
    assert loaded_m1.config.n_genes == 40
    assert loaded_m1.config.comp_dim == 15
    for k, v in orig.flow.state_dict().items():
        assert torch.equal(loaded_m1.flow.state_dict()[k], v)

    # 2. Single-model container with external decoder file
    model_ckpt = tmp_path / "single_flow.pt"
    dec_ckpt = tmp_path / "decoder.pt"
    torch.save(dict(model=orig.flow.state_dict()), model_ckpt)
    torch.save(dict(state_dict=orig.decoder.state_dict()), dec_ckpt)
    loaded_single = NicheOracle.load_paper_checkpoint(model_ckpt, decoder_path=dec_ckpt)
    assert loaded_single.config.architecture == "qsgf"
    for k, v in orig.decoder.state_dict().items():
        assert torch.equal(loaded_single.decoder.state_dict()[k], v)

    # 3. Legacy +3-padded checkpoint auto-normalizes to bit-exact unified (P, d_GO) / (P, 1) guide
    legacy_sd = orig.flow.state_dict()
    legacy_sd["guide_embedding.features"] = torch.cat([torch.zeros((3, 256)), legacy_sd["guide_embedding.features"]])
    legacy_sd["guide_embedding.seen"] = torch.cat([torch.zeros(3), legacy_sd["guide_embedding.seen"].squeeze(-1)])
    legacy_sd["guide_embedding.residual.weight"] = torch.cat([torch.zeros((3, 32)), legacy_sd["guide_embedding.residual.weight"]])
    legacy_ckpt = tmp_path / "legacy_padded.pt"
    torch.save(dict(flows={"M001": legacy_sd}, decoder=orig.decoder.state_dict()), legacy_ckpt)
    loaded_legacy = NicheOracle.load_paper_checkpoint(legacy_ckpt, slice_id="M001")
    for k, v in orig.flow.state_dict().items():
        assert torch.equal(loaded_legacy.flow.state_dict()[k], v)

    # 4. Direct-concatenation no_gate ablation checkpoint (Fig. 6b wo_gate_best.pt schema)
    nogate_cfg = NicheOracleConfig(
        n_genes=40, n_labels=7, n_types=4, n_center_types=4, comp_dim=15, architecture="no_gate"
    )
    nogate_orig = NicheOracle(nogate_cfg, guide=GOGuide(rng.normal(size=(7, 256)).astype(np.float32), seen=[0, 1, 2]))
    nogate_ckpt = tmp_path / "wo_gate_best.pt"
    torch.save(dict(flows={"SP": nogate_orig.flow.state_dict()}, decoder=nogate_orig.decoder.state_dict()), nogate_ckpt)
    loaded_nogate = NicheOracle.load_paper_checkpoint(nogate_ckpt, slice_id="SP")
    assert loaded_nogate.config.architecture == "no_gate"
    for k, v in nogate_orig.flow.state_dict().items():
        assert torch.equal(loaded_nogate.flow.state_dict()[k], v)
