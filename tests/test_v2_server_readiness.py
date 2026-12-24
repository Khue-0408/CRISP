"""Server-readiness gates added before the first GPU run (docs/CODE_AUDIT_v2.md).

Covers the defects that unit tests on CPU could not see before: float16
saturation under CUDA autocast, checkpoint selection of warm-up epochs, disk
growth from candidate checkpoints, the completion marker, the teacher-training
protocol path, generated-config wiring, split preparation and asset checks.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from crisp.engine.trainer import Trainer
from crisp.modules.losses import amortization_gap_diagnostics, crisp_task_loss
from crisp.modules.solver import solve_alpha_star
from crisp.modules.teacher_posterior import aggregate_teacher_posterior
from crisp.protocol import validate_current_training_protocol

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "v2"))
sys.path.insert(0, str(REPO / "tools" / "data"))
sys.path.insert(0, str(REPO / "tools" / "assets"))


# --------------------------------------------------------------- float16 safety
def test_task_loss_keeps_gradient_for_saturated_logits() -> None:
    """In float16 sigmoid(12) == 1.0 exactly; the clamp path then gives an
    infinite loss (before the float32 cast) or a zero gradient (after it). The
    logit-space path penalizes over-confidence with gradient sigma(s) - t."""
    z16 = torch.full((1, 1, 4, 4), 12.0, dtype=torch.float16)
    assert torch.sigmoid(z16).max().item() == 1.0  # the failure mode
    t = torch.full((1, 1, 4, 4), 1 - 1e-3)
    wb = torch.zeros(1, 1, 4, 4)
    y = torch.ones(1, 1, 4, 4)
    alpha = torch.ones(1, 1, 4, 4)
    s = z16.float().requires_grad_(True)
    loss = crisp_task_loss(torch.sigmoid(s), t, wb, alpha, y, 1.0, 0.25, 0.0, scaled_logits=s)
    assert torch.isfinite(loss["task_loss"])
    loss["task_loss"].backward()
    assert (s.grad > 0).all()  # pushes the over-confident logit down toward logit(t)


def test_logit_space_bce_matches_probability_bce_and_has_appendix_b_gradient() -> None:
    torch.manual_seed(0)
    z = torch.randn(2, 1, 8, 8) * 3
    alpha = torch.rand_like(z) * 1.25 + 0.5
    s = (alpha * z).requires_grad_(True)
    t = torch.rand_like(z).clamp(1e-3, 1 - 1e-3)
    wb = torch.zeros_like(z)
    y = (torch.rand_like(z) > 0.5).float()
    ref = crisp_task_loss(torch.sigmoid(s.detach()), t, wb, alpha, y, 1.0, 0.0, 0.0)
    got = crisp_task_loss(torch.sigmoid(s), t, wb, alpha, y, 1.0, 0.0, 0.0, scaled_logits=s)
    assert got["weighted_bce"].item() == pytest.approx(ref["weighted_bce"].item(), rel=1e-5)
    got["weighted_bce"].backward()
    expected = (torch.sigmoid(s.detach()) - t) / s.numel()
    assert torch.allclose(s.grad, expected, atol=1e-7)


def test_teacher_aggregation_is_finite_for_float16_saturated_teachers() -> None:
    p1 = torch.tensor([1.0, 0.3, 0.0], dtype=torch.float16).reshape(1, 1, 1, 3)
    p2 = torch.tensor([0.9, 0.5, 0.0], dtype=torch.float16).reshape(1, 1, 1, 3)
    p_t, _ = aggregate_teacher_posterior([p1, p2], tau=1.0, gamma=1.5, mode="entropy")
    assert p_t.dtype == torch.float32
    assert torch.isfinite(p_t).all()


def test_solver_runs_in_float32_for_float16_logits() -> None:
    z = torch.linspace(-9, 9, 64, dtype=torch.float16).reshape(1, 1, 8, 8)
    t = torch.full((1, 1, 8, 8), 0.7)
    wb = torch.full((1, 1, 8, 8), 0.8)
    a, _ = solve_alpha_star(z, t, wb, lambda_value=1.0, mu_value=0.25, alpha_min=0.5,
                            alpha_max=1.75, zmax=8.0, zeta=0.1, newton_steps=3, bisection_steps=12)
    assert a.dtype == torch.float32
    assert torch.isfinite(a).all()
    assert (a >= 0.5).all() and (a <= 1.75).all()


def test_amortization_gap_is_zero_at_the_optimum_and_masked_by_rho() -> None:
    z = torch.tensor([0.05, 2.0]).reshape(1, 1, 1, 2)
    wb = torch.ones_like(z)
    a_star = torch.tensor([1.0, 1.3]).reshape(1, 1, 1, 2)
    a_hat = torch.tensor([1.7, 1.3]).reshape(1, 1, 1, 2)  # wrong only where |z| < zeta
    gap = amortization_gap_diagnostics(a_hat, a_star, wb, z, zeta=0.1)
    assert gap["gap/rho_weighted_abs"].item() == pytest.approx(0.0)
    assert gap["gap/boundary_abs"].item() == pytest.approx(0.35)


# ----------------------------------------------------------- selection window
def _trainer(tmp_path: Path, epochs: int, min_epoch: int) -> Trainer:
    class Marker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.marker = nn.Parameter(torch.tensor(0.0))

    config = {
        "output_dir": str(tmp_path), "seed": 0,
        "method": {"use_crisp": False, "use_projector": False, "use_teachers": False},
        "training": {"epochs": epochs, "scheduler": "none", "selection_min_epoch": min_epoch},
        "crisp": {},
    }
    return Trainer(model=Marker(), projector=None, teacher_ensemble=None, config=config)


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trainer: Trainer, rows: list[dict]) -> None:
    import crisp.engine.evaluator as evaluator_module

    def fake_epoch(_loader: object, epoch: int) -> dict[str, float]:
        with torch.no_grad():
            trainer.model.marker.fill_(epoch + 1)
        return {"loss": 0.0}

    class FakeEvaluator:
        def __init__(self, model: nn.Module, *_: object) -> None:
            self.model = model

        def evaluate_dataset(self, *_: object, **__: object) -> dict[str, float]:
            return rows[int(self.model.marker.item()) - 1]

    monkeypatch.setattr(trainer, "train_one_epoch", fake_epoch)
    monkeypatch.setattr(evaluator_module, "Evaluator", FakeEvaluator)
    trainer.fit(train_loader=[], val_loader=[{}])


def test_selection_ignores_epochs_before_selection_min_epoch(tmp_path: Path, monkeypatch) -> None:
    rows = [{"boundary_f1": 0.95, "bece": 0.01, "dice": 0.9},   # best, but warm-up
            {"boundary_f1": 0.80, "bece": 0.10, "dice": 0.8},
            {"boundary_f1": 0.81, "bece": 0.20, "dice": 0.8}]
    trainer = _trainer(tmp_path, epochs=3, min_epoch=2)
    _run(tmp_path, monkeypatch, trainer, rows)
    selection = json.loads((tmp_path / "selection.json").read_text())
    assert selection["selected_epoch"] == 3
    assert selection["selection_min_epoch"] == 2
    assert not (tmp_path / "selection_epoch_1.pt").exists()
    complete = json.loads((tmp_path / "run_complete.json").read_text())
    assert complete["selected_epoch"] == 3


def test_dead_selection_candidates_are_pruned(tmp_path: Path, monkeypatch) -> None:
    rows = [{"boundary_f1": 0.80, "bece": 0.01, "dice": 0.9},
            {"boundary_f1": 0.90, "bece": 0.10, "dice": 0.8},
            {"boundary_f1": 0.901, "bece": 0.05, "dice": 0.8}]
    trainer = _trainer(tmp_path, epochs=3, min_epoch=1)
    _run(tmp_path, monkeypatch, trainer, rows)
    assert not (tmp_path / "selection_epoch_1.pt").exists()   # left the window for good
    assert (tmp_path / "best.pt").exists()
    assert not list(tmp_path.glob("selection_epoch_*.pt"))    # best.pt is the copy that stays
    assert json.loads((tmp_path / "selection.json").read_text())["selected_epoch"] == 3
    assert sorted(p.name for p in tmp_path.glob("*.pt")) == ["best.pt", "final.pt"]


# -------------------------------------------------------------------- protocol
def _protocol_cfg(tmp_path: Path, model: str, **extra) -> dict:
    for name in ("train.txt", "val.txt", "init.pth"):
        (tmp_path / name).write_text("x\n")
    cfg = {
        "protocol_profile": "current_crisp",
        "model": {"name": model},
        "source_data": {"source_split": {"mode": "manifest", "count_profile": "current_crisp",
                                         "train_manifest": str(tmp_path / "train.txt"),
                                         "val_manifest": str(tmp_path / "val.txt")}},
        "method": {"use_crisp": False, "use_teachers": False, "use_projector": False},
    }
    cfg.update(extra)
    return cfg


def test_pranet_training_requires_imagenet_backbone_init(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="backbone_init"):
        validate_current_training_protocol(_protocol_cfg(tmp_path, "pranet"))
    validate_current_training_protocol(_protocol_cfg(
        tmp_path, "pranet", backbone_init={"checkpoint": str(tmp_path / "init.pth")}))


def test_teacher_models_train_only_through_teacher_training(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="source-only teacher"):
        validate_current_training_protocol(_protocol_cfg(tmp_path, "polyp_pvt"))
    validate_current_training_protocol(_protocol_cfg(
        tmp_path, "polyp_pvt", teacher_training={"native_loss": "polyp_pvt_structure"},
        backbone_init={"checkpoint": str(tmp_path / "init.pth")}))
    with pytest.raises(ValueError, match="backbone_init"):
        validate_current_training_protocol(_protocol_cfg(
            tmp_path, "uacanet", teacher_training={"native_loss": "uacanet_bce_iou"}))


def test_uacanet_native_loss_matches_vendored_baseline() -> None:
    from crisp.models.baseline_imports import BASELINE_ROOT, isolated_baseline_import
    from crisp.modules.teacher_native_losses import uacanet_bce_iou_loss

    with isolated_baseline_import(BASELINE_ROOT / "UACANet"):
        from importlib import import_module
        reference = import_module("lib.optim.losses").bce_iou_loss
    torch.manual_seed(0)
    pred = torch.randn(2, 1, 40, 40)
    mask = (torch.rand(2, 1, 40, 40) > 0.6).float()
    assert uacanet_bce_iou_loss(pred, mask).item() == pytest.approx(reference(pred, mask).item(), rel=1e-6)


# ------------------------------------------------------------ generated configs
def _v2_configs() -> dict[str, dict]:
    root = REPO / "configs" / "experiment" / "v2"
    return {p.stem: yaml.safe_load(p.read_text()) for p in root.glob("v2_*.yaml")}


def test_every_v2_config_carries_membership_selection_window_and_init() -> None:
    configs = _v2_configs()
    assert "v2_E04_unetpp" in configs, "Tables 5-6 report task-only scaling for U-Net++"
    for name, cfg in configs.items():
        split = cfg["source_data"]["source_split"]
        assert split["train_manifest"].endswith("/source_train.txt"), name
        assert split["val_manifest"].endswith("/source_val.txt"), name
        assert set(split["datasets"]) == {"Kvasir-SEG", "CVC-ClinicDB"}, name
        assert set(cfg["eval"]["membership_manifests"]) == {
            "Kvasir-SEG", "CVC-ClinicDB", "CVC-300", "CVC-ColonDB", "ETIS"}, name
        expected = 1 if name in {"v2_T01_uacanet", "v2_T02_polyp_pvt"} else 36
        assert cfg["training"]["selection_min_epoch"] == expected, name
        model = next(d["/model"] for d in cfg["defaults"] if isinstance(d, dict) and "/model" in d)
        if model in {"pranet", "uacanet"}:
            assert cfg["backbone_init"]["module"] == "model.resnet", name
            assert cfg["backbone_init"]["required"] is True, name


def test_teacher_configs_use_native_recipes() -> None:
    configs = _v2_configs()
    t01, t02 = configs["v2_T01_uacanet"], configs["v2_T02_polyp_pvt"]
    assert t01["teacher_training"]["native_loss"] == "uacanet_bce_iou"
    assert (t01["training"]["optimizer"], t01["training"]["total_epochs"], t01["training"]["batch_size"]) == ("adam", 240, 16)
    assert t01["training"]["grad_accum_steps"] == 2
    assert t02["teacher_training"]["native_loss"] == "polyp_pvt_structure"
    assert (t02["training"]["total_epochs"], t02["training"]["batch_size"]) == (100, 16)


# ----------------------------------------------------------- split preparation
def _fake_png(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload.encode())


def _fake_pranet_layout(root: Path) -> None:
    raw = root / "raw"
    held_out = set(random.Random(1).sample(range(1, 613), 62))     # as in the PraNet partition
    for i in sorted(set(range(1, 613)) - held_out):
        for sub in ("image", "mask"):
            _fake_png(raw / "TrainDataset" / sub / f"{i}.png", f"clinic-{sub}-{i}")
    for i in range(900):
        for sub in ("image", "mask"):
            _fake_png(raw / "TrainDataset" / sub / f"cju{i:05d}a.png", f"kvasir-{sub}-{i}")
    tests = {"Kvasir": 100, "CVC-ClinicDB": 62, "CVC-300": 60, "CVC-ColonDB": 380, "ETIS-LaribPolypDB": 196}
    for folder, n in tests.items():
        for i in range(n):
            stem = str(sorted(held_out)[i]) if folder == "CVC-ClinicDB" else f"{folder}-{i}"
            for sub in ("images", "masks"):
                _fake_png(raw / "TestDataset" / folder / sub / f"{stem}.png", f"{folder}-{sub}-{i}")


def test_prepare_polyp_data_writes_reproducible_disjoint_manifests(tmp_path: Path) -> None:
    import prepare_polyp_data as prep

    from crisp.data.source_manifest import read_source_manifest, validate_current_source_count_profile

    data, splits = tmp_path / "data", tmp_path / "splits"
    _fake_pranet_layout(data)
    assert prep.main(["--data-root", str(data), "--split-dir", str(splits)]) == 0
    first = {p.name: p.read_bytes() for p in splits.glob("*.txt")}
    assert prep.main(["--data-root", str(data), "--split-dir", str(splits)]) == 0  # idempotent
    assert first == {p.name: p.read_bytes() for p in splits.glob("*.txt")}
    train = read_source_manifest(splits / "source_train.txt")
    val = read_source_manifest(splits / "source_val.txt")
    pool = [f"Kvasir-SEG/{p.stem}" for p in (data / "source" / "Kvasir-SEG" / "images").iterdir()]
    pool += [f"CVC-ClinicDB/{p.stem}" for p in (data / "source" / "CVC-ClinicDB" / "images").iterdir()]
    counts = validate_current_source_count_profile(pool, train.ids, val.ids)
    assert counts["val"] == {"Kvasir-SEG": 90, "CVC-ClinicDB": 55}
    record = json.loads((splits / "SPLITS.json").read_text())
    assert record["sha256"]["source_train.txt"] == train.sha256
    from crisp.data.clinicdb_sequences import sequence_group
    videos = [{sequence_group(*i.split("/")) for i in ids if i.startswith("CVC-ClinicDB")}
              for ids in (train.ids, val.ids)]
    assert not videos[0] & videos[1]                 # no video on both sides
    assert len(videos[1]) == len(record["clinicdb"]["validation_sequences"]) >= 3
    assert record["clinicdb"]["seen_test_frames_from_training_sequences"] > 0   # reported, not hidden


def test_prepare_polyp_data_rejects_test_images_identical_to_source(tmp_path: Path) -> None:
    import prepare_polyp_data as prep

    data = tmp_path / "data"
    _fake_pranet_layout(data)
    leak = data / "raw" / "TestDataset" / "CVC-300" / "images" / "CVC-300-0.png"
    leak.write_bytes(b"kvasir-image-3")
    with pytest.raises(SystemExit, match="byte-identical"):
        prep.main(["--data-root", str(data), "--split-dir", str(tmp_path / "s")])


# ---------------------------------------------------------------- asset checks
def test_fetch_assets_rejects_digest_mismatch_and_offline_download(tmp_path: Path) -> None:
    import fetch_assets as fa

    asset_root, data_root = tmp_path / "a", tmp_path / "d"
    (asset_root / "w").mkdir(parents=True)
    (asset_root / "w" / "x.pth").write_bytes(b"abc")
    entry = {"group": "backbones", "dest": "w/x.pth", "sources": [], "sha256": "0" * 64}
    with pytest.raises(fa.AssetError, match="sha256"):
        fa.fetch("x", entry, asset_root, data_root, {}, offline=True)
    good = dict(entry, sha256=fa.sha256_of(asset_root / "w" / "x.pth"))
    record = fa.fetch("x", good, asset_root, data_root, {}, offline=True)
    assert record["status"] == "present"
    with pytest.raises(fa.AssetError, match="file changed"):
        fa.fetch("x", {**entry, "sha256": None}, asset_root, data_root, {"x": {"sha256": "1" * 64}}, offline=True)
    with pytest.raises(fa.AssetError, match="forbids downloading"):
        fa.fetch("y", {**entry, "dest": "w/missing.pth"}, asset_root, data_root, {}, offline=True)


def test_registry_pins_backbone_digests() -> None:
    registry = yaml.safe_load((REPO / "tools" / "assets" / "registry.yaml").read_text())
    assert registry["assets"]["pvt_v2_b2"]["sha256"].startswith("80711cd1")
    assert registry["assets"]["res2net50_v1b_26w_4s"]["sha256_prefix"] == "3cf99910"



def test_crisp_step_is_finite_when_the_host_emits_float16(tmp_path: Path) -> None:
    """CRISP step whose host logits and teacher outputs are float16 and saturated,
    as under CUDA autocast. Before the fix the entropy weights were 0*log(0) and
    t* was NaN at every pixel; the task loss was inf at every confident pixel."""
    from crisp.models.base import SegmentationOutput
    from crisp.models.projector_head import CRISPProjectorHead
    from crisp.tests_support.toy_data import make_toy_batch

    class HalfHost(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.head = nn.Conv2d(4, 1, 1)

        def forward(self, x: torch.Tensor) -> SegmentationOutput:
            f = self.conv(x)
            logits = 30.0 * torch.tanh(self.head(f))  # saturated
            return SegmentationOutput(logits=logits.half(),
                                      features=torch.nn.functional.avg_pool2d(f, 4).half())

    class HalfTeachers(nn.Module):
        def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
            b, _, h, w = x.shape
            one = torch.ones(b, 1, h, w, dtype=torch.float16)
            return [one, one * 0.0 + torch.rand(b, 1, h, w).half()]

    config = {
        "output_dir": str(tmp_path), "seed": 0,
        "method": {"use_crisp": True, "use_projector": True, "use_teachers": True,
                   "use_amortization_loss": True, "target_mode": "boundary_posterior"},
        "training": {"epochs": 1, "scheduler": "none"},
        "crisp": {"warmup": {"enabled": False}, "teacher": {"aggregation": "entropy"}},
    }

    class HalfProjector(CRISPProjectorHead):
        def forward(self, features, logits):  # type: ignore[override]
            return super().forward(features.float(), logits.float()).half()

    trainer = Trainer(HalfHost(), HalfProjector(feature_channels=4), HalfTeachers(), config)
    out = trainer.train_one_step(make_toy_batch(batch_size=2, image_size=32), epoch=50, step=0)
    assert torch.isfinite(out.loss), out.logs
    assert all(v == v for v in out.logs.values()), out.logs  # no NaN in any log
    assert "solver/gap/rho_weighted_abs" in out.logs


# ---------------------------------------------------- results pipeline, second audit
def _long_rows(arms: dict[str, tuple[str, ...]], seeds=(2026, 2027, 2028)) -> list[dict]:
    return [{"experiment": exp, "host": "pranet", "seed": seed, "dataset": ds, "mode": mode,
             "metric": "dice", "value": 0.5 + 0.01 * (seed - 2026) + 0.001 * i}
            for i, (exp, modes) in enumerate(arms.items()) for mode in modes
            for seed in seeds for ds in ("cvc300", "colondb", "etis")]


def test_arms_without_projector_fill_their_own_table_cells() -> None:
    import make_tables as mt

    groups = mt.build_groups(_long_rows({
        "v2_E00_pranet": ("projector_off",),
        "v2_E06_pranet": ("projector_on", "projector_off")}), {})
    ids = {exp for exp, *_ in groups}
    assert ids == {"E00", "E06", "E06off"}
    assert any("pair.E06-E00.pranet.unseen.dice" in line for line in mt.render(groups, [("E06", "E00")]))


def test_sweep_centres_reuse_the_reference_arm_and_are_not_submitted_twice() -> None:
    import make_tables as mt

    matrix = yaml.safe_load((REPO / "experiments" / "matrix.yaml").read_text())
    groups = mt.build_groups(_long_rows({"v2_E06_pranet": ("projector_on",)},
                                        seeds=(2026, 2027, 2028, 2029)), {})
    mt.add_sweep_centres(groups, matrix)
    assert set(groups[("SBETA-0p35", "pranet", "unseen", "dice")]) == {2026, 2027, 2028}
    configs = _v2_configs()
    # pilot arms additionally store probability maps: an evaluation output, not training
    ignore = {"experiment_name", "matrix_id", "eval.save_probabilities"}

    def flat(node: dict, prefix: str = "") -> dict:
        out: dict = {}
        for k, v in node.items():
            out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {prefix + k: str(v)})
        return out

    default = yaml.safe_load((REPO / "configs" / "crisp" / "default.yaml").read_text())
    for exp in matrix["experiments"]:
        if not exp.get("centre"):
            continue
        name = f"v2_{exp['id'].replace('-', '')}_pranet_{exp['centre']['value']}"
        a, b = flat(configs[name]), flat(configs[f"v2_{exp['centre']['same_as']}_pranet"])
        base = {f"crisp.{k}": v for k, v in flat(default).items()}
        base["crisp.geometry_target.tau_g"] = "2.0"
        for key in (set(a) | set(b)) - ignore:
            assert float(a.get(key, base.get(key))) == float(b.get(key, base.get(key))) \
                if a.get(key) != b.get(key) else True, (name, key)


def test_probability_storage_keeps_the_confident_tail() -> None:
    import numpy as np
    from regime_metrics import pooled_scores

    from crisp.scripts.evaluate import probability_to_float16_logit

    p = np.array([0.9998, 0.99995, 0.0002, 0.5, 0.7], dtype=np.float32)
    y = np.zeros(5)                      # the first two are confident errors
    restored = 1 / (1 + np.exp(-probability_to_float16_logit(p).astype(np.float32)))
    exact = pooled_scores(p, y)["nll"]
    assert pooled_scores(restored, y)["nll"] == pytest.approx(exact, rel=2e-3)
    assert pooled_scores(p.astype(np.float16), y)["nll"] > 1.2 * exact   # the former format


def test_asset_verify_is_read_only_and_reports_missing_assets(tmp_path: Path, monkeypatch) -> None:
    import fetch_assets as fa

    monkeypatch.setenv("CRISP_ASSET_ROOT", str(tmp_path / "a"))
    monkeypatch.setenv("CRISP_DATA_ROOT", str(tmp_path / "d"))
    assert fa.main(["--verify"]) == 1
    assert not (tmp_path / "a" / "assets.lock.json").exists()


def test_teacher_runs_can_be_evaluated_under_their_config_name() -> None:
    for name, cfg in _v2_configs().items():
        assert cfg["experiment_name"] == name


def test_lambda_zero_arm_loads_no_teacher() -> None:
    for host in ("unet", "pranet"):
        cfg = _v2_configs()[f"v2_E09_{host}"]
        assert cfg["method"]["use_teachers"] is False
        assert cfg["method"]["target_mode"] == "boundary_hard"


def test_unfinished_runs_are_not_collected(tmp_path: Path, monkeypatch) -> None:
    import collect_results as cr

    for seed, done in ((2026, True), (2027, False)):
        run = tmp_path / "ck" / "v2_T01_uacanet" / f"seed_{seed}"
        run.mkdir(parents=True)
        (run / "selection.json").write_text(json.dumps(
            {"val_boundary_f1": 0.9, "val_bece": 0.1, "val_dice": 0.9, "selected_epoch": 40}))
        (run / "train_log.jsonl").write_text("")
        if done:
            (run / "run_complete.json").write_text("{}")
    (tmp_path / "m").mkdir()
    out = tmp_path / "long.csv"
    monkeypatch.setattr(sys, "argv", ["x", "--metrics-root", str(tmp_path / "m"),
                                      "--checkpoints-root", str(tmp_path / "ck"), "--out", str(out)])
    cr.main()
    text = out.read_text()
    assert "uacanet,2026" in text and "2027" not in text


# --------------------------------------------------- resume, accumulation, tools
class _TinyHost(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv, self.head = nn.Conv2d(3, 4, 3, padding=1), nn.Conv2d(4, 1, 1)
        self.drop = nn.Dropout2d(0.3)                # consumes RNG

    def forward(self, x: torch.Tensor):
        from crisp.models.base import SegmentationOutput
        f = self.drop(torch.tanh(self.conv(x)))
        return SegmentationOutput(logits=self.head(f), features=torch.nn.functional.avg_pool2d(f, 4))


def _fit(out: Path, epochs_to_run: int | None = None, resume: bool = False) -> dict:
    """Train 4 epochs with CRISP; optionally die after ``epochs_to_run`` epochs."""
    from torch.utils.data import DataLoader

    from crisp.engine.checkpointing import load_checkpoint
    from crisp.models.projector_head import CRISPProjectorHead
    from crisp.tests_support.toy_data import make_toy_batch

    batch = make_toy_batch(batch_size=6, image_size=32)
    data = [{"image": batch["image"][i], "mask": batch["mask"][i]} for i in range(6)]
    config = {"output_dir": str(out), "seed": 7,
              "method": {"use_crisp": True, "use_projector": True, "use_teachers": False,
                         "use_amortization_loss": True, "target_mode": "geometry_posterior"},
              "training": {"total_epochs": 4, "scheduler": "cosine", "selection_min_epoch": 2,
                           "phases": {"baseline_warmup": 1, "crisp_full": 2, "finetune": 1,
                                      "phase2_ramp_epochs": 1}},
              "crisp": {"teacher": {"strict": False}}}
    torch.manual_seed(0)
    trainer = Trainer(_TinyHost(), CRISPProjectorHead(4), None, config)
    if epochs_to_run is not None:
        original = trainer.train_one_epoch

        def dying(loader, epoch):
            if epoch == epochs_to_run:
                raise KeyboardInterrupt
            return original(loader, epoch)
        trainer.train_one_epoch = dying
    state = load_checkpoint(out / "last.pt") if resume else None
    trainer.fit(DataLoader(data, batch_size=2, shuffle=True), DataLoader(data, batch_size=6), resume_state=state)
    return load_checkpoint(out / "final.pt")


def test_resumed_run_equals_the_uninterrupted_run(tmp_path: Path) -> None:
    whole = _fit(tmp_path / "a")
    with pytest.raises(KeyboardInterrupt):
        _fit(tmp_path / "b", epochs_to_run=2)
    from crisp.engine.checkpointing import load_checkpoint
    last = load_checkpoint(tmp_path / "b" / "last.pt")
    assert all(last[k] is not None for k in ("optimizer_state_dict", "scheduler_state_dict", "grad_scaler_state_dict"))
    assert not (tmp_path / "b" / "run_complete.json").exists()
    resumed = _fit(tmp_path / "b", resume=True)
    for part in ("model_state_dict", "projector_state_dict"):
        for key, value in whole[part].items():
            assert torch.equal(value, resumed[part][key]), key
    assert (tmp_path / "a" / "selection.json").read_text() == (tmp_path / "b" / "selection.json").read_text()

    def rows(run: str) -> list[dict]:
        out = [json.loads(line) for line in (tmp_path / run / "train_log.jsonl").read_text().splitlines()]
        return [{k: v for k, v in r.items() if k != "epoch_seconds"} for r in out]
    assert rows("a") == rows("b")
    assert not (tmp_path / "b" / "last.pt").exists()                 # removed on completion
    assert "optimizer_state_dict" not in resumed                     # weights only


def test_gradient_accumulation_equals_the_large_batch() -> None:
    from crisp.models.base import SegmentationOutput

    class Linear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor([0.3, -0.2, 0.5]).reshape(1, 3, 1, 1))

        def forward(self, x):
            z = (x * self.w).sum(1, keepdim=True)
            return SegmentationOutput(logits=z, features=x)

    torch.manual_seed(0)
    x, y = torch.randn(4, 3, 8, 8), (torch.rand(4, 1, 8, 8) > 0.5).float()

    def run(batches: list, accum: int) -> torch.Tensor:
        cfg = {"seed": 0, "method": {"use_crisp": False, "use_projector": False, "use_teachers": False},
               "training": {"epochs": 1, "scheduler": "none", "grad_accum_steps": accum,
                            "gradient_clip_norm": 0.0}, "crisp": {}}
        trainer = Trainer(Linear(), None, None, cfg)
        trainer._optimizer, trainer._scheduler = torch.optim.SGD(trainer.model.parameters(), lr=0.1), None
        trainer.train_one_epoch(batches, 0)
        return trainer.model.w.detach()

    small = [{"image": x[:2], "mask": y[:2]}, {"image": x[2:], "mask": y[2:]}]
    # Dice is a per-image mean, BCE a pixel mean: both average over micro-batches.
    assert torch.allclose(run(small, 2), run([{"image": x, "mask": y}], 1), atol=1e-6)
    trailing = small + [{"image": x[:2] * 9, "mask": y[:2]}]          # incomplete group is dropped
    assert torch.equal(run(trailing, 2), run(small, 2))


def test_every_teacher_arm_uses_source_only_teachers_except_the_public_reference() -> None:
    for name, cfg in _v2_configs().items():
        if not (cfg.get("method") or {}).get("use_teachers"):
            continue
        pool = next(d["/teacher_pool"] for d in cfg["defaults"] if isinstance(d, dict) and "/teacher_pool" in d)
        expected = {"v2_E10_pranet": "crisp_public", "v2_E12_unet": "crisp_m3_source_only",
                    "v2_E13_unet": "crisp_m3_source_only"}.get(name, "crisp_source_only")
        assert pool == expected, name


def test_submitter_reads_teacher_dependencies_from_the_configs(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO / "experiments" / "slurm"))
    import submit_matrix as sm

    assert sm.resolve_dependencies("v2_E07_pranet", {}, "") == ([], [])
    assert sm.resolve_dependencies("v2_E06_pranet", {}, str(tmp_path)) == ([], ["T01", "T02"])
    assert sm.resolve_dependencies("v2_E12_unet", {"T01": ["1"], "T02": ["2"], "T03": ["3"]}, "")[0] == ["1", "2", "3"]
    done = tmp_path / "checkpoints" / "v2_T01_uacanet" / "seed_2026"
    done.mkdir(parents=True)
    (done / "run_complete.json").write_text("{}")
    assert sm.resolve_dependencies("v2_E06_pranet", {"T02": ["9"]}, str(tmp_path)) == (["9"], [])


def _sweep_outputs(root: Path, better: str | None) -> None:
    matrix = yaml.safe_load((REPO / "experiments" / "matrix.yaml").read_text())
    names = {"v2_E00_pranet", "v2_E03_pranet", "v2_E06_pranet", "v2_E07_pranet"}
    names |= {p.stem for p in (REPO / "configs/experiment/v2").glob("v2_S*.yaml")}
    for name in names:
        for seed in matrix["seeds_pilot"]:
            run = root / "checkpoints" / name / f"seed_{seed}"
            run.mkdir(parents=True)
            (run / "run_complete.json").write_text("{}")
            (run / "selection.json").write_text(json.dumps({
                "val_boundary_f1": 0.9, "val_dice": 0.9, "val_bece": 0.02 if name == better else 0.05}))
        (root / "metrics" / name).mkdir(parents=True)


@pytest.mark.parametrize("better,expected", [(None, {}), ("v2_SBETA_pranet_1p0", {"crisp.projection.beta": 1.0})])
def test_sweep_selection_uses_source_validation_and_protects_locked_runs(
    tmp_path: Path, monkeypatch, better, expected) -> None:
    import select_hyperparameters as sh

    _sweep_outputs(tmp_path, better)
    monkeypatch.setattr(sh.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["x", "--checkpoints-root", str(tmp_path / "checkpoints"), "--metrics-root",
                                      str(tmp_path / "metrics"), "--selected", str(tmp_path / "sel.yaml"), "--apply"])
    assert sh.main() == 0
    assert yaml.safe_load((tmp_path / "sel.yaml").read_text())["overrides"] == expected
    moved = bool(expected)
    assert (tmp_path / "checkpoints" / "v2_LOCKED_pranet_E06").exists() is moved
    assert (tmp_path / "checkpoints" / "v2_E06_pranet").exists() is not moved
    assert (tmp_path / "superseded" / "checkpoints" / "v2_E03_pranet").exists() is moved
    assert (tmp_path / "checkpoints" / "v2_E00_pranet").exists()     # baseline is unaffected


def test_run_state_distinguishes_resume_restart_and_stale(tmp_path: Path) -> None:
    import run_state as rs
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    run = tmp_path / "seed_2026"
    assert rs.state_of(run, "v2_E07_pranet", 2026) == "new"
    run.mkdir()
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        cfg = compose(config_name="experiment/v2/v2_E07_pranet", overrides=["seed=2026"])
    record = {k: OmegaConf.to_container(cfg[k], resolve=True) for k in rs.SECTIONS if k in cfg}
    (run / "resolved_config.yaml").write_text(yaml.safe_dump({**record, "seed": 2026}))
    assert rs.state_of(run, "v2_E07_pranet", 2026) == "restart"
    (run / "last.pt").write_bytes(b"x")
    assert rs.state_of(run, "v2_E07_pranet", 2026) == "resume"
    assert rs.state_of(run, "v2_E08_pranet", 2026) == "stale"        # another arm's directory
    (run / "best.pt").write_bytes(b"x")
    (run / "run_complete.json").write_text("{}")
    assert rs.state_of(run, "v2_E07_pranet", 2026) == "complete"


def test_monitor_reports_progress_and_stalled_runs(tmp_path: Path) -> None:
    import os

    import monitor

    for name, age in (("v2_A", 0), ("v2_B", 7200)):
        run = tmp_path / "checkpoints" / name / "seed_2026"
        run.mkdir(parents=True)
        (run / "resolved_config.yaml").write_text("training:\n  total_epochs: 120\n")
        (run / "train_log.jsonl").write_text(
            json.dumps({"epoch": 30.0, "split": "train", "epoch_seconds": 60.0, "loss": 0.5}) + "\n"
            + json.dumps({"epoch": 30.0, "split": "val", "boundary_f1": 0.8, "bece": 0.1}) + "\n{partial")
        stamp = (run / "train_log.jsonl").stat().st_mtime - age
        os.utime(run / "train_log.jsonl", (stamp, stamp))
    text = monitor.render(tmp_path, active=False)
    assert "30/120" in text and "running: 1" in text and "STALLED: 1" in text


def test_pinned_pytorch_supports_the_p100() -> None:
    text = (REPO / "requirements.txt").read_text()
    assert "torch==2.7.1" in text and "torchvision==0.22.1" in text
