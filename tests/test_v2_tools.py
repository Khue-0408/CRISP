"""Tests for the v2 experiment tooling (statistics, regimes, configs, tables).
Fixtures here are synthetic and exist only to test code paths."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "v2"))

import regime_metrics  # noqa: E402
import stats  # noqa: E402


def test_paired_seed_summary_matches_hand_computation():
    a = {2026: 0.72, 2027: 0.70, 2028: 0.74, 2029: 0.71, 2030: 0.73}
    b = {2026: 0.70, 2027: 0.69, 2028: 0.71, 2029: 0.70, 2030: 0.72}
    s = stats.paired_seed_summary(a, b)
    d = np.array([0.02, 0.01, 0.03, 0.01, 0.01])
    assert s["n_seeds"] == 5
    assert s["mean"] == pytest.approx(d.mean())
    assert s["sd"] == pytest.approx(d.std(ddof=1))
    half = 2.7764451051977987 * d.std(ddof=1) / np.sqrt(5)
    assert s["ci_lo"] == pytest.approx(d.mean() - half, rel=1e-6)
    assert s["min_attainable_sign_p"] == pytest.approx(0.0625)
    assert s["sign_test_p"] >= 0.0625


def test_pairing_beats_marginal_variance_when_seed_effects_are_shared():
    rng = np.random.default_rng(0)
    seed_effect = rng.normal(0, 0.02, 5)
    a = {s: 0.70 + e + 0.005 for s, e in zip(range(5), seed_effect)}
    b = {s: 0.70 + e for s, e in zip(range(5), seed_effect)}
    s = stats.paired_seed_summary(a, b)
    assert s["sd"] < 1e-12 and s["mean"] == pytest.approx(0.005)


def test_regimes_partition_every_pixel():
    m = np.zeros((2, 96, 96), dtype=np.uint8)
    m[:, 30:70, 30:70] = 1
    r = regime_metrics.regime_masks(m)
    total = sum(v.astype(int) for v in r.values())
    assert (total == 1).all()
    frac = r["boundary"].reshape(2, -1).mean(1)
    assert np.allclose(frac, 0.2, atol=1e-3)


def test_pooled_ece_zero_for_perfect_confident_predictions_and_nll_brier_bounds():
    y = np.array([0, 1, 1, 0], dtype=np.uint8)
    s = regime_metrics.pooled_scores(y.astype(float), y)
    assert s["ece"] == pytest.approx(0.0, abs=1e-5)
    assert s["brier"] == pytest.approx(0.0, abs=1e-9)
    s2 = regime_metrics.pooled_scores(np.full(4, 0.5), y)
    assert s2["brier"] == pytest.approx(0.25)
    assert s2["nll"] == pytest.approx(np.log(2))


def test_generated_configs_compose_and_carry_declared_deltas():
    subprocess.run([sys.executable, str(ROOT / "tools/v2/make_configs.py")], check=True)
    matrix = yaml.safe_load((ROOT / "experiments/matrix.yaml").read_text())
    by_id = {e["id"]: e for e in matrix["experiments"] if e.get("tier") == 1}
    expected = {
        "E04": ("task", "boundary_posterior", True), "E05": ("amort", "boundary_posterior", True),
        "E06": ("task+amort", "boundary_posterior", True),
        "E07": ("task+amort", "geometry_posterior", True), "E08": ("task+amort", "boundary_hard", True),
    }
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        for exp_id, (grad, target, proj) in expected.items():
            for host in by_id[exp_id]["hosts"]:
                cfg = compose(config_name=f"experiment/v2/v2_{exp_id}_{host}")
                assert cfg.method.get("projector_grad_source", "task+amort") == grad
                assert cfg.method.target_mode == target
                assert cfg.method.use_projector is proj
                assert cfg.eval.save_probabilities is (exp_id == "E06")
        e04 = compose(config_name="experiment/v2/v2_E04_pranet")
        assert e04.crisp.projection.beta == 0.0
        e09 = compose(config_name="experiment/v2/v2_E09_pranet")
        assert e09.crisp.projection["lambda"] == 0.0
        e06 = compose(config_name="experiment/v2/v2_E06_pranet")
        assert [t.provenance for t in e06.teacher_pool.teachers] == ["source_only_retrained"] * 2
        e10 = compose(config_name="experiment/v2/v2_E10_pranet")
        assert not any(t.get("provenance") for t in e10.teacher_pool.teachers)   # public reference
        e12 = compose(config_name="experiment/v2/v2_E12_unet")
        assert [t.name for t in e12.teacher_pool.teachers] == ["uacanet_l", "polyp_pvt", "pranet_t03"]


def test_make_tables_emits_nothing_without_results(tmp_path):
    results = tmp_path / "results.csv"
    with open(results, "w", newline="") as h:
        csv.writer(h).writerow(["experiment", "host", "seed", "dataset", "mode", "metric", "value"])
    alias = tmp_path / "alias.yaml"
    alias.write_text("{}\n")
    out = tmp_path / "results_values.tex"
    subprocess.run([sys.executable, str(ROOT / "tools/v2/make_tables.py"), "--results", str(results),
                    "--alias", str(alias), "--out", str(out)], check=True, cwd=ROOT / "tools/v2")
    assert "\\resdef" not in out.read_text()


def test_evaluator_hd95_convention_for_missed_object():
    """A missed object must not turn the dataset mean HD95 into inf."""
    import math
    import torch
    from crisp.metrics.segmentation import hd95_score
    pred = torch.zeros(1, 32, 32)
    true = torch.zeros(1, 32, 32)
    true[0, 10:20, 10:20] = 1
    assert math.isinf(hd95_score(pred, true).item())
    import inspect
    from crisp.engine import evaluator
    src = inspect.getsource(evaluator)
    assert "hd95_undefined" in src and "math.hypot" in src


def test_posthoc_script_wires_source_only_spatial_ts_and_fails_loudly():
    import inspect
    from crisp.scripts import posthoc_calibrate as pc
    src = inspect.getsource(pc)
    assert "posthoc_projector" in src
    assert "except (FileNotFoundError, KeyError):" not in src
    import pytest
    with pytest.raises(RuntimeError):
        pc._block_target_dependent_local_ts(["lts"])


def test_regime_ece_matches_evaluator_bece_definition():
    """The regime 'boundary' ECE must equal the evaluator's bECE on the same data."""
    import sys
    from pathlib import Path
    import numpy as np
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "v2"))
    import regime_metrics as rm
    from crisp.metrics.calibration import boundary_expected_calibration_error
    from crisp.modules.boundary import compute_boundary_weight
    rng = np.random.default_rng(0)
    masks = np.zeros((3, 64, 64), dtype=np.uint8)
    masks[:, 20:44, 18:40] = 1
    probs = np.clip(masks * 0.7 + rng.uniform(0, 0.3, masks.shape), 0, 1).astype(np.float32)
    regimes = rm.regime_masks(masks)
    ours = rm.pooled_scores(probs[regimes["boundary"]], masks[regimes["boundary"]])["ece"]
    m = torch.from_numpy(masks.astype(np.float32))[:, None]
    wb = compute_boundary_weight(m, sigma_b=rm.SIGMA_B, mode="gaussian_soft_field")
    ref = boundary_expected_calibration_error(torch.from_numpy(probs)[:, None], m, wb).item()
    assert abs(ours - ref) < 1e-5


def test_pipeline_collect_regimes_tables_end_to_end(tmp_path):
    """Synthetic fixture (test only): evaluate-style outputs -> CSV -> \\resdef keys."""
    import json
    import subprocess
    import sys
    import numpy as np
    root = tmp_path / "metrics"
    rng = np.random.default_rng(1)
    datasets = {"Kvasir-SEG": 2, "CVC-ClinicDB": 2, "CVC-300": 2, "CVC-ColonDB": 2, "ETIS": 2}
    for exp in ("v2_E06_pranet", "v2_E04_pranet"):
        for seed in (2026, 2027, 2028):
            for ds, n in datasets.items():
                d = root / exp / f"seed_{seed}" / ds
                d.mkdir(parents=True)
                for mode in ("projector_on", "projector_off"):
                    val = 0.8 + 0.01 * (seed - 2026) + (0.02 if "E06" in exp else 0.0)
                    (d / f"{mode}.json").write_text(json.dumps(
                        {"dice": val, "boundary_f1": val - 0.1, "bece": 0.05, "hd95": 10.0,
                         "hd95_undefined": 0.0}))
                    masks = np.zeros((n, 1, 32, 32), dtype=np.uint8)
                    masks[:, :, 8:24, 8:24] = 1
                    probs = rng.uniform(0, 1, masks.shape).astype(np.float16)
                    np.savez(d / f"{mode}.probs.npz", logits=np.log(probs / (1 - probs)), masks=masks,
                             image_ids=np.array([f"{ds}{i}" for i in range(n)]))
    py = sys.executable
    subprocess.run([py, str(ROOT / "tools/v2/regime_metrics.py"), "--metrics-root", str(root)],
                   check=True, cwd=ROOT)
    assert (root / "v2_E06_pranet/seed_2026/regimes.projector_on.unseen.json").exists()
    csv_path = tmp_path / "results.csv"
    subprocess.run([py, str(ROOT / "tools/v2/collect_results.py"), "--metrics-root", str(root),
                    "--out", str(csv_path)], check=True, cwd=ROOT)
    out = tmp_path / "results_values.tex"
    subprocess.run([py, str(ROOT / "tools/v2/make_tables.py"), "--results", str(csv_path),
                    "--out", str(out)], check=True, cwd=ROOT / "tools/v2")
    tex = out.read_text()
    assert "\\resdef{E06.pranet.unseen.dice}{0.830}" in tex          # macro mean over 3 unseen, 3 seeds
    assert "\\resdef{E06off.pranet.etis.dice}" in tex                # projector-off key
    assert "\\resdef{pair.E06-E04.pranet.unseen.dice.mean}{0.020}" in tex
    assert "\\resdef{E06.pranet.unseen.regboundaryece}" in tex


def test_bece_grid_default_cell_equals_regime_boundary_ece():
    import sys
    from pathlib import Path
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "v2"))
    import regime_metrics as rm
    rng = np.random.default_rng(3)
    masks = np.zeros((2, 64, 64), dtype=np.uint8)
    masks[:, 16:40, 20:44] = 1
    probs = rng.uniform(0, 1, masks.shape).astype(np.float32)
    grid = rm.bece_grid(probs, masks)
    reg = rm.regime_report(probs, masks)["boundary"]["ece"]
    assert abs(grid["bece_q20_b15"] - reg) < 1e-9


def test_slurm_overrides_compose_with_generated_configs():
    """Every Hydra override written in the sbatch scripts must compose (caught a real bug)."""
    import os
    import re
    from hydra import compose, initialize_config_dir
    slurm = ROOT / "experiments" / "slurm"
    overrides = {}
    for name in ("train_array.sbatch", "eval_array.sbatch", "posthoc_array.sbatch"):
        text = (slurm / name).read_text().replace("\\\n", " ")
        line = next(l for l in text.splitlines() if "python -m crisp.scripts" in l)
        toks = [t.replace('"', "") for t in line.split("--config-name")[1].split()[1:] if t != "&"]
        toks = [re.sub(r"\$\{[A-Za-z_]+(?::-[^}]*)?\}|\$[A-Za-z_]+", "X", t) for t in toks]
        toks = [t.replace("X", "ts") if t.startswith("++posthoc_methods") else t for t in toks]
        overrides[name] = [t.replace("seed=X", "seed=2027") for t in toks]
    with initialize_config_dir(config_dir=os.path.abspath(ROOT / "configs"), version_base=None):
        for name, ov in overrides.items():
            compose(config_name="experiment/v2/v2_E00_pranet", overrides=ov)
