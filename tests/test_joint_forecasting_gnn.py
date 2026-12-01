"""Joint HGT/horizon-TCN architectures, training lifecycle, and notebooks."""

import ast
import json

import numpy as np
import pandas as pd
import pytest
import torch

from bvr_behavior_prediction.forecasting import joint_forecasting as joint
from bvr_behavior_prediction.forecasting import joint_forecasting_gnn as gnn
from tests.test_joint_forecasting import ROOT, _corpus


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def prepared_data(tmp_path_factory):
    directory = tmp_path_factory.mktemp("joint-hgt-tcn")
    corpus = _corpus(directory)
    prepared = directory / "prepared"
    joint.prepare_dataset(ROOT, prepared, corpus)
    return joint.JointForecastData(prepared)


def small_config(**overrides):
    architecture = overrides.pop("architecture", gnn.ARCHITECTURE)
    config = gnn.default_training_config(architecture)
    config.update(
        width=12,
        graph_width=8,
        graph_layers=1,
        graph_heads=2,
        dropout=0.0,
        tcn_dilations=[1, 2, 4],
        epochs=1,
        batch_size=16,
        evaluation_batch_size=32,
        precision="fp32",
        cpu_threads=1,
        early_stopping_min_epochs=1,
        early_stopping_patience=1,
    )
    config.update(overrides)
    return config


def test_joint_hgt_has_three_independent_causal_tcns_and_all_task_heads(prepared_data):
    data = prepared_data
    config = small_config()
    model = gnn.make_model(config, data)
    assert len(model.sections) == len(joint.HORIZONS) == 3
    assert len({id(section.temporal) for section in model.sections}) == 3
    assert all(
        section.temporal.receptive_field >= joint.HISTORY_STEPS for section in model.sections
    )
    assert model.observer[0].in_features == 35 + len(data.classes)
    assert model.input_features == joint.POLICY_FEATURES + len(data.classes)

    batch = data.batch(data.indices["train"])
    outputs = model(batch["inputs"])
    assert outputs["motion"].shape == (len(batch["inputs"]), 3, 6)
    assert outputs["family_logits"].shape == (
        len(batch["inputs"]),
        3,
        len(data.family_classes),
    )
    assert outputs["direction_logits"].shape == (
        len(batch["inputs"]),
        3,
        len(data.manifest["skill_hierarchy"]["paired_families"]),
        2,
    )
    assert outputs["intent_logits"].shape == (len(batch["inputs"]), 3, 3)
    assert outputs["skill_log_probs"].shape == (len(batch["inputs"]), 3, len(data.classes))
    torch.testing.assert_close(
        outputs["skill_log_probs"].exp().sum(-1),
        torch.ones(len(batch["inputs"]), 3),
        atol=1e-6,
        rtol=1e-6,
    )

    class_state = gnn.fit_class_weighting(data, config)
    hand_state = gnn.fit_handedness_weighting(data, config)
    mapping = gnn.hierarchy_mapping_tensors(data.manifest["skill_hierarchy"], "cpu")
    losses = gnn.joint_data_loss(
        outputs,
        batch,
        config,
        mapping,
        gnn._class_weight_tensor(class_state, "cpu"),
        gnn._handedness_weight_tensor(hand_state, "cpu"),
    )
    losses["total"].backward()
    for section in model.sections:
        assert section.motion_head[-1].weight.grad.abs().sum() > 0
        assert section.family_head[-1].weight.grad.abs().sum() > 0
        assert section.intent_head[-1].weight.grad.abs().sum() > 0
        assert section.temporal.blocks[0].convolutions[0].weight.grad.abs().sum() > 0
    assert any(section.direction_head[-1].weight.grad.abs().sum() > 0 for section in model.sections)
    assert model.observer[0].weight.grad.abs().sum() > 0
    # Fixture missile slots are empty, so each active relation family has one edge:
    # its attention score is softmax-invariant, while its geometry message still trains.
    assert model.messages[0].edge_message.weight.grad.abs().sum() > 0


def test_six_tcn_model_separates_motion_and_skill_temporal_gradients(prepared_data):
    data = prepared_data
    config = small_config(architecture=gnn.SEPARATE_TCN_ARCHITECTURE)
    model = gnn.make_model(config, data)
    assert not hasattr(model, "sections")
    assert len(model.motion_sections) == len(model.skill_sections) == len(joint.HORIZONS) == 3
    temporal = [
        *(section.temporal for section in model.motion_sections),
        *(section.temporal for section in model.skill_sections),
    ]
    assert len(temporal) == len({id(section) for section in temporal}) == 6
    assert all(section.receptive_field >= joint.HISTORY_STEPS for section in temporal)

    batch = data.batch(data.indices["train"])
    outputs = model(batch["inputs"])
    assert outputs["motion"].shape == (len(batch["inputs"]), 3, 6)
    assert outputs["skill_log_probs"].shape == (len(batch["inputs"]), 3, len(data.classes))
    torch.testing.assert_close(
        outputs["skill_log_probs"].exp().sum(-1),
        torch.ones(len(batch["inputs"]), 3),
        atol=1e-6,
        rtol=1e-6,
    )

    motion_loss = gnn.masked_huber_loss(
        outputs["motion"], batch["motion_targets"], batch["motion_valid"]
    )
    motion_loss.backward()
    assert all(
        section.temporal.blocks[0].convolutions[0].weight.grad.abs().sum() > 0
        for section in model.motion_sections
    )
    assert all(
        section.temporal.blocks[0].convolutions[0].weight.grad is None
        for section in model.skill_sections
    )

    model = gnn.make_model(config, data)
    outputs = model(batch["inputs"])
    mapping = gnn.hierarchy_mapping_tensors(data.manifest["skill_hierarchy"], "cpu")
    skill_loss = gnn.masked_hierarchical_skill_loss(
        outputs["family_logits"],
        outputs["direction_logits"],
        batch["skill_targets"],
        mapping,
        **gnn.hierarchical_loss_settings(config),
    )
    skill_loss = skill_loss + config["intent_loss_weight"] * gnn.masked_loss(
        outputs["intent_logits"], batch["intent_targets"]
    )
    skill_loss.backward()
    assert all(
        section.temporal.blocks[0].convolutions[0].weight.grad.abs().sum() > 0
        for section in model.skill_sections
    )
    assert all(
        section.temporal.blocks[0].convolutions[0].weight.grad is None
        for section in model.motion_sections
    )


def test_joint_training_selects_reloads_and_reports_validation(prepared_data, tmp_path):
    data = prepared_data
    config = small_config()
    run = tmp_path / "run"
    history = gnn.train_model(data, run, config, device="cpu")
    assert len(history) == 1
    assert history.loc[0, "test_selection_score"] == pytest.approx(
        (
            history.loc[0, "test_mean_normalized_motion_rmse"]
            + history.loc[0, "test_mean_exact_skill_nll"] / np.log(len(data.classes))
        )
        / 2
    )
    metadata = joint.read_json(run / "run.json")
    assert metadata["model_contract"] == gnn.MODEL_CONTRACT
    assert metadata["architecture"] == gnn.ARCHITECTURE
    assert metadata["validation_policy"].startswith("Validation evaluated only")
    assert metadata["class_weighting"]["mode"] == "family_sqrt_inverse"
    assert metadata["handedness_weighting"]["mode"] == "sqrt_inverse"
    assert (run / "best.pt").is_file() and (run / "last.pt").is_file()

    results = gnn.final_evaluation(data, run, device="cpu", batch_size=32)
    assert set(results) == {"motion", "skill", "per_class"}
    assert len(results["motion"]) == len(results["skill"]) == 9
    assert set(results["motion"].split) == set(joint.SPLITS)
    assert set(results["skill"].split) == set(joint.SPLITS)
    assert joint.read_json(run / "selection.json")["validation_accessed_after_selection"]
    for split in joint.SPLITS:
        with np.load(run / f"predictions_{split}.npz") as predictions:
            assert predictions["motion_prediction"].shape[1:] == (3, 6)
            assert predictions["skill_probabilities"].shape[1:] == (3, len(data.classes))
            np.testing.assert_allclose(predictions["skill_probabilities"].sum(-1), 1, atol=2e-6)

    model, checkpoint = gnn.load_selected_model(data, run)
    ids = data.indices["validation"]
    with torch.inference_mode(), np.load(run / "predictions_validation.npz") as predictions:
        restored = model(data.batch(ids)["inputs"])
        np.testing.assert_allclose(
            restored["skill_log_probs"].exp().numpy(),
            predictions["skill_probabilities"],
            atol=2e-6,
        )
    assert checkpoint["best_epoch"] == 1
    pd.testing.assert_frame_equal(
        gnn.final_evaluation(data, run)["skill"],
        pd.read_csv(run / "final_skill_metrics.csv"),
    )


def test_six_tcn_training_checkpoint_uses_distinct_contract(prepared_data, tmp_path):
    data = prepared_data
    config = small_config(architecture=gnn.SEPARATE_TCN_ARCHITECTURE)
    run = tmp_path / "six-tcn-run"
    history = gnn.train_model(data, run, config, device="cpu")
    assert len(history) == 1
    metadata = joint.read_json(run / "run.json")
    assert metadata["architecture"] == gnn.SEPARATE_TCN_ARCHITECTURE
    assert metadata["model_contract"] == gnn.SEPARATE_TCN_MODEL_CONTRACT
    restored, checkpoint = gnn.load_selected_model(data, run)
    assert isinstance(restored, gnn.JointForecastHGTSeparateHorizonTCN)
    assert checkpoint["model_contract"] == gnn.SEPARATE_TCN_MODEL_CONTRACT


def test_evaluation_interval_skips_full_reports_but_always_evaluates_final_epoch(
    prepared_data, tmp_path
):
    data = prepared_data
    config = small_config(epochs=3, evaluation_interval=2)
    run = tmp_path / "cadenced-evaluation-run"
    callbacks = []
    progress_callbacks = []

    def record_callback(row, *_):
        callbacks.append(row["epoch"])

    history = gnn.train_model(
        data,
        run,
        config,
        device="cpu",
        callback=record_callback,
        progress_callback=lambda row: progress_callbacks.append(row["epoch"]),
    )
    assert history.evaluated.tolist() == [False, True, True]
    assert callbacks == [2, 3]
    assert progress_callbacks == [1, 2, 3]
    assert np.isnan(history.loc[0, "test_selection_score"])
    assert np.isfinite(history.loc[1:, "test_selection_score"]).all()
    assert not (run / "epochs/epoch_001_test_skill.csv").exists()
    assert (run / "epochs/epoch_002_test_skill.csv").is_file()
    assert (run / "epochs/epoch_003_test_skill.csv").is_file()
    assert (run / "best.pt").is_file()
    status = joint.read_json(run / "training_status.json")
    assert status["status"] == "completed"
    assert np.isfinite(status["best_test_selection_score"])


def test_efficiency_configuration_is_validated():
    with pytest.raises(ValueError, match="evaluation_interval"):
        gnn._validate_training_config(small_config(evaluation_interval=0))
    with pytest.raises(TypeError, match="fused_adamw"):
        gnn._validate_training_config(small_config(fused_adamw=1))
    with pytest.raises(ValueError, match="precision"):
        gnn._validate_training_config(small_config(evaluation_precision="fp16"))


def test_dataset_receipt_wait_rechecks_and_has_a_hard_timeout(tmp_path, monkeypatch):
    receipt = tmp_path / "latest_dataset.json"
    waits = []

    def create_receipt_after_wait(seconds):
        waits.append(seconds)
        receipt.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(joint.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(joint.time, "sleep", create_receipt_after_wait)
    assert joint.wait_for_path(receipt, recheck_seconds=60, timeout_seconds=24 * 60 * 60) == receipt
    assert waits == [60]

    receipt.unlink()
    ticks = iter((0.0, 0.0, 24 * 60 * 60))
    waits.clear()
    monkeypatch.setattr(joint.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(joint.time, "sleep", waits.append)
    with pytest.raises(FileNotFoundError, match="86400 seconds"):
        joint.wait_for_path(receipt, recheck_seconds=60, timeout_seconds=24 * 60 * 60)
    assert waits == [60]


def test_notebook_34_compiles_and_documents_joint_selection():
    path = ROOT / "notebooks/34_train_joint_motion_skill_hgt_horizon_tcn.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    assert "default_training_config" in source and "train_model" in source
    assert "final_evaluation" in source and "MODEL_CONTRACT" in source
    assert "BVR_JOINT_FORECAST_DATA" in source
    assert "BVR_JOINT_FORECAST_RECEIPT_RECHECK_SECONDS" in source
    assert "BVR_JOINT_FORECAST_RECEIPT_TIMEOUT_HOURS" in source
    assert "wait_for_path" in source
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    assert "three independent" in markdown
    assert "exact-skill NLL" in markdown
    assert "Validation remains unopened" in markdown
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))


def test_notebook_35_is_clean_and_configures_six_independent_tcns():
    path = ROOT / "notebooks/35_train_joint_motion_skill_separate_horizon_tcns.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    assert "SEPARATE_TCN_ARCHITECTURE" in source
    assert "SEPARATE_TCN_MODEL_CONTRACT" in source
    assert "motion_sections" in source and "skill_sections" in source
    assert "six TCN blocks in total" in markdown
    assert "Validation remains unopened" in markdown
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["execution_count"] is None
            assert not cell["outputs"]


def test_notebook_36_configures_weighted_efficient_six_tcn_training():
    path = ROOT / "notebooks/36_train_joint_motion_skill_efficient_six_tcns.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    assert "SEPARATE_TCN_ARCHITECTURE" in source
    assert "BVR_JOINT_FORECAST_MOTION_LOSS_WEIGHT" in source
    assert "BVR_JOINT_FORECAST_SKILL_LOSS_WEIGHT" in source
    assert '"skill_loss_weight": SKILL_LOSS_WEIGHT' in source
    assert "SKILL_LOSS_WEIGHT = float" in source and ", 1.5))" in source
    assert '"evaluation_interval": EVALUATION_INTERVAL' in source
    assert '"evaluation_batch_size": int' in source
    assert '"evaluation_precision": "bf16"' in source
    assert '"fused_adamw": True' in source
    assert "1.32" in markdown and "1.67" in markdown
    assert "transition" in markdown.lower() and "calibration" in markdown.lower()
    assert "Validation remains unopened" in markdown
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["execution_count"] is None
            assert not cell["outputs"]
