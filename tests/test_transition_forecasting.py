"""Transition-aware preparation, supervision, mixed sampling, and notebooks."""

import ast
import json

import numpy as np
import pytest
import torch

from bvr_behavior_prediction.forecasting import joint_forecasting as joint
from bvr_behavior_prediction.forecasting import joint_forecasting_gnn as gnn
from bvr_behavior_prediction.forecasting import spherical_transition_forecasting as spherical
from bvr_behavior_prediction.forecasting import transition_forecasting as transition
from tests.test_joint_forecasting import ROOT, _corpus


@pytest.fixture(scope="module")
def transition_data(tmp_path_factory):
    directory = tmp_path_factory.mktemp("joint-transition")
    corpus = _corpus(directory)
    base = directory / "base"
    prepared = directory / "transition"
    joint.prepare_dataset(ROOT, base, corpus)
    transition.prepare_transition_dataset(ROOT, base, prepared)
    return transition.TransitionForecastData(prepared)


@pytest.fixture(scope="module")
def spherical_transition_data(transition_data, tmp_path_factory):
    prepared = tmp_path_factory.mktemp("joint-transition-spherical")
    spherical.prepare_spherical_dataset(transition_data.directory, prepared, chunk_size=17)
    return spherical.SphericalTransitionForecastData(prepared)


def small_config(**overrides):
    config = gnn.default_training_config(gnn.TRANSITION_TCN_ARCHITECTURE)
    config.update(
        width=12,
        graph_width=8,
        graph_layers=1,
        graph_heads=2,
        dropout=0.0,
        tcn_dilations=[1, 2, 4],
        epochs=1,
        batch_size=8,
        evaluation_batch_size=32,
        evaluation_interval=1,
        precision="fp32",
        evaluation_precision="fp32",
        cpu_threads=1,
        early_stopping_min_epochs=1,
        early_stopping_patience=1,
        sampling_strategy="mixed_priority",
        natural_draw_weight=3.0,
        priority_draw_weight=1.0,
    )
    config.update(overrides)
    return config


def test_transition_preparation_is_exact_and_training_only(transition_data):
    data = transition_data
    valid = data.skill_targets >= 0
    expected = np.full(data.skill_targets.shape, -1, dtype=np.int8)
    expected[valid] = (
        data.skill_targets[valid]
        != np.broadcast_to(data.current_target_skills[:, None], expected.shape)[valid]
    )
    np.testing.assert_array_equal(data.transition_targets, expected)
    assert data.manifest["data_contract"] == transition.DATA_CONTRACT
    assert data.manifest["priority_sampling"]["fitted_on"].endswith("only")
    assert (data.priority_sampling_scores[data.indices["train"]] > 0).any()
    assert (data.priority_sampling_scores[data.indices["test"]] == 0).all()
    assert (data.priority_sampling_scores[data.indices["validation"]] == 0).all()


def test_mixed_minibatches_keep_epoch_size_and_priority_draws(transition_data):
    data = transition_data
    batches = gnn.training_minibatches(data, small_config(), np.random.default_rng(7))
    drawn = np.concatenate(batches)
    assert len(drawn) == len(data.indices["train"])
    assert all(0 < len(batch) <= 8 for batch in batches)
    assert set(drawn).issubset(set(data.indices["train"]))
    assert any((data.priority_sampling_scores[batch] > 0).sum() >= 1 for batch in batches)


def test_draw_ratio_and_intent_weight_are_directly_configurable():
    config = small_config(
        natural_draw_weight=1.0,
        priority_draw_weight=1.0,
        intent_loss_weight=0.6,
    )
    gnn._validate_training_config(config)
    assert config["natural_draw_weight"] / (
        config["natural_draw_weight"] + config["priority_draw_weight"]
    ) == pytest.approx(0.5)
    assert config["intent_loss_weight"] == pytest.approx(0.6)
    with pytest.raises(ValueError, match="natural_draw_weight"):
        gnn._validate_training_config(small_config(natural_draw_weight=0.0))
    with pytest.raises(ValueError, match="intent_loss_weight"):
        gnn._validate_training_config(small_config(intent_loss_weight=-0.1))
    with pytest.raises(TypeError, match="evaluate_train_split"):
        gnn._validate_training_config(small_config(evaluate_train_split=1))


def test_transition_model_and_loss_reach_all_six_tcns(transition_data):
    data = transition_data
    config = small_config()
    model = gnn.make_model(config, data)
    batch = data.batch(data.indices["train"][:8])
    outputs = model(batch["inputs"])
    assert outputs["transition_logits"].shape == (len(batch["inputs"]), 3)
    state = gnn.fit_transition_weighting(data, config)
    losses = gnn.joint_data_loss(
        outputs,
        batch,
        config,
        gnn.hierarchy_mapping_tensors(data.manifest["skill_hierarchy"], "cpu"),
        transition_positive_weights=gnn._transition_weight_tensor(state, "cpu"),
    )
    assert losses["transition"] > 0
    losses["total"].backward()
    assert all(
        section.transition_head[-1].weight.grad.abs().sum() > 0 for section in model.skill_sections
    )
    assert all(
        section.temporal.blocks[0].convolutions[0].weight.grad.abs().sum() > 0
        for section in model.skill_sections
    )
    assert all(
        section.temporal.blocks[0].convolutions[0].weight.grad.abs().sum() > 0
        for section in model.motion_sections
    )


def test_heading_relative_spherical_features_are_cyclic_and_reference_relative():
    vectors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [1.0, 0.0, 0.0]])
    reference_velocity = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    actual = gnn.heading_relative_spherical_features(vectors, reference_velocity)
    expected = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0, 0.0, 1.0],
        ]
    )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual[:, 1:3].square().sum(-1), torch.ones(4))
    torch.testing.assert_close(actual[:, 3:5].square().sum(-1), torch.ones(4))

    vector = torch.tensor([[3.0, 4.0, 2.0]])
    heading = torch.tensor([[5.0, 1.0, 0.0]])
    quarter_turn_vector = torch.tensor([[-4.0, 3.0, 2.0]])
    quarter_turn_heading = torch.tensor([[-1.0, 5.0, 0.0]])
    torch.testing.assert_close(
        gnn.heading_relative_spherical_features(vector, heading),
        gnn.heading_relative_spherical_features(quarter_turn_vector, quarter_turn_heading),
    )


def test_spherical_preparation_preserves_supervision(transition_data, spherical_transition_data):
    source, converted = transition_data, spherical_transition_data
    assert converted.features.shape == (len(source.features), spherical.POLICY_FEATURES)
    assert converted.manifest["data_contract"] == spherical.DATA_CONTRACT
    assert converted.manifest["coordinate_transform"]["scope"].startswith("all source frames")
    assert converted.manifest["coordinate_transform"]["reference"].startswith(
        "observer aircraft heading"
    )
    assert spherical.FEATURE_NAMES[7:9] == (
        "observer_heading_reference_sin",
        "observer_heading_reference_cos",
    )
    np.testing.assert_array_equal(converted.features[:, 7], 0.0)
    np.testing.assert_array_equal(converted.features[:, 8], 1.0)
    np.testing.assert_array_equal(converted.anchors, source.anchors)
    np.testing.assert_array_equal(converted.motion_targets, source.motion_targets)
    np.testing.assert_array_equal(converted.skill_targets, source.skill_targets)
    np.testing.assert_array_equal(converted.transition_targets, source.transition_targets)
    np.testing.assert_array_equal(
        converted.priority_sampling_scores, source.priority_sampling_scores
    )
    assert converted.history(converted.indices["train"][:2]).shape[-1] == (
        spherical.POLICY_FEATURES + len(converted.classes)
    )
    with pytest.raises(ValueError, match="notebook-39"):
        gnn.make_model(
            small_config(architecture=gnn.HEADING_SPHERICAL_TRANSITION_TCN_ARCHITECTURE),
            source,
        )
    with pytest.raises(ValueError, match="notebook-39"):
        gnn.make_model(small_config(), converted)


def test_heading_spherical_transition_model_and_contract(
    transition_data, spherical_transition_data, tmp_path
):
    config = small_config(
        architecture=gnn.HEADING_SPHERICAL_TRANSITION_TCN_ARCHITECTURE,
        evaluate_train_split=False,
    )
    model = gnn.make_model(config, spherical_transition_data)
    assert isinstance(model, gnn.JointForecastHGTHeadingSphericalTransitionSeparateHorizonTCN)
    assert model.edge_feature_names == gnn.HEADING_SPHERICAL_EDGE_FEATURES
    assert model.opponent[0].in_features == 12
    assert model.friendly_missile[0].in_features == 10
    assert model.hostile_missile[0].in_features == 13
    ids = spherical_transition_data.indices["train"][:8]
    batch = spherical_transition_data.batch(ids)
    raw, friendly, hostile, _, _ = model._decode_rows(batch["inputs"][:, -1])
    source = torch.from_numpy(
        np.asarray(transition_data.features[transition_data.anchors[ids]], dtype=np.float32)
    )
    torch.testing.assert_close(raw[:, :7], source[:, :7], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(raw[:, 7], torch.zeros_like(raw[:, 7]))
    torch.testing.assert_close(raw[:, 8], torch.ones_like(raw[:, 8]))
    torch.testing.assert_close(raw[:, 9:15], source[:, 9:15], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(raw[:, 18], source[:, 18], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(raw[:, 87:114], source[:, 87:114], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(friendly, source[:, 19:47].reshape(-1, 4, 7), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(hostile, source[:, 47:87].reshape(-1, 4, 10), atol=2e-5, rtol=2e-5)
    edge_geometry = model._edge_geometry(raw, friendly, hostile)
    assert edge_geometry.shape == (len(batch["inputs"]), len(model.sources), 20)
    positions, velocities = model._world_states(raw, friendly, hostile)
    observer_reference = velocities[:, :1].expand(-1, len(model.sources), -1)
    line_of_sight = positions[:, model.destinations] - positions[:, model.sources]
    relative_velocity = velocities[:, model.destinations] - velocities[:, model.sources]
    expected_line_of_sight = gnn.heading_relative_spherical_features(
        line_of_sight, observer_reference
    )
    expected_relative_velocity = gnn.heading_relative_spherical_features(
        relative_velocity, observer_reference
    )
    torch.testing.assert_close(edge_geometry[..., :4], expected_line_of_sight[..., 1:])
    torch.testing.assert_close(edge_geometry[..., 4:6], expected_relative_velocity[..., 1:3])
    torch.testing.assert_close(edge_geometry[..., 12:14], expected_relative_velocity[..., 3:])
    expected_bearing_alignment = (line_of_sight * observer_reference).sum(-1) / (
        torch.linalg.vector_norm(line_of_sight, dim=-1)
        * torch.linalg.vector_norm(observer_reference, dim=-1)
    ).clamp_min(1)
    torch.testing.assert_close(edge_geometry[..., 10], expected_bearing_alignment.clamp(-1, 1))
    torch.testing.assert_close(
        edge_geometry[..., 0:2].square().sum(-1),
        torch.ones_like(edge_geometry[..., 0]),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        edge_geometry[..., 2:4].square().sum(-1),
        torch.ones_like(edge_geometry[..., 0]),
        atol=1e-6,
        rtol=1e-6,
    )
    outputs = model(batch["inputs"])
    assert outputs["motion"].shape == (len(batch["inputs"]), 3, 6)
    assert outputs["transition_logits"].shape == (len(batch["inputs"]), 3)
    assert all(torch.isfinite(value).all() for value in outputs.values())

    run = tmp_path / "heading-spherical-run"
    history = gnn.train_model(spherical_transition_data, run, config, device="cpu")
    assert np.isfinite(history.test_selection_score).all()
    metadata = joint.read_json(run / "run.json")
    assert metadata["model_contract"] == (gnn.HEADING_SPHERICAL_TRANSITION_TCN_MODEL_CONTRACT)
    assert metadata["edge_geometry"]["features"] == list(gnn.HEADING_SPHERICAL_EDGE_FEATURES)
    assert "observer-aircraft-heading-relative" in metadata["edge_geometry"]["coordinate_system"]
    results = gnn.final_evaluation(spherical_transition_data, run, batch_size=32)
    assert "transition" in results


def test_transition_training_reports_and_reloads(transition_data, tmp_path):
    run = tmp_path / "run"
    history = gnn.train_model(
        transition_data,
        run,
        small_config(evaluate_train_split=False),
        device="cpu",
    )
    assert np.isfinite(history.test_transition_bce).all()
    assert np.isfinite(history.test_mean_transition_f1).all()
    metadata = joint.read_json(run / "run.json")
    assert metadata["model_contract"] == gnn.TRANSITION_TCN_MODEL_CONTRACT
    assert metadata["sampling"]["strategy"] == "mixed_priority"
    assert metadata["sampling"]["natural_draw_weight"] == pytest.approx(3.0)
    assert metadata["sampling"]["priority_draw_weight"] == pytest.approx(1.0)
    assert metadata["sampling"]["natural_draw_fraction"] == pytest.approx(0.75)
    assert metadata["training"]["intent_loss_weight"] == pytest.approx(0.25)
    assert metadata["epoch_efficiency"]["loss_metric_device_transfers_per_epoch"] == 1
    assert not metadata["epoch_efficiency"]["evaluate_train_split"]
    assert not (run / "epochs/epoch_001_train_motion.csv").exists()
    assert (run / "epochs/epoch_001_test_motion.csv").is_file()
    results = gnn.final_evaluation(transition_data, run, batch_size=32)
    assert set(results) == {
        "motion",
        "skill",
        "per_class",
        "transition",
        "conditioned_skill",
    }
    assert len(results["transition"]) == len(joint.SPLITS) * len(joint.HORIZONS)
    assert len(results["conditioned_skill"]) == 2 * len(joint.SPLITS) * len(joint.HORIZONS)
    with np.load(run / "predictions_validation.npz") as predictions:
        assert predictions["transition_probabilities"].shape[1:] == (3,)
        assert predictions["transition_target"].shape[1:] == (3,)


def _assert_clean_notebook(path, required_source, required_markdown):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    for text in required_source:
        assert text in source
    for text in required_markdown:
        assert text in markdown
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["execution_count"] is None
            assert not cell["outputs"]


def test_transition_notebooks_are_clean_and_explicit():
    _assert_clean_notebook(
        ROOT / "notebooks/37_prepare_transition_aware_joint_forecasting.ipynb",
        ["prepare_transition_dataset", "BVR_JOINT_FORECAST_DATA"],
        ["training labels only", "natural distributions"],
    )
    _assert_clean_notebook(
        ROOT / "notebooks/38_train_transition_aware_mixed_six_tcns.ipynb",
        [
            "TRANSITION_TCN_ARCHITECTURE",
            '"sampling_strategy": "mixed_priority"',
            '"natural_draw_weight": NATURAL_DRAW_WEIGHT',
            '"priority_draw_weight": PRIORITY_DRAW_WEIGHT',
            '"intent_loss_weight": INTENT_LOSS_WEIGHT',
            '"transition_loss_weight": TRANSITION_LOSS_WEIGHT',
            '"batch_size": TRAIN_BATCH_SIZE',
            '"evaluation_batch_size": EVALUATION_BATCH_SIZE',
            '"evaluate_train_split": EVALUATE_TRAIN_SPLIT',
            "progress_callback=epoch_output",
            "train transition BCE",
        ],
        [
            "transition BCE",
            "mixed minibatch",
            "Validation remains unopened",
            "1.5625x",
            "15-35% shorter average epochs",
        ],
    )


def test_heading_spherical_notebooks_are_clean_and_explicit():
    _assert_clean_notebook(
        ROOT / "notebooks/39_prepare_heading_relative_spherical_transition_forecasting.ipynb",
        [
            "prepare_spherical_dataset",
            "SphericalTransitionForecastData",
            "BVR_JOINT_TRANSITION_FORECAST_DATA",
            "latest_dataset.json",
        ],
        [
            "converts every 114-field policy frame",
            "sin(\\alpha)",
            "Friendly missile slots gain explicit presence flags",
            "neutral observer-heading reference",
            "No labels or held-out distributions are refitted",
        ],
    )
    _assert_clean_notebook(
        ROOT / "notebooks/40_train_heading_relative_spherical_transition_six_tcns.ipynb",
        [
            "HEADING_SPHERICAL_TRANSITION_TCN_ARCHITECTURE",
            "HEADING_SPHERICAL_TRANSITION_TCN_MODEL_CONTRACT",
            "HEADING_SPHERICAL_EDGE_FEATURES",
            "SphericalTransitionForecastData",
            "BVR_JOINT_SPHERICAL_TRANSITION_FORECAST_DATA",
            '"sampling_strategy": "mixed_priority"',
            "progress_callback=epoch_output",
        ],
        [
            "materialized notebook-39 spherical dataset",
            "observer aircraft's horizontal heading",
            "does not convert notebook-37 Cartesian policy frames during training",
            "Validation remains unopened",
        ],
    )
