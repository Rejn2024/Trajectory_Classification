"""Transition-aware preparation, supervision, mixed sampling, and notebooks."""

import ast
import json

import numpy as np
import pytest
import torch

from bvr_behavior_prediction.forecasting import absolute_bearing_transition_forecasting as absolute
from bvr_behavior_prediction.forecasting import joint_forecasting as joint
from bvr_behavior_prediction.forecasting import joint_forecasting_gnn as gnn
from bvr_behavior_prediction.forecasting import skill_only_forecasting_gnn as skill_only
from bvr_behavior_prediction.forecasting import spherical_transition_forecasting as spherical
from bvr_behavior_prediction.forecasting import transition_forecasting as transition
from bvr_behavior_prediction.forecasting import transition_gated_skill_forecasting_gnn as gated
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


@pytest.fixture(scope="module")
def absolute_transition_data(transition_data, tmp_path_factory):
    prepared = tmp_path_factory.mktemp("joint-transition-absolute-bearing")
    absolute.prepare_absolute_bearing_dataset(transition_data.directory, prepared, chunk_size=17)
    return absolute.AbsoluteBearingTransitionForecastData(prepared)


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
    support = np.genfromtxt(
        data.directory / "transition_support_by_split.csv", delimiter=",", names=True
    )
    assert "transition_physical_flights" in support.dtype.names
    pairs = data.directory / "skill_transition_support_by_split.csv"
    assert pairs.is_file() and pairs.stat().st_size > 0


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


def test_absolute_bearing_log_transforms_and_altitudes(transition_data, absolute_transition_data):
    source, converted = transition_data, absolute_transition_data
    assert converted.features.shape == (len(source.features), absolute.POLICY_FEATURES)
    assert converted.manifest["data_contract"] == absolute.DATA_CONTRACT
    transform = converted.manifest["coordinate_transform"]
    assert transform["bearing_reference"].startswith("absolute north")
    assert transform["range_transform"] == "log(1 + range_m / range_scale_m)"
    assert transform["speed_transform"] == "log(1 + speed_mps / speed_scale_mps)"
    assert transform["altitude_scale_m"] == pytest.approx(10_000)

    values = np.asarray(source.features)
    prepared = np.asarray(converted.features)
    target_altitude = absolute.FEATURE_NAMES.index("target_absolute_altitude")
    friendly_altitude = absolute.FEATURE_NAMES.index("friendly_0_absolute_altitude")
    hostile_altitude = absolute.FEATURE_NAMES.index("hostile_0_absolute_altitude")
    np.testing.assert_allclose(prepared[:, target_altitude], values[:, 6] + values[:, 11])
    friendly = values[:, 19:26]
    friendly_present = np.any(friendly != 0, axis=-1)
    np.testing.assert_allclose(
        prepared[:, friendly_altitude],
        (values[:, 6] + friendly[:, 2]) * friendly_present,
    )
    hostile = values[:, 47:57]
    np.testing.assert_allclose(
        prepared[:, hostile_altitude],
        (values[:, 6] + hostile[:, 3]) * hostile[:, 0],
    )

    target_range = absolute.FEATURE_NAMES.index("target_log_range")
    target_speed = absolute.FEATURE_NAMES.index("target_log_relative_speed")
    range_metres = np.linalg.norm(values[:, 9:12] * absolute.POSITION_SCALE, axis=-1)
    speed_mps = np.linalg.norm(values[:, 12:15] * absolute.AIRCRAFT_VELOCITY_SCALE, axis=-1)
    np.testing.assert_allclose(
        prepared[:, target_range], np.log1p(range_metres / 50_000), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        prepared[:, target_speed], np.log1p(speed_mps / 1_200), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        absolute.inverse_log_range(prepared[:, target_range]),
        range_metres,
        rtol=1e-6,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        absolute.inverse_log_speed(prepared[:, target_speed]),
        speed_mps,
        rtol=1e-6,
        atol=1e-4,
    )


def test_absolute_bearing_log_range_model_contract(
    transition_data, spherical_transition_data, absolute_transition_data, tmp_path
):
    defaults = gnn.default_training_config(
        gnn.ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_ARCHITECTURE
    )
    assert defaults["graph_width"] == 72
    assert defaults["width"] == 128
    with pytest.raises(ValueError, match="notebook-41"):
        gnn.make_model(defaults, transition_data)
    with pytest.raises(ValueError, match="notebook-41"):
        gnn.make_model(defaults, spherical_transition_data)
    default_model = gnn.make_model(defaults, absolute_transition_data)
    assert default_model.graph_width == 72
    assert default_model.projection.in_features == 6 * 72 + 2
    assert default_model.projection.out_features == 128
    for section in (*default_model.motion_sections, *default_model.skill_sections):
        assert section.temporal.receptive_field == 61
        assert [block.convolutions[0].dilation[0] for block in section.temporal.blocks] == [
            1,
            2,
            4,
            8,
        ]
        for block in section.temporal.blocks:
            assert len(block.convolutions) == 2
            assert all(
                convolution.in_channels == convolution.out_channels == 128
                and convolution.kernel_size == (3,)
                for convolution in block.convolutions
            )

    config = small_config(
        architecture=gnn.ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_ARCHITECTURE,
        evaluate_train_split=False,
    )
    model = gnn.make_model(config, absolute_transition_data)
    assert isinstance(
        model, gnn.JointForecastHGTAbsoluteBearingLogRangeTransitionSeparateHorizonTCN
    )
    assert model.edge_feature_names == gnn.ABSOLUTE_BEARING_LOG_RANGE_EDGE_FEATURES
    assert model.opponent[0].in_features == 13
    assert model.friendly_missile[0].in_features == 11
    assert model.hostile_missile[0].in_features == 14

    ids = absolute_transition_data.indices["train"][:8]
    batch = absolute_transition_data.batch(ids)
    raw, friendly, hostile, _, _ = model._decode_rows(batch["inputs"][:, -1])
    source = torch.from_numpy(
        np.asarray(transition_data.features[transition_data.anchors[ids]], dtype=np.float32)
    )
    torch.testing.assert_close(raw[:, :16], source[:, :16], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(raw[:, 18], source[:, 18], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(raw[:, 87:114], source[:, 87:114], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(friendly, source[:, 19:47].reshape(-1, 4, 7), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(hostile, source[:, 47:87].reshape(-1, 4, 10), atol=2e-5, rtol=2e-5)

    edge_geometry = model._edge_geometry(raw, friendly, hostile)
    positions, velocities = model._world_states(raw, friendly, hostile)
    line_of_sight = positions[:, model.destinations] - positions[:, model.sources]
    relative_velocity = velocities[:, model.destinations] - velocities[:, model.sources]
    expected_line_of_sight = gnn.absolute_spherical_features(line_of_sight)
    expected_relative_velocity = gnn.absolute_spherical_features(relative_velocity)
    torch.testing.assert_close(edge_geometry[..., :4], expected_line_of_sight[..., 1:])
    torch.testing.assert_close(
        edge_geometry[..., 6], torch.log1p(expected_line_of_sight[..., 0] / 50_000)
    )
    torch.testing.assert_close(
        model._edge_range_metres(edge_geometry[..., 6]), expected_line_of_sight[..., 0]
    )
    torch.testing.assert_close(
        edge_geometry[..., 11], torch.log1p(expected_relative_velocity[..., 0] / 1_200)
    )
    torch.testing.assert_close(edge_geometry[..., 4:6], expected_relative_velocity[..., 1:3])
    torch.testing.assert_close(edge_geometry[..., 12:14], expected_relative_velocity[..., 3:])

    outputs = model(batch["inputs"])
    assert outputs["motion"].shape == (len(batch["inputs"]), 3, 6)
    assert outputs["transition_logits"].shape == (len(batch["inputs"]), 3)
    run = tmp_path / "absolute-bearing-run"
    history = gnn.train_model(absolute_transition_data, run, config, device="cpu")
    assert np.isfinite(history.test_selection_score).all()
    metadata = joint.read_json(run / "run.json")
    assert metadata["model_contract"] == (
        gnn.ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_MODEL_CONTRACT
    )
    assert metadata["edge_geometry"]["range_encoding"].startswith("log(1 + range")
    assert metadata["edge_geometry"]["speed_encoding"].startswith("log(1 + speed")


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


def test_absolute_bearing_notebooks_are_clean_and_explicit():
    _assert_clean_notebook(
        ROOT / "notebooks/41_prepare_absolute_bearing_log_range_transition_forecasting.ipynb",
        [
            "prepare_absolute_bearing_dataset",
            "AbsoluteBearingTransitionForecastData",
            "BVR_JOINT_TRANSITION_FORECAST_DATA",
            "latest_dataset.json",
        ],
        [
            "materialized 152-field spherical representation",
            "log(1+r/50{,}000)",
            "explicit absolute altitude",
            "Signed closing speed remains linearly scaled",
        ],
    )
    _assert_clean_notebook(
        ROOT / "notebooks/42_train_absolute_bearing_log_range_six_tcns.ipynb",
        [
            "ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_ARCHITECTURE",
            "ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_MODEL_CONTRACT",
            "ABSOLUTE_BEARING_LOG_RANGE_EDGE_FEATURES",
            "AbsoluteBearingTransitionForecastData",
            "BVR_JOINT_ABSOLUTE_BEARING_TRANSITION_FORECAST_DATA",
            '"sampling_strategy": "mixed_priority"',
            "progress_callback=epoch_output",
        ],
        [
            "six independent causal TCNs",
            "Conv1d(128, 128, kernel_size=3)",
            "receptive field",
            "Validation remains unopened",
        ],
    )


def test_skill_only_model_sampling_and_regularisation(absolute_transition_data):
    config = skill_only.default_training_config()
    config.update(
        width=12,
        graph_width=8,
        graph_layers=1,
        graph_heads=2,
        graph_dropout=0.0,
        skill_dropout=0.0,
        tcn_dilations=[1, 2, 4],
        batch_size=8,
        evaluation_batch_size=32,
        precision="fp32",
        evaluation_precision="fp32",
        cpu_threads=1,
    )
    model = skill_only.make_model(config, absolute_transition_data)
    assert not hasattr(model, "motion_sections")
    assert len(model.skill_sections) == len(joint.HORIZONS) == 3
    batch = skill_only.skill_batch(
        absolute_transition_data, absolute_transition_data.indices["train"][:8]
    )
    batch_size = len(batch["inputs"])
    assert "motion_targets" not in batch
    outputs = model(batch["inputs"])
    assert "motion" not in outputs
    assert outputs["skill_log_probs"].shape == (
        batch_size,
        3,
        len(absolute_transition_data.classes),
    )
    assert outputs["transition_logits"].shape == (batch_size, 3)

    class_state = skill_only.fit_effective_number_weighting(absolute_transition_data, config)
    weights = np.asarray(class_state["weights"])
    for horizon_weights in weights:
        present = horizon_weights > 0
        assert horizon_weights[present].max() / horizon_weights[present].min() <= 3.0 + 1e-8
    assert class_state["rare_classes"]
    losses = skill_only.skill_data_loss(
        outputs,
        batch,
        config,
        gnn.hierarchy_mapping_tensors(absolute_transition_data.manifest["skill_hierarchy"], "cpu"),
        skill_only._class_weight_tensor(class_state, "cpu"),
    )
    losses["total"].backward()
    assert all(
        section.temporal.blocks[0].convolutions[0].weight.grad.abs().sum() > 0
        for section in model.skill_sections
    )

    batches = skill_only.diverse_skill_minibatches(
        absolute_transition_data, config, np.random.default_rng(7)
    )
    drawn = np.concatenate(batches)
    training = absolute_transition_data.indices["train"]
    expected_priority = skill_only.priority_draw_count(absolute_transition_data, config)
    assert len(drawn) == len(training) + expected_priority
    unique, counts = np.unique(drawn, return_counts=True)
    assert set(training).issubset(set(unique))
    assert counts.max() <= 2

    optimizer = skill_only._optimizer(model, config, torch.device("cpu"))
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.03)
    assert optimizer.param_groups[1]["weight_decay"] == 0


def test_transition_conditioned_skill_weighting_is_normalised_and_reversible():
    values = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    skill_targets = torch.zeros_like(values, dtype=torch.long)
    transitions = torch.tensor([[0, 1, 0], [1, 0, 1]])
    baseline = skill_only.transition_conditioned_skill_losses(
        values,
        skill_targets,
        transitions,
        changed_skill_loss_weight=1.0,
    )
    weighted = skill_only.transition_conditioned_skill_losses(
        values,
        skill_targets,
        transitions,
        changed_skill_loss_weight=3.0,
    )
    assert baseline["skill"] == pytest.approx(3.0)
    assert weighted["skill"] == pytest.approx((2.5 + 2.5 + 4.5) / 3)
    assert weighted["persistent_skill"] == pytest.approx(8 / 3)
    assert weighted["changed_skill"] == pytest.approx(10 / 3)
    config = skill_only.default_training_config()
    config["changed_skill_loss_weight"] = 0.0
    with pytest.raises(ValueError, match="changed_skill_loss_weight"):
        skill_only._validate_config(config)


def test_transition_gated_mixture_uses_copy_and_destination_limits():
    current = torch.tensor([[0.8, 0.2]]).log()
    destination = torch.tensor([[[0.1, 0.9], [0.3, 0.7]]]).log()
    gate = torch.tensor([[-30.0, 30.0]])
    probabilities = gated.transition_gated_skill_log_probs(
        current, destination, gate
    ).exp()
    torch.testing.assert_close(probabilities[:, 0], current.exp(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        probabilities[:, 1], destination[:, 1].exp(), atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(probabilities.sum(-1), torch.ones(1, 2))


def test_transition_gate_horizon_weights_are_normalised_and_validated():
    values = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    valid = torch.ones_like(values, dtype=torch.bool)
    equal = gated._weighted_horizon_mean(values, valid, [1.0, 1.0, 1.0])
    weighted = gated._weighted_horizon_mean(values, valid, [1.0, 2.0, 3.0])
    assert equal == pytest.approx(3.0)
    assert weighted == pytest.approx(20 / 6)

    config = gated.default_training_config()
    config["transition_horizon_loss_weights"] = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="transition_horizon_loss_weights"):
        gated._validate_config(config)


def test_transition_gated_model_has_no_trainable_persistent_expert(absolute_transition_data):
    config = gated.default_training_config()
    config.update(
        width=12,
        graph_width=8,
        graph_layers=1,
        graph_heads=2,
        graph_dropout=0.0,
        skill_dropout=0.0,
        tcn_dilations=[1, 2, 4],
        batch_size=8,
        evaluation_batch_size=32,
        precision="fp32",
        evaluation_precision="fp32",
        fused_adamw=False,
        cpu_threads=1,
    )
    gated._validate_config(config)
    model = gated.make_model(config, absolute_transition_data)
    assert not hasattr(model, "motion_sections")
    assert not hasattr(model, "skill_sections")
    assert not model.trainable_persistent_expert
    assert not any("persistent" in name for name, _ in model.named_parameters())
    assert model.horizon_embedding.num_embeddings == len(joint.HORIZONS)

    training = absolute_transition_data.indices["train"]
    changed = training[(absolute_transition_data.transition_targets[training] == 1).any(axis=1)]
    assert len(changed)
    ids = np.concatenate((changed[:4], training[:8]))[:8]
    batch = gated.skill_batch(absolute_transition_data, ids)
    assert batch["current_skill_targets"].dtype == torch.long
    outputs = model(batch["inputs"])
    assert outputs["skill_log_probs"].shape == (
        len(ids),
        len(joint.HORIZONS),
        len(absolute_transition_data.classes),
    )
    assert outputs["current_skill_log_probs"].shape == (
        len(ids),
        len(absolute_transition_data.classes),
    )
    torch.testing.assert_close(
        outputs["skill_log_probs"].exp().sum(-1),
        torch.ones(len(ids), len(joint.HORIZONS)),
        atol=1e-5,
        rtol=1e-5,
    )

    class_state = gated.baseline.fit_effective_number_weighting(
        absolute_transition_data, config
    )
    losses = gated.skill_data_loss(
        outputs,
        batch,
        config,
        gnn.hierarchy_mapping_tensors(
            absolute_transition_data.manifest["skill_hierarchy"], "cpu"
        ),
        gated.baseline._class_weight_tensor(class_state, "cpu"),
    )
    assert losses["current_skill"] > 0
    assert losses["destination_skill"] > 0
    losses["total"].backward()
    assert model.current_family_head[-1].weight.grad.abs().sum() > 0
    assert model.destination_family_head[-1].weight.grad.abs().sum() > 0
    assert model.transition_gate[-1].weight.grad.abs().sum() > 0
    assert model.shared_temporal.blocks[0].convolutions[0].weight.grad.abs().sum() > 0


def test_gate_adapter_specialises_only_the_transition_path(absolute_transition_data):
    base_config = gated.default_training_config()
    base_config.update(
        width=12,
        graph_width=8,
        graph_layers=1,
        graph_heads=2,
        graph_dropout=0.0,
        skill_dropout=0.0,
        tcn_dilations=[1, 2, 4],
        batch_size=8,
        evaluation_batch_size=32,
        precision="fp32",
        evaluation_precision="fp32",
        fused_adamw=False,
        cpu_threads=1,
    )
    adapter_config = {
        **base_config,
        "architecture": gated.GATE_ADAPTER_ARCHITECTURE,
        "gate_adapter_width": 4,
        "gate_adapter_dilation": 8,
    }
    gated._validate_config(adapter_config)
    baseline_model = gated.make_model(base_config, absolute_transition_data)
    model = gated.make_model(adapter_config, absolute_transition_data)
    assert isinstance(model, gated.GateAdapterHorizonConditionedTransitionGatedSkillMoE)
    assert model.gate_adapter_width == 4
    assert model.gate_adapter_dilation == 8
    assert model.gate_adapter_temporal.receptive_field >= joint.HISTORY_STEPS
    assert sum(parameter.numel() for parameter in model.parameters()) > sum(
        parameter.numel() for parameter in baseline_model.parameters()
    )

    ids = absolute_transition_data.indices["train"][:8]
    batch = gated.skill_batch(absolute_transition_data, ids)
    outputs = model(batch["inputs"])
    assert outputs["transition_logits"].shape == (len(ids), len(joint.HORIZONS))
    assert outputs["destination_skill_log_probs"].shape == (
        len(ids),
        len(joint.HORIZONS),
        len(absolute_transition_data.classes),
    )
    outputs["transition_logits"].sum().backward()
    assert (
        model.gate_adapter_temporal.blocks[0].convolutions[0].weight.grad.abs().sum()
        > 0
    )
    assert model.destination_family_head[-1].weight.grad is None


def test_skill_only_notebook_is_clean_and_explicit():
    _assert_clean_notebook(
        ROOT / "notebooks/43_train_regularised_skill_only_absolute_bearing_three_tcns.ipynb",
        [
            '"trajectory_tcns": 0',
            '"natural_draw_weight": NATURAL_DRAW_WEIGHT',
            '"priority_draw_weight": PRIORITY_DRAW_WEIGHT',
            '"label_smoothing": LABEL_SMOOTHING',
            '"max_class_weight_ratio": MAX_CLASS_WEIGHT_RATIO',
            '"skill_dropout": SKILL_DROPOUT',
            '"weight_decay": WEIGHT_DECAY',
            '"transition_loss_weight": TRANSITION_LOSS_WEIGHT',
            "validation_rare_macro_f1",
            "progress_callback=epoch_output",
        ],
        [
            "no motion TCNs, motion heads",
            "effective-number class weights",
            "sampled without replacement within a pass",
            "validation macro-F1",
            "test split remains unopened",
        ],
    )


def test_transition_weighted_skill_only_notebook_is_clean_and_explicit():
    _assert_clean_notebook(
        ROOT
        / "notebooks/44_train_transition_weighted_skill_only_absolute_bearing_three_tcns.ipynb",
        [
            "BVR_SKILL_ONLY_CHANGED_SKILL_LOSS_WEIGHT",
            '"changed_skill_loss_weight": CHANGED_SKILL_LOSS_WEIGHT',
            "train_persistent_skill_loss",
            "train_changed_skill_loss",
            "validation_changed_skill_macro_f1",
            "final_transition_weighted_skill_metrics.png",
            "progress_callback=epoch_output",
        ],
        [
            "**skill-classification loss on examples whose endpoint",
            "default \\(\\lambda_{\\mathrm{change}}=2.5\\)",
            "Setting it to `1.0` exactly recovers notebook 43's skill loss",
            "controlled ablation of direct",
            "test split remains unopened",
        ],
    )


def test_transition_gated_moe_notebook_is_clean_and_explicit():
    _assert_clean_notebook(
        ROOT / "notebooks/45_train_horizon_conditioned_transition_gated_skill_moe.ipynb",
        [
            "BVR_SKILL_MOE_CHANGED_SKILL_LOSS_WEIGHT",
            "BVR_SKILL_MOE_GATE_HORIZON_WEIGHT_1S",
            "BVR_SKILL_MOE_GATE_HORIZON_WEIGHT_2S",
            "BVR_SKILL_MOE_GATE_HORIZON_WEIGHT_5S",
            '"current_skill_loss_weight": CURRENT_SKILL_LOSS_WEIGHT',
            '"destination_skill_loss_weight": DESTINATION_SKILL_LOSS_WEIGHT',
            '"transition_horizon_loss_weights": GATE_HORIZON_LOSS_WEIGHTS',
            '"selection_changed_weight": SELECTION_CHANGED_WEIGHT',
            '"trainable_persistent_experts": 0',
            "train_current_skill_loss",
            "train_destination_skill_loss",
            "validation_selection_score",
            "final_transition_gated_moe_skill_metrics.png",
            "progress_callback=epoch_output",
        ],
        [
            "trainable persistent-skill expert is deliberately",
            "copies a learned current-target-skill distribution",
            "p(S_{t+h})=(1-q_h)p_0",
            "single shared causal TCN",
            "test split remains unopened",
        ],
    )


def test_60_20_20_transition_gated_moe_notebook_is_clean_and_explicit():
    _assert_clean_notebook(
        ROOT
        / "notebooks/48_train_60_20_20_horizon_conditioned_transition_gated_skill_moe.ipynb",
        [
            'DATA_ROOT = ROOT / "artifacts/joint_motion_skill_60_20_20"',
            "Notebook 47 receipt not found",
            "Notebook-47 prepared data changed",
            'EXPECTED_SPLIT_FRACTIONS = {"train": 0.6, "test": 0.2, "validation": 0.2}',
            '"dataset_split_fractions": actual_split_fractions',
            "BVR_JOINT_ABSOLUTE_BEARING_TRANSITION_FORECAST_DATA",
            '"transition_horizon_loss_weights": GATE_HORIZON_LOSS_WEIGHTS',
            "progress_callback=epoch_output",
        ],
        [
            "notebook-47 counterpart to notebook 45",
            "sealed test partition is reserved for the final evaluation",
            "single shared causal TCN",
            "test split remains unopened",
        ],
    )


def test_combined_60_20_20_transition_gated_moe_notebook_is_clean_and_explicit():
    _assert_clean_notebook(
        ROOT
        / "notebooks/50_train_combined_60_20_20_horizon_conditioned_transition_gated_skill_moe.ipynb",
        [
            'DATA_ROOT = ROOT / "artifacts/joint_motion_skill_combined_60_20_20"',
            "Notebook 49 receipt not found",
            "Notebook-49 prepared data changed",
            'supplement.get("selection_policy") != "required_skill_presence"',
            'supplement.get("assignment") != "train only"',
            'held_out_sources != {"natural"}',
            '"training_supplement_physical_flights": supplement["physical_flights"]',
            '"transition_horizon_loss_weights": GATE_HORIZON_LOSS_WEIGHTS',
            "progress_callback=epoch_output",
        ],
        [
            "notebook-49 counterpart to notebook 48",
            "sealed final test contain natural-distribution flights only",
            "single shared causal TCN",
            "test split remains unopened",
        ],
    )


def test_gate_adapter_transition_gated_moe_notebook_is_clean_and_explicit():
    _assert_clean_notebook(
        ROOT
        / "notebooks/51_train_combined_60_20_20_transition_gated_skill_moe_gate_adapter.ipynb",
        [
            "GATE_ADAPTER_ARCHITECTURE as ARCHITECTURE",
            "GATE_ADAPTER_MODEL_CONTRACT as MODEL_CONTRACT",
            "gate_adapter_training_config",
            "BVR_SKILL_MOE_GATE_ADAPTER_WIDTH",
            "BVR_SKILL_MOE_GATE_ADAPTER_DILATION",
            '"gate_adapter_width": GATE_ADAPTER_WIDTH',
            '"gate_adapter_dilation": GATE_ADAPTER_DILATION',
            '"gate_adapter_tcns": 1',
            "preview.gate_adapter_temporal.receptive_field",
            "progress_callback=epoch_output",
        ],
        [
            "controlled architectural ablation of notebook 50",
            "used only by the transition gate",
            "Conv1d(64, 64, kernel_size=3, dilation=8)",
            "No adapter output enters the current-skill, destination, or intent heads",
            "test split remains unopened",
        ],
    )


def test_skill_only_training_selects_on_validation(absolute_transition_data, tmp_path):
    config = skill_only.default_training_config()
    config.update(
        width=12,
        graph_width=8,
        graph_layers=1,
        graph_heads=2,
        graph_dropout=0.0,
        skill_dropout=0.0,
        tcn_dilations=[1, 2, 4],
        epochs=1,
        batch_size=8,
        evaluation_batch_size=32,
        evaluation_interval=1,
        precision="fp32",
        evaluation_precision="fp32",
        fused_adamw=False,
        cpu_threads=1,
        early_stopping_min_epochs=1,
        early_stopping_patience=1,
    )
    run = tmp_path / "skill-only-run"
    history = skill_only.train_model(
        absolute_transition_data,
        run,
        config,
        device="cpu",
    )
    assert np.isfinite(history.validation_rare_macro_f1).all()
    metadata = joint.read_json(run / "run.json")
    assert metadata["model_contract"] == skill_only.MODEL_CONTRACT
    assert "validation macro-F1" in metadata["selection"]
    assert not joint.read_json(run / "training_status.json")["test_accessed"]
    assert not list((run / "epochs").glob("*motion*"))

    results = skill_only.final_evaluation(
        absolute_transition_data,
        run,
        device="cpu",
        batch_size=32,
    )
    assert set(results) == {"skill", "per_class", "transition", "conditioned_skill"}
    assert joint.read_json(run / "training_status.json")["test_accessed"]
    with np.load(run / "predictions_test.npz") as predictions:
        assert "motion_prediction" not in predictions
        assert predictions["skill_probabilities"].shape[1:] == (
            3,
            len(absolute_transition_data.classes),
        )


def test_gate_adapter_training_writes_and_reloads_its_contract(
    absolute_transition_data, tmp_path
):
    config = gated.gate_adapter_training_config()
    config.update(
        width=12,
        graph_width=8,
        graph_layers=1,
        graph_heads=2,
        graph_dropout=0.0,
        skill_dropout=0.0,
        tcn_dilations=[1, 2, 4],
        gate_adapter_width=4,
        gate_adapter_dilation=8,
        epochs=1,
        batch_size=8,
        evaluation_batch_size=32,
        evaluation_interval=1,
        precision="fp32",
        evaluation_precision="fp32",
        fused_adamw=False,
        cpu_threads=1,
        early_stopping_min_epochs=1,
        early_stopping_patience=1,
    )
    run = tmp_path / "gate-adapter-run"
    history = gated.train_model(
        absolute_transition_data,
        run,
        config,
        device="cpu",
    )
    assert np.isfinite(history.validation_selection_score).all()
    metadata = joint.read_json(run / "run.json")
    assert metadata["architecture"] == gated.GATE_ADAPTER_ARCHITECTURE
    assert metadata["model_contract"] == gated.GATE_ADAPTER_MODEL_CONTRACT
    assert metadata["model"]["gate_adapter_width"] == 4
    assert metadata["model"]["gate_adapter_dilation"] == 8
    assert metadata["mixture"]["gate_temporal_adapter"]["horizon_fusion"] == "gate-specific"
    restored, checkpoint = gated.load_selected_model(
        absolute_transition_data, run, device="cpu"
    )
    assert isinstance(restored, gated.GateAdapterHorizonConditionedTransitionGatedSkillMoE)
    assert checkpoint["model_contract"] == gated.GATE_ADAPTER_MODEL_CONTRACT
