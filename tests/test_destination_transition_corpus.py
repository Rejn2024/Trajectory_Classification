"""Transition-only corpus filtering and notebook contracts without Torch."""

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from bvr_behavior_prediction.forecasting.destination_transition_corpus import (
    HISTORY_STEPS,
    POLICY_FEATURES,
    DestinationTransitionWindowData,
    TransitionWindowTracker,
    compact_transition_shards,
    write_transition_shard,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import generate_destination_transition_corpus as generator


def _frame(value=0.0):
    return np.full(114, value, dtype=np.float32)


def test_tracker_keeps_only_exact_endpoint_transitions():
    tracker = TransitionWindowTracker("flight", "group", ["hold", "break"])
    for step in range(71):
        frame = _frame(step / 1000)
        tracker.add_frame(
            step,
            {"A01": frame, "B01": frame},
            {"A01": True, "B01": True},
        )
        if step % 10 == 0:
            tracker.record_decisions(
                step,
                {
                    "A01": "hold",
                    "B01": "break" if step >= 30 else "hold",
                },
            )
    windows = tracker.finish()
    assert len(windows) == 1
    window = windows[0]
    assert window["step"] == 20
    assert window["transition_targets"].tolist() == [1, 1, 1]
    assert window["window"].shape == (HISTORY_STEPS, 114)
    assert window["observer_skills"].shape == (HISTORY_STEPS,)


def test_tracker_discards_persistent_flight_and_invalid_future():
    tracker = TransitionWindowTracker("flight", "group", ["hold", "break"])
    for step in range(31):
        frame = _frame()
        alive = step < 25
        tracker.add_frame(
            step,
            {"A01": frame, "B01": frame},
            {"A01": alive, "B01": alive},
        )
        if step % 10 == 0 and alive:
            tracker.record_decisions(step, {"A01": "hold", "B01": "hold"})
    assert tracker.finish() == []


def test_transition_shard_contains_no_full_flight_tables(tmp_path):
    tracker = TransitionWindowTracker("flight", "group", ["hold", "break"])
    for step in range(71):
        frame = _frame()
        tracker.add_frame(
            step,
            {"A01": frame, "B01": frame},
            {"A01": True, "B01": True},
        )
        if step % 10 == 0:
            tracker.record_decisions(
                step,
                {"A01": "hold", "B01": "break" if step >= 30 else "hold"},
            )
    path = tmp_path / "flight.npz"
    summary = write_transition_shard(path, tracker.finish(), ["hold", "break"])
    assert summary["windows"] == 1
    with np.load(path, allow_pickle=False) as shard:
        assert shard["windows"].shape == (1, HISTORY_STEPS, POLICY_FEATURES)
        assert set(shard.files) == {
            "windows",
            "observer_skills",
            "skill_targets",
            "transition_targets",
            "current_target_skills",
            "episode_id",
            "scenario_group",
            "observer_id",
            "target_id",
            "step",
            "time_s",
        }


def test_shards_compact_to_mmap_training_contract_and_are_removed(tmp_path):
    classes, _ = generator.base._skill_metadata()
    persistent, changed = classes[:2]
    tracker = TransitionWindowTracker("flight", "group", classes)
    for step in range(71):
        frame = _frame()
        tracker.add_frame(
            step,
            {"A01": frame, "B01": frame},
            {"A01": True, "B01": True},
        )
        if step % 10 == 0:
            tracker.record_decisions(
                step,
                {"A01": persistent, "B01": changed if step >= 30 else persistent},
            )
    write_transition_shard(tmp_path / "shards/flight.npz", tracker.finish(), classes)
    manifest = compact_transition_shards(
        tmp_path,
        classes,
        {"attempted_flights_completed": 1, "retained_physical_flights": 1},
    )
    data = DestinationTransitionWindowData(tmp_path)
    assert manifest["counts"]["windows"] == 1
    assert not (tmp_path / "shards").exists()
    assert data.history([0]).shape == (1, HISTORY_STEPS, POLICY_FEATURES + len(classes))
    assert data.samples.loc[0, "episode_id"] == "flight"
    assert data.indices["train"].tolist() == [0]


def test_generator_enforces_hard_attempt_and_time_limits():
    generator.validate_limits(12, 20_000, 300, 300)
    with pytest.raises(ValueError, match="max_attempted_flights"):
        generator.validate_limits(12, 20_001, 300, 300)
    with pytest.raises(ValueError, match="max_hours"):
        generator.validate_limits(12.01, 20_000, 300, 300)


@pytest.mark.parametrize(
    ("name", "must_be_clean"),
    (
        ("52_generate_destination_transition_window_corpus.ipynb", False),
        ("53_finetune_destination_expert_transition_corpus.ipynb", True),
        ("54_finetune_joint_gate_destination_adapters.ipynb", True),
    ),
)
def test_destination_notebooks_are_syntactically_valid_and_training_notebooks_are_clean(
    name, must_be_clean
):
    notebook = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf8"))
    assert notebook["nbformat"] == 4
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            if must_be_clean:
                assert cell["execution_count"] is None and cell["outputs"] == []
            ast.parse("".join(cell["source"]), filename=f"{name}:cell-{index}")


def test_finetuning_notebook_freezes_general_model_and_uses_natural_validation():
    notebook = json.loads(
        (ROOT / "notebooks/53_finetune_destination_expert_transition_corpus.ipynb").read_text(
            encoding="utf8"
        )
    )
    source = "".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "fit_destination_expert" in source
    assert "targeted_draw_weight" in source
    assert "natural_transition_draw_weight" in source
    assert "destination_horizon_loss_weights" in source
    assert "epoch zero reproduces" in source
    assert "Validation must remain natural-distribution only" in source


def test_joint_adapter_notebook_uses_mild_bce_and_guarded_natural_validation():
    notebook = json.loads(
        (ROOT / "notebooks/54_finetune_joint_gate_destination_adapters.ipynb").read_text(
            encoding="utf8"
        )
    )
    source = "".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "fit_joint_adapters" in source
    assert '"BVR_JOINT_ADAPTER_BCE_POSITIVE_1S", "3.0"' in source
    assert '"BVR_JOINT_ADAPTER_BCE_POSITIVE_2S", "2.5"' in source
    assert '"BVR_JOINT_ADAPTER_BCE_POSITIVE_5S", "1.5"' in source
    assert "natural_draw_weight" in source
    assert "priority_draw_weight" in source
    assert "targeted_draw_weight" in source
    assert "persistent_f1_max_drop" in source
    assert "overall_nll_max_increase" in source
    assert "calibrate_gate" in source
    assert "Validation must remain natural-distribution only" in source
    assert "importlib.reload(joint_adapter_finetuning)" in source
    assert "validate_categorical_batch_dtypes" in source


def test_joint_adapter_promotes_compact_categorical_targets_before_torch_indexing():
    source = (ROOT / "bvr_behavior_prediction/forecasting/joint_adapter_finetuning.py").read_text(
        encoding="utf8"
    )
    batch_source = source.split("def _batch(data, ids, device):", 1)[1].split(
        "\ndef _equal_horizon", 1
    )[0]
    assert "np.asarray(data.skill_targets[ids], dtype=np.int64)" in batch_source
    assert "np.asarray(data.transition_targets[ids], dtype=np.int64)" in batch_source
    calibration_source = source.split("def calibrate_gate(", 1)[1].split(
        "\ndef load_finetuned_model", 1
    )[0]
    assert "np.asarray(natural_data.transition_targets[ids], dtype=np.int64)" in calibration_source
