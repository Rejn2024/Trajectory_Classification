"""Joint motion and hierarchical-skill preparation from notebook 32."""

import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from bvr_behavior_prediction.forecasting import absolute_bearing_transition_forecasting as absolute
from bvr_behavior_prediction.forecasting import joint_forecasting as joint
from bvr_behavior_prediction.forecasting import training_corpus_augmentation as augmentation
from bvr_behavior_prediction.forecasting import transition_forecasting as transition
from bvr_behavior_prediction.rl.observation_features import observation_feature_schema

ROOT = Path(__file__).resolve().parents[1]


def _physical_tracks(frames=90):
    time_s = np.arange(frames) * joint.DT
    a_position = np.column_stack((1000 + 210 * time_s, 300 + 10 * time_s, 7000 + time_s))
    b_position = np.column_stack((9000 + 180 * time_s, -1200 + 25 * time_s, 7600 + 2 * time_s))
    a_velocity = np.tile([210.0, 10.0, 1.0], (frames, 1))
    b_velocity = np.tile([180.0, 25.0, 2.0], (frames, 1))
    return {
        "A01": (a_position, a_velocity),
        "B01": (b_position, b_velocity),
    }


def _perspective(episode_id, side, frames=90, marker=0.0):
    state = _physical_tracks(frames)
    target_side = "B01" if side == "A01" else "A01"
    own_position, own_velocity = state[side]
    target_position, target_velocity = state[target_side]
    raw = np.zeros((frames, joint.POLICY_FEATURES), dtype=np.float32)
    raw[:, :3] = own_position / [50000, 50000, 10000]
    raw[:, 3:6] = own_velocity / 600
    raw[:, 6] = own_position[:, 2] / 10000
    relative_position = target_position - own_position
    relative_velocity = target_velocity - own_velocity
    raw[:, 9:12] = relative_position / [50000, 50000, 10000]
    raw[:, 12:15] = relative_velocity / 600
    raw[:, 15] = np.linalg.norm(relative_position, axis=1) / 50000
    raw[:, -1] = marker
    observations = pd.DataFrame(raw, columns=joint.POLICY_COLUMNS)
    tracks = pd.DataFrame(
        np.column_stack((own_position, own_velocity, target_position, target_velocity)),
        columns=joint.STATE_COLUMNS,
    )
    for frame in (observations, tracks):
        frame.insert(0, "time_s", np.arange(frames) * joint.DT)
        frame.insert(0, "step", np.arange(frames))
        frame.insert(0, "episode_id", episode_id)
    tracks["observer_alive"] = True
    tracks["target_alive"] = True
    tracks["observer_launches"] = 0
    tracks["target_launches"] = 0
    tracks["observer_missiles_remaining"] = 6
    tracks["target_missiles_remaining"] = 6
    tracks["observer_incoming_missiles"] = 0
    tracks["target_incoming_missiles"] = 0
    return observations, tracks


def _decisions(episode_id, side, classes, frames=90, offset=0):
    steps = np.arange(0, frames - 1, joint.DECISION_STEPS)
    indices = (np.arange(len(steps)) + offset) % len(classes)
    return pd.DataFrame(
        {
            "episode_id": episode_id,
            "aircraft_id": side,
            "step": steps,
            "time_s": steps * joint.DT,
            "skill": [classes[index] for index in indices],
            "skill_index": indices,
            "skill_one_hot": [
                [int(class_index == index) for class_index in range(len(classes))]
                for index in indices
            ],
            "parameters_json": "{}",
            "parameter_vector_json": "[]",
            "history_start_step": np.maximum(0, steps - joint.HISTORY_STEPS + 1),
            "history_end_step": steps,
            "policy_history_sha256": "fixture",
        }
    )


def _write_parquet(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")


def _corpus(tmp_path, flights=6):
    corpus = tmp_path / "nn-duels-current" / "0001"
    classes = joint.catalogue(ROOT)
    cases, episode_rows = [], []
    for index in range(flights):
        episode_id = f"nn_fixture_{index:05d}"
        scenario_group = f"group_{index:05d}"
        pilots = {"A01": f"pilot_{index % 3:03d}", "B01": f"pilot_{(index + 1) % 3:03d}"}
        cases.append(
            {
                "episode_id": episode_id,
                "scenario_group": scenario_group,
                "seed": 1000 + index,
                "pilots": pilots,
                "scenario": {
                    "range_m": 10000 + index * 1000,
                    "blue_altitude_m": 7000,
                    "red_altitude_m": 7500,
                },
            }
        )
        episode_rows.append(
            {
                "episode_id": episode_id,
                "scenario_group": scenario_group,
                "seed": 1000 + index,
                "pilot_A01": pilots["A01"],
                "pilot_B01": pilots["B01"],
                "frames": 90,
                "duration_s": 8.9,
            }
        )
        for side_index, side in enumerate(joint.SIDES):
            observations, tracks = _perspective(episode_id, side, marker=float(index + side_index))
            decisions = _decisions(episode_id, side, classes, offset=index + 2 * side_index)
            _write_parquet(corpus / side / "observations" / f"{episode_id}.parquet", observations)
            _write_parquet(corpus / side / "tracks" / f"{episode_id}.parquet", tracks)
            _write_parquet(corpus / side / "target_decisions" / f"{episode_id}.parquet", decisions)
    config = {
        "schema_version": joint.SOURCE_SCHEMA_VERSION,
        "observation_size": joint.POLICY_FEATURES,
        "sample_interval_s": joint.DT,
        "decision_interval_s": 1.0,
        "history_steps": joint.HISTORY_STEPS,
        "flights": flights,
        "skill_catalogue": classes,
        "cases": cases,
    }
    schema = {
        "schema_version": joint.SOURCE_SCHEMA_VERSION,
        "observation_columns": list(joint.POLICY_COLUMNS),
        "features": observation_feature_schema(joint.POLICY_FEATURES),
    }
    joint.write_json(corpus / "config.json", config)
    joint.write_json(corpus / "schema.json", schema)
    joint.write_json(
        corpus / "skill_catalogue.json",
        {"version": "fixture", "classes": classes, "skills": {}, "parameter_names": []},
    )
    _write_parquet(corpus / "episodes.parquet", pd.DataFrame(episode_rows))
    files = {
        path.relative_to(corpus).as_posix(): joint.sha256(path)
        for path in sorted(corpus.rglob("*"))
        if path.is_file()
    }
    joint.write_json(
        corpus / "manifest.json",
        {
            "complete": True,
            "schema_version": joint.SOURCE_SCHEMA_VERSION,
            "observation_size": joint.POLICY_FEATURES,
            "physical_flights": flights,
            "perspective_episodes": 2 * flights,
            "files": files,
        },
    )
    return corpus


def test_exact_motion_opponent_skill_and_causal_observer_skill():
    classes = joint.catalogue(ROOT)
    observations, tracks = _perspective("episode", "A01")
    own = _decisions("episode", "A01", classes, offset=0)
    opponent = _decisions("episode", "B01", classes, offset=2)
    values = joint.episode_examples(observations, tracks, own, opponent, classes, "A01", "B01")
    raw, observer_skills, ends, target, residual, valid, baseline, skill = values
    assert raw.shape == (90, joint.POLICY_FEATURES)
    assert ends[0] == 20
    assert valid[0].tolist() == [True, True, True]
    future = ends[0] + joint.HORIZON_STEPS
    expected = tracks.loc[
        future, [f"target_{field}" for field in ("x", "y", "z", "vx", "vy", "vz")]
    ].to_numpy(copy=True)
    expected -= tracks.loc[
        future, [f"observer_{field}" for field in ("x", "y", "z", "vx", "vy", "vz")]
    ].to_numpy()
    np.testing.assert_allclose(target[0], expected, atol=1e-3)
    np.testing.assert_allclose(target[valid], (baseline + residual)[valid], atol=1e-3)
    opponent_by_step = opponent.set_index("step").skill_index
    np.testing.assert_array_equal(skill[0], opponent_by_step.loc[future].to_numpy(dtype=np.int64))
    assert observer_skills[0] == own.iloc[0].skill_index
    assert observer_skills[9] == own.iloc[0].skill_index
    assert observer_skills[10] == own.iloc[1].skill_index

    changed = observations.copy()
    changed.loc[ends[0] + 1 :, "obs_113"] = 999
    changed_values = joint.episode_examples(changed, tracks, own, opponent, classes, "A01", "B01")
    np.testing.assert_array_equal(changed_values[2], ends)
    np.testing.assert_array_equal(changed_values[3], target)
    np.testing.assert_array_equal(
        changed_values[0][ends[0] - joint.HISTORY_STEPS + 1 : ends[0] + 1],
        raw[ends[0] - joint.HISTORY_STEPS + 1 : ends[0] + 1],
    )


def test_skill_targets_support_pandas_copy_on_write():
    classes = joint.catalogue(ROOT)
    _, tracks = _perspective("episode", "A01")
    opponent = _decisions("episode", "B01", classes, offset=2)

    if int(pd.__version__.partition(".")[0]) < 3:
        with pd.option_context("mode.copy_on_write", True):
            targets = joint._aligned_targets(tracks, opponent, classes)
    else:
        targets = joint._aligned_targets(tracks, opponent, classes)
    _, _, _, valid, _, skill = targets

    assert skill.flags.writeable
    assert (~valid).any()
    assert np.all(skill[~valid] == -1)


def test_configurable_split_fractions_use_largest_remainders():
    np.testing.assert_array_equal(joint._split_counts(10, (0.6, 0.2, 0.2)), [6, 2, 2])
    np.testing.assert_array_equal(joint._split_counts(6, (0.4, 0.3, 0.3)), [2, 2, 2])
    with np.testing.assert_raises(ValueError):
        joint.validate_split_fractions((0.6, 0.2, 0.3))
    with np.testing.assert_raises(ValueError):
        joint.validate_split_fractions((0.8, 0.2, 0.0))


def test_prepare_grouped_joint_dataset_and_reload(tmp_path):
    corpus = _corpus(tmp_path)
    assert joint.discover_corpus(ROOT, corpus.parent) == corpus
    analysis = joint.analyze_corpus(ROOT, corpus)
    output = tmp_path / "prepared"
    manifest = joint.prepare_dataset(ROOT, output, corpus, analysis=analysis)
    data = joint.JointForecastData(output)

    assert manifest["data_contract"] == joint.DATA_CONTRACT
    assert manifest["source_schema_version"] == joint.SOURCE_SCHEMA_VERSION
    assert data.features.shape[1] == joint.POLICY_FEATURES
    assert len(manifest["features"]) == joint.POLICY_FEATURES + len(data.classes)
    assert data.motion_targets.shape[1:] == (3, 6)
    assert data.skill_targets.shape[1:] == (3,)
    assert all(len(data.indices[split]) for split in joint.SPLITS)
    assignments = pd.read_csv(output / "split_assignments.csv")
    assert assignments.groupby("episode_id").observer_id.nunique().eq(2).all()
    assert assignments.groupby("episode_id").split.nunique().eq(1).all()
    assert assignments.groupby("scenario_group").split.nunique().eq(1).all()
    assert (output / "motion_support_before_split.csv").is_file()
    assert (output / "skill_support_before_split.csv").is_file()
    assert (output / "family_support_by_split.csv").is_file()
    assert (output / "direction_support_by_split.csv").is_file()
    assert (output / "intent_support_by_split.csv").is_file()
    assert (output / "skill_group_support_by_split.csv").is_file()
    assert manifest["split_fractions"] == {"train": 0.4, "test": 0.3, "validation": 0.3}
    assert manifest["test_partition_policy"].startswith("held out")
    assert joint.nonoverlap_audit(data.samples)["verified"]
    raw = data.policy_history(data.indices["train"][:2], standardize=False)
    combined = data.history(data.indices["train"][:2], standardize=False)
    assert raw.shape == (2, joint.HISTORY_STEPS, joint.POLICY_FEATURES)
    assert combined.shape == (
        2,
        joint.HISTORY_STEPS,
        joint.POLICY_FEATURES + len(data.classes),
    )
    np.testing.assert_array_equal(combined[..., : joint.POLICY_FEATURES], raw)
    np.testing.assert_array_equal(
        combined[..., joint.POLICY_FEATURES :].sum(axis=-1), np.ones((2, joint.HISTORY_STEPS))
    )


def test_automatic_discovery_does_not_select_a_rare_filtered_corpus(tmp_path, monkeypatch):
    natural = _corpus(tmp_path / "natural")
    selected = _corpus(tmp_path / "selected")
    selected_manifest = joint.read_json(selected / "manifest.json")
    selected_manifest["selection_policy"] = "required_skill_presence"
    joint.write_json(selected / "manifest.json", selected_manifest)
    newer = (natural / "manifest.json").stat().st_mtime + 10
    os.utime(selected / "manifest.json", (newer, newer))
    manifests = [natural / "manifest.json", selected / "manifest.json"]
    monkeypatch.setattr(joint, "_source_manifests", lambda root, source: manifests)

    assert joint.discover_corpus(ROOT) == natural.resolve()
    assert joint.discover_corpus(ROOT, selected) == selected.resolve()


def test_selected_corpus_augments_training_only_and_supports_transitions(tmp_path):
    natural = _corpus(tmp_path / "natural", flights=6)
    selected = _corpus(tmp_path / "selected", flights=3)
    selected_manifest = joint.read_json(selected / "manifest.json")
    selected_manifest["selection_policy"] = "required_skill_presence"
    selected_manifest["required_skills"] = ["notch_left"]
    joint.write_json(selected / "manifest.json", selected_manifest)

    natural_output = tmp_path / "natural-prepared"
    joint.prepare_dataset(
        ROOT,
        natural_output,
        natural,
        split_seed=261211,
        split_fractions=(0.6, 0.2, 0.2),
    )
    natural_data = joint.JointForecastData(natural_output)
    combined_output = tmp_path / "combined-prepared"
    manifest = augmentation.augment_training_dataset(
        ROOT,
        natural_output,
        combined_output,
        selected,
        split_seed=261211,
        chunk_size=17,
    )
    combined = joint.JointForecastData(combined_output)

    assert manifest["training_supplement"]["assignment"] == "train only"
    assert manifest["training_supplement"]["physical_flights"] == 3
    assert manifest["split_fractions"] == {"train": 0.6, "test": 0.2, "validation": 0.2}
    assert set(combined.samples.loc[combined.indices["test"], "source_corpus"]) == {"natural"}
    assert set(combined.samples.loc[combined.indices["validation"], "source_corpus"]) == {
        "natural"
    }
    supplement = combined.samples.source_corpus.eq("notebook_46_supplement")
    assert supplement.any()
    assert combined.samples.loc[supplement, "split"].eq("train").all()
    assert len(combined.indices["test"]) == len(natural_data.indices["test"])
    assert len(combined.indices["validation"]) == len(natural_data.indices["validation"])
    assert not (
        set(combined.samples.loc[combined.indices["train"], "scenario_group"])
        & set(combined.samples.loc[combined.indices["test"], "scenario_group"])
    )

    transition_output = tmp_path / "combined-transition"
    transition.prepare_transition_dataset(ROOT, combined_output, transition_output)
    transition_data = transition.TransitionForecastData(transition_output)
    assert len(transition_data.samples) == len(combined.samples)
    assert (transition_data.priority_sampling_scores[transition_data.indices["test"]] == 0).all()
    assert (
        transition_data.priority_sampling_scores[transition_data.indices["validation"]] == 0
    ).all()

    absolute_output = tmp_path / "combined-absolute"
    absolute.prepare_absolute_bearing_dataset(
        transition_output, absolute_output, chunk_size=17
    )
    absolute_data = absolute.AbsoluteBearingTransitionForecastData(absolute_output)
    assert absolute_data.manifest["training_supplement"]["assignment"] == "train only"
    assert set(absolute_data.samples.loc[absolute_data.indices["test"], "source_corpus"]) == {
        "natural"
    }


def test_notebook_33_is_clean_and_compiles():
    notebook = json.loads(
        (ROOT / "notebooks/33_prepare_joint_relative_motion_skill_forecasting.ipynb").read_text()
    )
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    assert "BVR_JOINT_FORECAST_CORPUS" in source
    assert "prepare_dataset" in source and "JointForecastData" in source
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["execution_count"] is None
            assert not cell["outputs"]


def test_notebook_47_uses_grouped_60_20_20_preparation_and_compiles():
    notebook = json.loads(
        (
            ROOT
            / "notebooks/47_prepare_60_20_20_absolute_bearing_transition_forecasting.ipynb"
        ).read_text()
    )
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert "0.6,0.2,0.2" in source
    assert "split_fractions=SPLIT_FRACTIONS" in source
    assert "scenario_skill_support" in source
    assert "prepare_transition_dataset" in source
    assert "prepare_absolute_bearing_dataset" in source
    assert "BVR_JOINT_ABSOLUTE_BEARING_TRANSITION_FORECAST_DATA" in source
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["execution_count"] is None
            assert not cell["outputs"]


def test_notebook_49_combines_selected_training_data_without_heldout_leakage():
    notebook = json.loads(
        (
            ROOT
            / "notebooks/49_prepare_combined_60_20_20_absolute_bearing_transition_forecasting.ipynb"
        ).read_text()
    )
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    for required in (
        "BVR_COMBINED_60_20_20_NATURAL_CORPUS",
        "BVR_COMBINED_60_20_20_RARE_CORPUS",
        "augment_training_dataset",
        "COMBINED_BASE_OUTPUT",
        "prepare_transition_dataset",
        "prepare_absolute_bearing_dataset",
        "notebook_46_supplement",
        "notebook_50_data",
    ):
        assert required in source
    assert "every notebook-46 flight is then added to training only" in markdown
    assert "Validation and test contain natural flights only" in markdown
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["execution_count"] is None
            assert not cell["outputs"]
