"""Add a selected corpus to training without contaminating held-out partitions.

The natural corpus is prepared first with :func:`joint_forecasting.prepare_dataset`.
This module retains those train/test/validation assignments exactly, appends every
perspective from a separately selected corpus to training, and refits numerical
scaling on the resulting training histories.  Corpus-local identifiers are
namespaced in the prepared metadata so independently generated packages may reuse
episode or scenario names safely.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import joint_forecasting as joint

DATA_CONTRACT = joint.DATA_CONTRACT
SUPPLEMENT_SELECTION_POLICY = "required_skill_presence"


def _resolved_source(root, source):
    source = Path(source).expanduser()
    return source.resolve() if source.is_absolute() else (Path(root).resolve() / source).resolve()


def _copy_memmap(source, destination, *, chunk_size):
    for start in range(0, len(source), chunk_size):
        stop = min(start + chunk_size, len(source))
        destination[start:stop] = source[start:stop]


def _training_feature_moments(features, anchors, *, chunk_size):
    feature_sum = np.zeros(joint.POLICY_FEATURES, dtype=np.float64)
    feature_square_sum = np.zeros(joint.POLICY_FEATURES, dtype=np.float64)
    offsets = np.arange(1 - joint.HISTORY_STEPS, 1, dtype=np.int64)
    frame_count = 0
    for start in range(0, len(anchors), chunk_size):
        stop = min(start + chunk_size, len(anchors))
        steps = (anchors[start:stop, None] + offsets).reshape(-1)
        values = np.asarray(features[steps], dtype=np.float64)
        feature_sum += values.sum(axis=0)
        feature_square_sum += np.square(values).sum(axis=0)
        frame_count += len(values)
    if not frame_count:
        raise ValueError("Combined dataset contains no retained training histories")
    mean = feature_sum / frame_count
    std = np.maximum(
        np.sqrt(np.maximum(feature_square_sum / frame_count - np.square(mean), 0)),
        0.01,
    )
    return mean, std, frame_count


def _write_support_tables(output, samples, arrays, classes, hierarchy, intent):
    joint._skill_support(samples, arrays["skill_targets"], classes).to_csv(
        output / "skill_support_by_split.csv", index=False
    )
    joint._hierarchy_support(
        samples, arrays["family_targets"], hierarchy["families"], "family"
    ).to_csv(output / "family_support_by_split.csv", index=False)
    joint._hierarchy_support(
        samples, arrays["intent_targets"], intent["classes"], "intent"
    ).to_csv(output / "intent_support_by_split.csv", index=False)

    direction_rows = []
    for split in joint.SPLITS:
        ids = np.flatnonzero(samples.split.eq(split).to_numpy())
        for horizon, seconds in enumerate(joint.HORIZONS):
            for pair_index, family in enumerate(hierarchy["paired_families"]):
                in_pair = np.asarray(hierarchy["skill_to_pair"]) == pair_index
                family_mask = np.isin(
                    arrays["skill_targets"][ids, horizon], np.flatnonzero(in_pair)
                )
                for direction_index, direction in enumerate(hierarchy["directions"]):
                    direction_rows.append(
                        {
                            "split": split,
                            "horizon_s": float(seconds),
                            "family": family,
                            "direction": direction,
                            "windows": int(
                                (
                                    family_mask
                                    & (
                                        arrays["direction_targets"][ids, horizon]
                                        == direction_index
                                    )
                                ).sum()
                            ),
                        }
                    )
    pd.DataFrame(direction_rows).to_csv(
        output / "direction_support_by_split.csv", index=False
    )

    motion_rows = []
    for split in joint.SPLITS:
        selected = samples.split.eq(split).to_numpy()
        for horizon, seconds in enumerate(joint.HORIZONS):
            mask = selected & arrays["motion_valid"][:, horizon]
            motion_rows.append(
                {
                    "split": split,
                    "horizon_s": float(seconds),
                    "windows": int(mask.sum()),
                    "physical_flights": int(samples.loc[mask, "episode_id"].nunique()),
                    "scenario_groups": int(samples.loc[mask, "scenario_group"].nunique()),
                }
            )
    pd.DataFrame(motion_rows).to_csv(output / "motion_support_by_split.csv", index=False)


def augment_training_dataset(
    root,
    base_directory,
    output,
    supplement_source,
    *,
    split_seed=None,
    chunk_size=65_536,
):
    """Append a notebook-46 corpus to training and preserve natural held-out data."""
    root = Path(root).resolve()
    output = Path(output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty augmented-data directory or reuse its manifest")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")

    base = joint.JointForecastData(base_directory)
    seed = int(base.manifest["split_seed"] if split_seed is None else split_seed)
    if seed != int(base.manifest["split_seed"]):
        raise ValueError("Augmentation seed must match the frozen natural-corpus split seed")

    (
        supplement,
        supplement_manifest,
        _,
        supplement_schema,
        classes,
        _supplement_physical,
        supplement_perspectives,
    ) = joint.source_index(root, supplement_source)
    if supplement_manifest.get("selection_policy") != SUPPLEMENT_SELECTION_POLICY:
        raise ValueError(
            "Training supplement must be a notebook-46 required-skill-presence corpus"
        )
    if classes != base.classes:
        raise ValueError("Natural and supplemental corpora use different skill catalogues")
    if supplement_schema.get("schema_version") != base.manifest.get("source_schema_version"):
        raise ValueError("Natural and supplemental corpora use different source schemas")

    supplement_digest = joint.sha256(supplement / "manifest.json")
    namespace = f"nb46_{supplement_digest[:12]}"
    output_episode = {
        episode_id: f"{namespace}__{episode_id}"
        for episode_id in supplement_perspectives.episode_id.unique()
    }
    output_group = {
        group: f"{namespace}__{group}"
        for group in supplement_perspectives.scenario_group.unique()
    }

    output.mkdir(parents=True)
    supplement_frames = int(supplement_perspectives.frames.sum())
    total_frames = len(base.features) + supplement_frames
    feature_array = np.lib.format.open_memmap(
        output / "features.npy",
        mode="w+",
        dtype="float32",
        shape=(total_frames, joint.POLICY_FEATURES),
    )
    observer_skill_array = np.lib.format.open_memmap(
        output / "observer_skills.npy",
        mode="w+",
        dtype="int16",
        shape=(total_frames,),
    )
    _copy_memmap(base.features, feature_array, chunk_size=chunk_size)
    _copy_memmap(base.observer_skills, observer_skill_array, chunk_size=chunk_size)

    arrays = {
        "anchors": [base.anchors],
        "motion_targets": [base.motion_targets],
        "motion_residuals": [base.motion_residuals],
        "motion_valid": [base.motion_valid],
        "constant_relative_velocity": [base.baseline],
        "skill_targets": [base.skill_targets],
    }
    samples = base.samples.copy()
    samples["source_corpus"] = "natural"
    samples["source_episode_id"] = samples.episode_id
    samples["source_scenario_group"] = samples.scenario_group

    supplement_samples = []
    sampling_rows = []
    offset = len(base.features)
    by_episode = supplement_perspectives.groupby("episode_id", sort=True)
    for source_episode_id, pair in by_episode:
        decisions = {
            side: joint._read_episode(
                supplement,
                supplement_manifest,
                source_episode_id,
                side,
                ("target_decisions",),
            )["target_decisions"]
            for side in joint.SIDES
        }
        for row in pair.sort_values("observer_id").itertuples():
            frames = joint._read_episode(
                supplement,
                supplement_manifest,
                source_episode_id,
                row.observer_id,
                ("observations", "tracks"),
            )
            values = joint.episode_examples(
                frames["observations"],
                frames["tracks"],
                decisions[row.observer_id],
                decisions[row.target_id],
                classes,
                row.observer_id,
                row.target_id,
            )
            (
                frame,
                observer_skills,
                ends,
                motion_target,
                motion_residual,
                motion_valid,
                baseline,
                skill_target,
            ) = values
            feature_array[offset : offset + len(frame)] = frame
            observer_skill_array[offset : offset + len(frame)] = observer_skills
            eligible = len(ends)
            prepared_episode_id = output_episode[source_episode_id]
            keep = joint.nonoverlapping_train_mask(
                ends, prepared_episode_id, row.observer_id, seed
            )
            ends, motion_target, motion_residual, motion_valid, baseline, skill_target = (
                item[keep]
                for item in (
                    ends,
                    motion_target,
                    motion_residual,
                    motion_valid,
                    baseline,
                    skill_target,
                )
            )
            sampling_rows.append(
                {
                    "episode_id": prepared_episode_id,
                    "source_episode_id": source_episode_id,
                    "observer_id": row.observer_id,
                    "split": "train",
                    "source_corpus": "notebook_46_supplement",
                    "eligible_windows": eligible,
                    "retained_windows": len(ends),
                    "dropped_windows": eligible - len(ends),
                }
            )
            arrays["anchors"].append(ends + offset)
            arrays["motion_targets"].append(motion_target)
            arrays["motion_residuals"].append(motion_residual)
            arrays["motion_valid"].append(motion_valid)
            arrays["constant_relative_velocity"].append(baseline)
            arrays["skill_targets"].append(skill_target)
            prepared_group = output_group[row.scenario_group]
            supplement_samples.extend(
                {
                    "episode_id": prepared_episode_id,
                    "observer_id": row.observer_id,
                    "target_id": row.target_id,
                    "pilot_id": row.pilot_id,
                    "target_pilot_id": row.target_pilot_id,
                    "scenario_group": prepared_group,
                    "split": "train",
                    "step": int(end),
                    "time_s": float(end * joint.DT),
                    "source_corpus": "notebook_46_supplement",
                    "source_episode_id": source_episode_id,
                    "source_scenario_group": row.scenario_group,
                }
                for end in ends
            )
            offset += len(frame)

    feature_array.flush()
    observer_skill_array.flush()
    if offset != total_frames:
        raise ValueError("Supplement traversal did not fill the allocated frame arrays")
    arrays = {name: np.concatenate(parts) for name, parts in arrays.items()}
    samples = pd.concat((samples, pd.DataFrame(supplement_samples)), ignore_index=True)
    if len(samples) != len(arrays["anchors"]):
        raise ValueError("Combined sample metadata and targets differ")

    hierarchy = joint.hierarchy_policy(classes)
    intent = joint.intent_policy(classes)
    arrays["family_targets"] = joint.map_intent_targets(
        arrays["skill_targets"], hierarchy["skill_to_family"]
    )
    arrays["direction_targets"] = joint.map_intent_targets(
        arrays["skill_targets"], hierarchy["skill_to_direction"]
    )
    arrays["intent_targets"] = joint.map_intent_targets(
        arrays["skill_targets"], intent["skill_to_intent"]
    )
    for name, values in arrays.items():
        np.save(output / f"{name}.npy", values)

    training = samples.split.eq("train").to_numpy()
    policy_mean, policy_std, training_feature_frames = _training_feature_moments(
        feature_array,
        arrays["anchors"][training],
        chunk_size=chunk_size,
    )
    target_scale = joint._fit_target_scale(
        arrays["motion_residuals"][training], arrays["motion_valid"][training]
    )
    del feature_array, observer_skill_array

    samples.to_parquet(output / "samples.parquet", index=False, compression="zstd")
    base_assignments = pd.read_csv(base.directory / "split_assignments.csv")
    base_assignments["source_corpus"] = "natural"
    base_assignments["source_episode_id"] = base_assignments.episode_id
    base_assignments["source_scenario_group"] = base_assignments.scenario_group
    supplement_assignments = supplement_perspectives.copy()
    supplement_assignments["source_corpus"] = "notebook_46_supplement"
    supplement_assignments["source_episode_id"] = supplement_assignments.episode_id
    supplement_assignments["source_scenario_group"] = supplement_assignments.scenario_group
    supplement_assignments["episode_id"] = supplement_assignments.episode_id.map(output_episode)
    supplement_assignments["scenario_group"] = supplement_assignments.scenario_group.map(
        output_group
    )
    supplement_assignments["split"] = "train"
    assignments = pd.concat(
        (base_assignments, supplement_assignments), ignore_index=True, sort=False
    )
    assignments.to_csv(output / "split_assignments.csv", index=False)

    base_sampling = pd.read_csv(base.directory / "window_sampling_audit.csv")
    base_sampling["source_corpus"] = "natural"
    pd.concat(
        (base_sampling, pd.DataFrame(sampling_rows)), ignore_index=True, sort=False
    ).to_csv(output / "window_sampling_audit.csv", index=False)

    scenario_splits = joint.read_json(base.directory / "scenario_splits.json")
    scenario_splits.update(
        {
            prepared: {
                "split": "train",
                "source_corpus": "notebook_46_supplement",
                "source_scenario_group": source_group,
            }
            for source_group, prepared in output_group.items()
        }
    )
    joint.write_json(output / "scenario_splits.json", scenario_splits)
    audit = joint.nonoverlap_audit(samples)
    joint.write_json(output / "nonoverlap_audit.json", audit)

    input_mean = np.concatenate((policy_mean, np.zeros(len(classes))))
    input_std = np.concatenate((policy_std, np.ones(len(classes))))
    joint.write_json(
        output / "scaling.json",
        {
            "policy_feature_mean": policy_mean.tolist(),
            "policy_feature_std": policy_std.tolist(),
            "input_mean": input_mean.tolist(),
            "input_std": input_std.tolist(),
            "target_residual_scale": target_scale.tolist(),
            "fitted_on": (
                "unique retained training-history frames and valid training motion targets "
                "from the natural and notebook-46 supplemental corpora only"
            ),
            "observer_skill_features": "catalogue one-hot; unscaled",
            "training_feature_frames": int(training_feature_frames),
        },
    )
    joint.write_json(output / "skill_hierarchy.json", hierarchy)
    joint.write_json(output / "intent_policy.json", intent)
    pd.read_csv(base.directory / "skill_target_mapping.csv").to_csv(
        output / "skill_target_mapping.csv", index=False
    )
    _write_support_tables(output, samples, arrays, classes, hierarchy, intent)

    provenance = assignments.groupby(["source_corpus", "split"], dropna=False).agg(
        perspective_episodes=("episode_id", "size"),
        physical_flights=("episode_id", "nunique"),
        scenario_groups=("scenario_group", "nunique"),
    )
    provenance.reset_index().to_csv(output / "corpus_provenance_by_split.csv", index=False)

    natural_source = _resolved_source(root, base.manifest["source"])
    summary = {
        **{key: value for key, value in base.manifest.items() if key != "files"},
        "source": str(natural_source),
        "source_manifest_sha256": base.manifest["source_manifest_sha256"],
        "source_physical_flights": int(
            base.manifest["source_physical_flights"]
            + supplement_manifest["physical_flights"]
        ),
        "source_perspective_episodes": int(
            base.manifest["source_perspective_episodes"]
            + supplement_manifest["perspective_episodes"]
        ),
        "source_corpora": {
            "natural": {
                "directory": str(natural_source),
                "manifest_sha256": base.manifest["source_manifest_sha256"],
                "selection_policy": "natural",
            },
            "notebook_46_supplement": {
                "directory": str(supplement),
                "manifest_sha256": supplement_digest,
                "selection_policy": supplement_manifest["selection_policy"],
            },
        },
        "training_supplement": {
            "source_corpus": "notebook_46_supplement",
            "selection_policy": supplement_manifest["selection_policy"],
            "physical_flights": int(supplement_manifest["physical_flights"]),
            "perspective_episodes": int(supplement_manifest["perspective_episodes"]),
            "assignment": "train only",
            "identifier_namespace": namespace,
        },
        "split_fraction_scope": "natural corpus physical flights only",
        "augmentation_source_sha256": joint.sha256(Path(__file__)),
        "test_partition_policy": (
            "held out natural-distribution flights only; excluded from scaling, weighting, "
            "minibatch sampling, checkpoint selection, and early stopping; access only during "
            "final model evaluation"
        ),
        "counts": {
            split: {
                "groups": int(
                    assignments.loc[assignments.split.eq(split), "scenario_group"].nunique()
                ),
                "perspective_episodes": int(assignments.split.eq(split).sum()),
                "physical_flights": int(
                    assignments.loc[assignments.split.eq(split), "episode_id"].nunique()
                ),
                "windows": int(samples.split.eq(split).sum()),
                "motion_valid_by_horizon": arrays["motion_valid"][samples.split.eq(split)]
                .sum(axis=0)
                .tolist(),
                "skill_labels_by_horizon": (
                    arrays["skill_targets"][samples.split.eq(split)] >= 0
                )
                .sum(axis=0)
                .tolist(),
            }
            for split in joint.SPLITS
        },
        "nonoverlap_audit": audit,
    }
    summary["files"] = {
        path.name: joint.sha256(path)
        for path in sorted(output.iterdir())
        if path.is_file()
    }
    joint.write_json(output / "manifest.json", summary)
    return summary
