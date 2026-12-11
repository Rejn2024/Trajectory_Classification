"""Transition-aware targets and training-only priority sampling metadata.

This module augments notebook-33 data without copying its large frame arrays.  It
recovers the opposing controller's skill at each forecast origin from the
hash-verified notebook-32 decision stream, derives binary transition labels, and
fits rare-skill priority scores using retained training labels only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .joint_forecasting import (
    HORIZONS,
    SPLITS,
    JointForecastData,
    read_json,
    sha256,
    verify_source,
    write_json,
)

DATA_CONTRACT = "nn-duel-radar-joint-motion-skill-transition-horizon-v1"


def _source_directory(root, base_manifest):
    source = Path(base_manifest["source"]).expanduser()
    return source.resolve() if source.is_absolute() else (Path(root).resolve() / source).resolve()


def _current_target_skills(root, base):
    current = np.full(len(base.samples), -1, dtype=np.int16)
    sources = base.manifest.get("source_corpora")
    if sources:
        required = {"source_corpus", "source_episode_id"}
        if not required.issubset(base.samples.columns):
            raise ValueError("Multi-corpus data is missing sample provenance columns")
        for source_name, records in base.samples.groupby("source_corpus", sort=True):
            if source_name not in sources:
                raise ValueError(f"Unknown sample source corpus: {source_name}")
            source = Path(sources[source_name]["directory"]).expanduser().resolve()
            source_manifest = read_json(source / "manifest.json")
            if sha256(source / "manifest.json") != sources[source_name]["manifest_sha256"]:
                raise ValueError(f"Source corpus manifest changed: {source_name}")
            for (episode_id, target_id), rows in records.groupby(
                ["source_episode_id", "target_id"], sort=True
            ):
                _fill_current_target_skills(
                    current,
                    base,
                    rows,
                    source,
                    source_manifest,
                    str(episode_id),
                    target_id,
                )
    else:
        source = _source_directory(root, base.manifest)
        source_manifest = read_json(source / "manifest.json")
        if sha256(source / "manifest.json") != base.manifest["source_manifest_sha256"]:
            raise ValueError("Source corpus manifest differs from notebook-33 preparation")
        for (episode_id, target_id), rows in base.samples.groupby(
            ["episode_id", "target_id"], sort=True
        ):
            _fill_current_target_skills(
                current,
                base,
                rows,
                source,
                source_manifest,
                episode_id,
                target_id,
            )
    if (current < 0).any():
        raise ValueError("Failed to recover every current target skill")
    return current


def _fill_current_target_skills(
    current, base, rows, source, source_manifest, episode_id, target_id
):
    relative = f"{target_id}/target_decisions/{episode_id}.parquet"
    verify_source(source, source_manifest, relative)
    decisions = pd.read_parquet(source / relative)
    if decisions.step.duplicated().any() or not decisions.skill.isin(base.classes).all():
        raise ValueError(f"Invalid target decision stream: {episode_id}/{target_id}")
    by_step = decisions.set_index("step").skill.map(
        {name: index for index, name in enumerate(base.classes)}
    )
    steps = base.samples.loc[rows.index, "step"].to_numpy(dtype=np.int64)
    labels = by_step.reindex(steps).to_numpy(dtype=np.float64)
    if np.isnan(labels).any():
        raise ValueError(f"Missing skill at a forecast origin: {episode_id}/{target_id}")
    current[rows.index.to_numpy()] = labels.astype(np.int16)


def _priority_metadata(base, transitions, rare_quantile, transition_boost, max_rarity_ratio):
    training = base.indices["train"]
    counts = np.zeros((len(HORIZONS), len(base.classes)), dtype=np.int64)
    rarity = np.zeros_like(counts, dtype=np.float64)
    rare_class = np.zeros_like(counts, dtype=bool)
    for horizon in range(len(HORIZONS)):
        labels = base.skill_targets[training, horizon]
        counts[horizon] = np.bincount(labels[labels >= 0], minlength=len(base.classes))
        present = counts[horizon] > 0
        if not present.any():
            raise ValueError(f"No training skill labels at +{HORIZONS[horizon]:g}s")
        threshold = np.quantile(counts[horizon, present], rare_quantile)
        rare_class[horizon, present] = counts[horizon, present] <= threshold
        rarity[horizon, present] = np.minimum(
            max_rarity_ratio,
            np.sqrt(counts[horizon, present].max() / counts[horizon, present]),
        )

    priority = np.zeros(len(base.samples), dtype=np.float64)
    rare_window = np.zeros(len(base.samples), dtype=bool)
    transition_window = (transitions == 1).any(axis=1)
    training_mask = np.zeros(len(base.samples), dtype=bool)
    training_mask[training] = True
    for sample in range(len(base.samples)):
        scores = []
        for horizon, label in enumerate(base.skill_targets[sample]):
            if label >= 0:
                scores.append(rarity[horizon, label])
                rare_window[sample] |= rare_class[horizon, label]
        if training_mask[sample] and (transition_window[sample] or rare_window[sample]):
            priority[sample] = max(scores, default=1.0)
            if transition_window[sample]:
                priority[sample] *= transition_boost
    if not (priority[training] > 0).any():
        raise ValueError("No transition or rare-skill training windows for priority sampling")
    return counts, rarity, rare_class, rare_window, transition_window, priority


def prepare_transition_dataset(
    root,
    base_directory,
    output,
    *,
    rare_quantile=0.25,
    transition_boost=2.0,
    max_rarity_ratio=20.0,
):
    """Write transition labels and mixed-minibatch metadata over notebook-33 data."""
    output = Path(output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty transition-data directory or reuse its manifest")
    for name, value in (
        ("rare_quantile", rare_quantile),
        ("transition_boost", transition_boost),
        ("max_rarity_ratio", max_rarity_ratio),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if not 0 <= rare_quantile <= 1:
        raise ValueError("rare_quantile must be between zero and one")
    if transition_boost <= 0 or max_rarity_ratio < 1:
        raise ValueError("transition_boost must be positive and max_rarity_ratio at least one")

    base = JointForecastData(base_directory)
    current = _current_target_skills(root, base)
    transitions = np.full(base.skill_targets.shape, -1, dtype=np.int8)
    valid = base.skill_targets >= 0
    transitions[valid] = (
        base.skill_targets[valid]
        != np.broadcast_to(current[:, None], base.skill_targets.shape)[valid]
    ).astype(np.int8)
    counts, rarity, rare_class, rare_window, transition_window, priority = _priority_metadata(
        base,
        transitions,
        float(rare_quantile),
        float(transition_boost),
        float(max_rarity_ratio),
    )

    output.mkdir(parents=True)
    np.save(output / "current_target_skills.npy", current)
    np.save(output / "transition_targets.npy", transitions)
    np.save(output / "priority_sampling_scores.npy", priority.astype(np.float32))
    pd.DataFrame(
        {
            "sample_id": np.arange(len(base.samples)),
            "split": base.samples.split,
            "has_transition": transition_window,
            "has_rare_skill": rare_window,
            "priority_sampling_score": priority,
        }
    ).to_parquet(output / "sampling_metadata.parquet", index=False, compression="zstd")

    support_rows = []
    pair_rows = []
    for split in SPLITS:
        ids = base.indices[split]
        for horizon, seconds in enumerate(HORIZONS):
            labels = transitions[ids, horizon]
            valid_labels = labels >= 0
            persistent_ids = ids[labels == 0]
            transition_ids = ids[labels == 1]
            support_rows.append(
                {
                    "split": split,
                    "horizon_s": float(seconds),
                    "valid_windows": int(valid_labels.sum()),
                    "persistent_windows": len(persistent_ids),
                    "transition_windows": len(transition_ids),
                    "persistent_physical_flights": int(
                        base.samples.iloc[persistent_ids].episode_id.nunique()
                    ),
                    "transition_physical_flights": int(
                        base.samples.iloc[transition_ids].episode_id.nunique()
                    ),
                    "persistent_scenario_groups": int(
                        base.samples.iloc[persistent_ids].scenario_group.nunique()
                    ),
                    "transition_scenario_groups": int(
                        base.samples.iloc[transition_ids].scenario_group.nunique()
                    ),
                    "transition_rate": float(labels[valid_labels].mean()),
                }
            )
            if len(transition_ids):
                pairs = pd.DataFrame(
                    {
                        "current_skill_index": current[transition_ids],
                        "destination_skill_index": base.skill_targets[
                            transition_ids, horizon
                        ],
                        "episode_id": base.samples.iloc[transition_ids].episode_id.to_numpy(),
                        "scenario_group": base.samples.iloc[
                            transition_ids
                        ].scenario_group.to_numpy(),
                    }
                )
                for (current_index, destination_index), rows in pairs.groupby(
                    ["current_skill_index", "destination_skill_index"], sort=True
                ):
                    pair_rows.append(
                        {
                            "split": split,
                            "horizon_s": float(seconds),
                            "current_skill": base.classes[int(current_index)],
                            "destination_skill": base.classes[int(destination_index)],
                            "windows": len(rows),
                            "physical_flights": int(rows.episode_id.nunique()),
                            "scenario_groups": int(rows.scenario_group.nunique()),
                        }
                    )
    pd.DataFrame(support_rows).to_csv(output / "transition_support_by_split.csv", index=False)
    pd.DataFrame(
        pair_rows,
        columns=(
            "split",
            "horizon_s",
            "current_skill",
            "destination_skill",
            "windows",
            "physical_flights",
            "scenario_groups",
        ),
    ).to_csv(output / "skill_transition_support_by_split.csv", index=False)

    manifest = {
        **{key: value for key, value in base.manifest.items() if key != "files"},
        "data_contract": DATA_CONTRACT,
        "base_directory": str(base.directory),
        "base_manifest_sha256": sha256(base.directory / "manifest.json"),
        "transition_source_sha256": sha256(__file__),
        "transition_target_contract": (
            "For each +1/+2/+5 second horizon, one iff the opposing controller's exact "
            "future catalogue skill differs from its exact skill at the forecast origin; "
            "missing future labels are -1"
        ),
        "transition_pair_support": {
            "file": "skill_transition_support_by_split.csv",
            "pair": "exact current target skill -> exact future destination skill",
            "independence_unit": "scenario_group / physical flight",
        },
        "priority_sampling": {
            "fitted_on": "retained training labels only",
            "rare_quantile": float(rare_quantile),
            "transition_boost": float(transition_boost),
            "max_rarity_ratio": float(max_rarity_ratio),
            "class_counts": counts.tolist(),
            "rarity_weights": rarity.tolist(),
            "rare_class_mask": rare_class.tolist(),
            "priority_training_windows": int((priority > 0).sum()),
            "transition_training_windows": int(transition_window[base.indices["train"]].sum()),
            "rare_skill_training_windows": int(rare_window[base.indices["train"]].sum()),
            "held_out_scores": "zero; test and validation retain their natural distributions",
        },
    }
    manifest["files"] = {
        path.name: sha256(path) for path in sorted(output.iterdir()) if path.is_file()
    }
    write_json(output / "manifest.json", manifest)
    return manifest


class TransitionForecastData(JointForecastData):
    """Notebook-33 data plus transition labels and training-only sampling scores."""

    def __init__(self, directory, base_directory=None):
        transition_directory = Path(directory).expanduser().resolve()
        manifest = read_json(transition_directory / "manifest.json")
        if manifest.get("data_contract") != DATA_CONTRACT:
            raise ValueError("Expected transition-aware joint forecasting data")
        for name, digest in manifest.get("files", {}).items():
            if sha256(transition_directory / name) != digest:
                raise ValueError(f"Prepared transition data changed: {name}")
        base_path = Path(base_directory or manifest["base_directory"]).expanduser().resolve()
        if sha256(base_path / "manifest.json") != manifest["base_manifest_sha256"]:
            raise ValueError("Base notebook-33 dataset changed after transition preparation")
        super().__init__(base_path)
        self.base_directory = self.directory
        self.directory = transition_directory
        self.manifest = manifest
        self.current_target_skills = np.load(transition_directory / "current_target_skills.npy")
        self.transition_targets = np.load(transition_directory / "transition_targets.npy")
        self.priority_sampling_scores = np.load(
            transition_directory / "priority_sampling_scores.npy"
        )
        expected = (len(self.samples), len(HORIZONS))
        if (
            self.current_target_skills.shape != (len(self.samples),)
            or (self.current_target_skills < 0).any()
            or (self.current_target_skills >= len(self.classes)).any()
            or self.transition_targets.shape != expected
            or self.priority_sampling_scores.shape != (len(self.samples),)
            or not np.isin(self.transition_targets, (-1, 0, 1)).all()
            or not np.isfinite(self.priority_sampling_scores).all()
            or (self.priority_sampling_scores < 0).any()
        ):
            raise ValueError("Transition target or sampling arrays have invalid shapes or values")
        valid = self.skill_targets >= 0
        expected_transition = np.full(expected, -1, dtype=np.int8)
        expected_transition[valid] = (
            self.skill_targets[valid]
            != np.broadcast_to(self.current_target_skills[:, None], expected)[valid]
        )
        if not np.array_equal(self.transition_targets, expected_transition):
            raise ValueError("Transition targets differ from current and future skills")
        held_out = np.r_[self.indices["test"], self.indices["validation"]]
        if (self.priority_sampling_scores[held_out] != 0).any():
            raise ValueError("Held-out examples must not receive sampling priority")

    def batch(self, ids, device="cpu"):
        import torch

        result = super().batch(ids, device)
        ids = np.asarray(ids, dtype=np.int64)
        result["transition_targets"] = torch.from_numpy(self.transition_targets[ids]).to(device)
        return result
