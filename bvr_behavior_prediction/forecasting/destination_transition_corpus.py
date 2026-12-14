"""Compact transition-window corpus for destination-expert fine-tuning.

The collector intentionally stores neither complete flight observations nor physical
tracks.  A bounded in-memory tracker keeps only the most recent five seconds of
candidate forecast origins.  Once the +1/+2/+5 second endpoint labels are known, only
origins with at least one endpoint skill change survive.  Workers write those compact
windows as independent shards; :func:`compact_transition_shards` streams the shards
into mmap-friendly arrays and removes the redundant shard directory.
"""

from __future__ import annotations

import hashlib
import shutil
from collections import deque
from pathlib import Path
from time import time

import numpy as np
import pandas as pd

from bvr_behavior_prediction.skill_taxonomy import (
    hierarchy_policy,
    intent_policy,
    map_intent_targets,
)

from .absolute_bearing_transition_forecasting import (
    FEATURE_NAMES,
    POLICY_FEATURES,
    convert_policy_frames,
)
from .joint_forecasting import (
    HISTORY_STEPS,
    HORIZON_STEPS,
    HORIZONS,
    read_json,
    sha256,
    write_json,
)

DATA_CONTRACT = "destination-transition-windows-absolute-bearing-v1"
SOURCE_POLICY_FEATURES = 114


class TransitionWindowTracker:
    """Retain only exact-horizon skill-change windows for one physical flight."""

    def __init__(self, episode_id, scenario_group, classes, sides=("A01", "B01")):
        self.episode_id = str(episode_id)
        self.scenario_group = str(scenario_group)
        self.classes = tuple(classes)
        self.sides = tuple(sides)
        if len(self.sides) != 2 or len(set(self.sides)) != 2:
            raise ValueError("Exactly two distinct aircraft sides are required")
        self.skill_to_index = {name: index for index, name in enumerate(self.classes)}
        if len(self.skill_to_index) != len(self.classes) or not self.classes:
            raise ValueError("Skill catalogue must be nonempty and unique")
        self.other = {self.sides[0]: self.sides[1], self.sides[1]: self.sides[0]}
        self.histories = {side: deque(maxlen=HISTORY_STEPS) for side in self.sides}
        self.current_skills = {side: None for side in self.sides}
        self.pending = []
        self.completed = []
        self.last_step = -1

    def add_frame(self, step, frames, alive):
        """Append one 10 Hz frame while keeping only the causal 20-frame history."""
        step = int(step)
        if step != self.last_step + 1:
            raise ValueError("Flight frames must be consecutive")
        if set(frames) != set(self.sides) or set(alive) != set(self.sides):
            raise ValueError("Frame/alive mappings must contain both aircraft")
        pair_alive = bool(alive[self.sides[0]] and alive[self.sides[1]])
        for side in self.sides:
            frame = np.asarray(frames[side], dtype=np.float32)
            if frame.shape != (SOURCE_POLICY_FEATURES,) or not np.isfinite(frame).all():
                raise ValueError("Expected one finite 114-field policy frame per side")
            self.histories[side].append(
                {
                    "step": step,
                    "frame": frame.copy(),
                    "observer_skill": self.current_skills[side],
                    "pair_alive": pair_alive,
                }
            )
        self.last_step = step

    def record_decisions(self, step, skills):
        """Attach simultaneous 1 Hz decisions and resolve due candidate horizons."""
        step = int(step)
        if step != self.last_step or step % 10:
            raise ValueError("Decisions must align to the current 1 Hz frame")
        if set(skills) != set(self.sides):
            raise ValueError("Decision mapping must contain both aircraft")
        indices = {}
        for side, skill in skills.items():
            if skill not in self.skill_to_index:
                raise ValueError(f"Unknown selected skill: {skill}")
            index = self.skill_to_index[skill]
            indices[side] = index
            self.current_skills[side] = index
            if not self.histories[side]:
                raise ValueError("A decision cannot precede the corresponding frame")
            self.histories[side][-1]["observer_skill"] = index

        unresolved = []
        for candidate in self.pending:
            delta = step - candidate["step"]
            matches = np.flatnonzero(HORIZON_STEPS == delta)
            if len(matches):
                horizon = int(matches[0])
                candidate["skill_targets"][horizon] = indices[candidate["target_id"]]
            if delta >= int(HORIZON_STEPS[-1]):
                self._finalize(candidate)
            else:
                unresolved.append(candidate)
        self.pending = unresolved

        if step < HISTORY_STEPS or any(
            len(self.histories[side]) != HISTORY_STEPS for side in self.sides
        ):
            return
        for observer_id in self.sides:
            history = self.histories[observer_id]
            if not all(item["pair_alive"] for item in history):
                continue
            skill_history = np.asarray([item["observer_skill"] for item in history], dtype=object)
            if any(value is None for value in skill_history):
                continue
            target_id = self.other[observer_id]
            self.pending.append(
                {
                    "episode_id": self.episode_id,
                    "scenario_group": self.scenario_group,
                    "observer_id": observer_id,
                    "target_id": target_id,
                    "step": step,
                    "time_s": step / 10.0,
                    "window": np.stack([item["frame"] for item in history]),
                    "observer_skills": skill_history.astype(np.int16),
                    "current_target_skill": indices[target_id],
                    "skill_targets": np.full(len(HORIZONS), -1, dtype=np.int16),
                }
            )

    def _finalize(self, candidate):
        targets = candidate["skill_targets"]
        changed = (targets >= 0) & (targets != candidate["current_target_skill"])
        if changed.any():
            candidate["transition_targets"] = np.where(
                targets >= 0, changed.astype(np.int8), -1
            ).astype(np.int8)
            self.completed.append(candidate)

    def finish(self):
        """Discard unresolved non-transition origins and return transition windows."""
        for candidate in self.pending:
            self._finalize(candidate)
        self.pending.clear()
        completed, self.completed = self.completed, []
        return completed


def write_transition_shard(path, windows, classes):
    """Write one flight's already-filtered windows without any full-flight arrays."""
    path = Path(path)
    if not windows:
        return None
    raw = np.stack([record["window"] for record in windows]).astype(np.float32)
    converted = convert_policy_frames(raw.reshape(-1, SOURCE_POLICY_FEATURES)).reshape(
        len(raw), HISTORY_STEPS, POLICY_FEATURES
    )
    arrays = {
        "windows": converted,
        "observer_skills": np.stack([record["observer_skills"] for record in windows]),
        "skill_targets": np.stack([record["skill_targets"] for record in windows]),
        "transition_targets": np.stack([record["transition_targets"] for record in windows]),
        "current_target_skills": np.asarray(
            [record["current_target_skill"] for record in windows], dtype=np.int16
        ),
        "episode_id": np.asarray([record["episode_id"] for record in windows], dtype="U64"),
        "scenario_group": np.asarray([record["scenario_group"] for record in windows], dtype="U64"),
        "observer_id": np.asarray([record["observer_id"] for record in windows], dtype="U8"),
        "target_id": np.asarray([record["target_id"] for record in windows], dtype="U8"),
        "step": np.asarray([record["step"] for record in windows], dtype=np.int32),
        "time_s": np.asarray([record["time_s"] for record in windows], dtype=np.float32),
    }
    if arrays["windows"].shape[1:] != (HISTORY_STEPS, POLICY_FEATURES):
        raise ValueError("Transition shard has an invalid feature shape")
    if (
        not np.isin(arrays["transition_targets"], (-1, 0, 1)).all()
        or not (arrays["transition_targets"] == 1).any(axis=1).all()
    ):
        raise ValueError("Every stored origin must contain at least one transition endpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    return {
        "path": str(path),
        "windows": len(windows),
        "destination_counts": {
            classes[index]: int(
                ((arrays["skill_targets"] == index) & (arrays["transition_targets"] == 1)).sum()
            )
            for index in range(len(classes))
        },
    }


def _check_deadline(deadline_epoch):
    if deadline_epoch is not None and time() >= deadline_epoch:
        raise TimeoutError("Destination corpus reached its hard finalization deadline")


def _sha256_with_deadline(path, deadline_epoch):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            _check_deadline(deadline_epoch)
            digest.update(block)
    return digest.hexdigest()


def compact_transition_shards(output, classes, collection_metadata, deadline_epoch=None):
    """Stream flight shards into the final mmap-friendly transition-window dataset."""
    output = Path(output).resolve()
    _check_deadline(deadline_epoch)
    shard_paths = sorted((output / "shards").glob("*.npz"))
    counts = []
    for path in shard_paths:
        with np.load(path, allow_pickle=False) as shard:
            counts.append(len(shard["step"]))
    total = sum(counts)
    if total < 1:
        raise ValueError("No endpoint-transition windows were generated")

    feature_array = np.lib.format.open_memmap(
        output / "features.npy",
        mode="w+",
        dtype="float32",
        shape=(total * HISTORY_STEPS, POLICY_FEATURES),
    )
    observer_skill_array = np.lib.format.open_memmap(
        output / "observer_skills.npy",
        mode="w+",
        dtype="int16",
        shape=(total * HISTORY_STEPS,),
    )
    skill_targets = np.empty((total, len(HORIZONS)), dtype=np.int16)
    transition_targets = np.empty((total, len(HORIZONS)), dtype=np.int8)
    current_target_skills = np.empty(total, dtype=np.int16)
    cursor = 0
    import pyarrow as pa
    import pyarrow.parquet as pq

    sample_writer = None
    try:
        for path, count in zip(shard_paths, counts, strict=True):
            _check_deadline(deadline_epoch)
            with np.load(path, allow_pickle=False) as shard:
                stop = cursor + count
                frame_start, frame_stop = cursor * HISTORY_STEPS, stop * HISTORY_STEPS
                feature_array[frame_start:frame_stop] = shard["windows"].reshape(
                    -1, POLICY_FEATURES
                )
                observer_skill_array[frame_start:frame_stop] = shard["observer_skills"].reshape(-1)
                skill_targets[cursor:stop] = shard["skill_targets"]
                transition_targets[cursor:stop] = shard["transition_targets"]
                current_target_skills[cursor:stop] = shard["current_target_skills"]
                sample_frame = pd.DataFrame(
                    {
                        "sample_id": np.arange(cursor, stop, dtype=np.int64),
                        "episode_id": shard["episode_id"].astype(str),
                        "scenario_group": shard["scenario_group"].astype(str),
                        "observer_id": shard["observer_id"].astype(str),
                        "target_id": shard["target_id"].astype(str),
                        "step": shard["step"].astype(np.int32),
                        "time_s": shard["time_s"].astype(np.float32),
                        "split": np.repeat("train", count),
                    }
                )
                table = pa.Table.from_pandas(sample_frame, preserve_index=False)
                if sample_writer is None:
                    sample_writer = pq.ParquetWriter(
                        output / "samples.parquet", table.schema, compression="zstd"
                    )
                sample_writer.write_table(table)
                cursor = stop
    finally:
        if sample_writer is not None:
            sample_writer.close()
    feature_array.flush()
    observer_skill_array.flush()
    del feature_array, observer_skill_array
    if cursor != total:
        raise RuntimeError("Transition shard compaction ended before every window was written")
    _check_deadline(deadline_epoch)

    hierarchy = hierarchy_policy(classes)
    intent = intent_policy(classes)
    arrays = {
        "anchors": np.arange(HISTORY_STEPS - 1, total * HISTORY_STEPS, HISTORY_STEPS),
        "skill_targets": skill_targets,
        "transition_targets": transition_targets,
        "current_target_skills": current_target_skills,
        "family_targets": map_intent_targets(skill_targets, hierarchy["skill_to_family"]),
        "direction_targets": map_intent_targets(skill_targets, hierarchy["skill_to_direction"]),
        "intent_targets": map_intent_targets(skill_targets, intent["skill_to_intent"]),
        "priority_sampling_scores": np.ones(total, dtype=np.float32),
    }
    for name, values in arrays.items():
        np.save(output / f"{name}.npy", values)
    write_json(output / "skill_hierarchy.json", hierarchy)
    write_json(output / "intent_policy.json", intent)

    shutil.rmtree(output / "shards")
    input_names = list(FEATURE_NAMES) + [f"observer_skill_{skill}" for skill in classes]
    files = {
        path.name: _sha256_with_deadline(path, deadline_epoch)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name not in {"manifest.json", "run_state.json"}
    }
    manifest = {
        "complete": True,
        "data_contract": DATA_CONTRACT,
        "selection_policy": "exact_endpoint_transition_only",
        "classes": list(classes),
        "skill_hierarchy": hierarchy,
        "intent_supervision": intent,
        "policy_features": list(FEATURE_NAMES),
        # Match AbsoluteBearingTransitionForecastData: ``features`` names the
        # materialised policy channels; observer-skill one-hots are appended by
        # ``history`` and documented separately.
        "features": list(FEATURE_NAMES),
        "input_features": input_names,
        "policy_feature_count": POLICY_FEATURES,
        "history_steps": HISTORY_STEPS,
        "horizons_s": HORIZONS.tolist(),
        "input_contract": (
            "Twenty causal 10 Hz absolute-bearing/log-range/log-speed/linear-altitude "
            "policy frames plus the observer's causal skill one-hot; identical feature "
            "semantics to notebooks 49/51"
        ),
        "transition_target_contract": (
            "For each +1/+2/+5 second endpoint, one iff the opposing controller's exact "
            "future skill differs from its skill at the forecast origin; unavailable "
            "endpoints are -1"
        ),
        "storage_policy": (
            "Only transition-relevant 20-frame histories and categorical endpoints are "
            "stored; full-flight observations, tracks, and non-transition origins are absent"
        ),
        "counts": {
            "windows": total,
            "physical_flights_with_transition_windows": len(shard_paths),
            "windows_by_horizon": (transition_targets >= 0).sum(axis=0).tolist(),
            "transition_windows_by_horizon": (transition_targets == 1).sum(axis=0).tolist(),
        },
        "collection": collection_metadata,
        "files": files,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


class DestinationTransitionWindowData:
    """Integrity-checked, training-only destination corpus with notebook-51 inputs."""

    def __init__(self, directory):
        self.directory = Path(directory).expanduser().resolve()
        self.manifest = read_json(self.directory / "manifest.json")
        if self.manifest.get("data_contract") != DATA_CONTRACT or not self.manifest.get("complete"):
            raise ValueError("Expected a complete destination-transition window corpus")
        for name, digest in self.manifest.get("files", {}).items():
            if sha256(self.directory / name) != digest:
                raise ValueError(f"Destination corpus file changed: {name}")
        self.classes = list(self.manifest["classes"])
        self.features = np.load(self.directory / "features.npy", mmap_mode="r")
        self.observer_skills = np.load(self.directory / "observer_skills.npy", mmap_mode="r")
        self.anchors = np.load(self.directory / "anchors.npy")
        self.skill_targets = np.load(self.directory / "skill_targets.npy")
        self.transition_targets = np.load(self.directory / "transition_targets.npy")
        self.current_target_skills = np.load(self.directory / "current_target_skills.npy")
        self.family_targets = np.load(self.directory / "family_targets.npy")
        self.direction_targets = np.load(self.directory / "direction_targets.npy")
        self.intent_targets = np.load(self.directory / "intent_targets.npy")
        self.priority_sampling_scores = np.load(self.directory / "priority_sampling_scores.npy")
        self.samples = pd.read_parquet(self.directory / "samples.parquet")
        hierarchy = hierarchy_policy(self.classes)
        intent = intent_policy(self.classes)
        if (
            self.manifest.get("skill_hierarchy") != hierarchy
            or read_json(self.directory / "skill_hierarchy.json") != hierarchy
            or self.manifest.get("intent_supervision") != intent
            or read_json(self.directory / "intent_policy.json") != intent
        ):
            raise ValueError("Destination corpus taxonomy differs from the frozen policy")
        self.family_classes = hierarchy["families"]
        self.direction_classes = hierarchy["directions"]
        self.intent_classes = intent["classes"]
        self.policy_mean = np.zeros(POLICY_FEATURES, dtype=np.float32)
        self.policy_std = np.ones(POLICY_FEATURES, dtype=np.float32)
        self.mean = np.zeros(POLICY_FEATURES + len(self.classes), dtype=np.float32)
        self.std = np.ones_like(self.mean)
        count = len(self.samples)
        expected = (count, len(HORIZONS))
        if (
            self.features.shape != (count * HISTORY_STEPS, POLICY_FEATURES)
            or self.observer_skills.shape != (count * HISTORY_STEPS,)
            or self.anchors.shape != (count,)
            or self.skill_targets.shape != expected
            or self.transition_targets.shape != expected
            or self.current_target_skills.shape != (count,)
            or self.family_targets.shape != expected
            or self.direction_targets.shape != expected
            or self.intent_targets.shape != expected
            or not np.isfinite(self.features).all()
            or not np.array_equal(
                self.anchors,
                np.arange(HISTORY_STEPS - 1, count * HISTORY_STEPS, HISTORY_STEPS),
            )
            or (self.observer_skills < 0).any()
            or (self.observer_skills >= len(self.classes)).any()
            or (self.current_target_skills < 0).any()
            or (self.current_target_skills >= len(self.classes)).any()
            or not np.isin(
                self.skill_targets,
                np.arange(-1, len(self.classes), dtype=self.skill_targets.dtype),
            ).all()
            or not np.isin(self.transition_targets, (-1, 0, 1)).all()
            or not (self.transition_targets == 1).any(axis=1).all()
            or len(self.samples) != count
            or not np.array_equal(self.samples.sample_id.to_numpy(dtype=np.int64), np.arange(count))
            or set(self.samples.split) != {"train"}
        ):
            raise ValueError("Destination-transition arrays have invalid shapes or values")
        valid = self.skill_targets >= 0
        expected_transition = np.full(expected, -1, dtype=np.int8)
        expected_transition[valid] = (
            self.skill_targets[valid]
            != np.broadcast_to(self.current_target_skills[:, None], expected)[valid]
        )
        if (
            not np.array_equal(self.transition_targets, expected_transition)
            or not np.array_equal(
                self.family_targets,
                map_intent_targets(self.skill_targets, hierarchy["skill_to_family"]),
            )
            or not np.array_equal(
                self.direction_targets,
                map_intent_targets(self.skill_targets, hierarchy["skill_to_direction"]),
            )
            or not np.array_equal(
                self.intent_targets,
                map_intent_targets(self.skill_targets, intent["skill_to_intent"]),
            )
        ):
            raise ValueError("Destination transition or hierarchy targets are inconsistent")
        self.indices = {"train": np.arange(count, dtype=np.int64)}

    def policy_history(self, ids, standardize=True):
        ids = np.asarray(ids, dtype=np.int64)
        steps = self.anchors[ids, None] + np.arange(1 - HISTORY_STEPS, 1)
        return np.asarray(self.features[steps], dtype=np.float32)

    def history(self, ids, standardize=True):
        ids = np.asarray(ids, dtype=np.int64)
        steps = self.anchors[ids, None] + np.arange(1 - HISTORY_STEPS, 1)
        policy = self.policy_history(ids, standardize=standardize)
        skill_ids = np.asarray(self.observer_skills[steps], dtype=np.int64)
        if (skill_ids < 0).any() or (skill_ids >= len(self.classes)).any():
            raise ValueError("Transition history contains an invalid observer skill")
        one_hot = np.eye(len(self.classes), dtype=np.float32)[skill_ids]
        return np.concatenate((policy, one_hot), axis=-1)
