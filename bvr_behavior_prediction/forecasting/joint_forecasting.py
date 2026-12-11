"""Prepare notebook-32 radar duels for joint motion and skill forecasting.

The source corpus stores the exact 114-value policy frame for both aircraft,
physical tracks, and each controller's selected skill.  This module keeps the
policy frame immutable, adds the observer's causally available current skill as
an unscaled one-hot input, and aligns relative-motion and hierarchical skill
targets at exact +1, +2, and +5 second horizons.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bvr_behavior_prediction.skill_taxonomy import (
    hierarchy_policy,
    intent_policy,
    map_intent_targets,
)

DT = 0.1
HORIZONS = np.asarray([1.0, 2.0, 5.0], dtype=np.float32)
HORIZON_STEPS = np.rint(HORIZONS / DT).astype(np.int64)
HISTORY_STEPS = 20
STRIDE_STEPS = 10
DECISION_STEPS = 10
NONOVERLAP_STRIDE_STEPS = 20
SIDES = ("A01", "B01")
SPLITS = ("train", "test", "validation")
DEFAULT_SPLIT_FRACTIONS = (0.4, 0.3, 0.3)
POLICY_FEATURES = 114
POLICY_COLUMNS = tuple(f"obs_{index:02d}" for index in range(POLICY_FEATURES))
KEY_COLUMNS = ("episode_id", "step", "time_s")
STATE_COLUMNS = tuple(
    f"{role}_{field}"
    for role in ("observer", "target")
    for field in ("x", "y", "z", "vx", "vy", "vz")
)
MOTION_TARGET_FIELDS = tuple(
    f"relative_{field}" for field in ("north_m", "west_m", "up_m", "vn_mps", "vw_mps", "vu_mps")
)
DATA_CONTRACT = "nn-duel-radar-joint-motion-skill-horizon-v1"
SOURCE_SCHEMA_VERSION = "nn-duels-radar-v1"
MOTION_TARGET_CONTRACT = (
    "At each exact +1/+2/+5 second timestamp: opposing aircraft position minus observer "
    "position and opposing aircraft velocity minus observer velocity in world North/West/Up"
)
SKILL_TARGET_CONTRACT = (
    "Opposing controller's selected catalogue skill at the exact +1/+2/+5 second "
    "decision timestamp; missing labels are -1"
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Atomically write JSON, including on Windows where scanners can delay replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wait_for_path(path, recheck_seconds=60.0, timeout_seconds=24 * 60 * 60):
    """Poll for a path at a fixed interval, failing after a monotonic timeout."""
    path = Path(path)
    for name, value in (
        ("recheck_seconds", recheck_seconds),
        ("timeout_seconds", timeout_seconds),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be finite and positive")
    started = time.monotonic()
    while not path.exists():
        elapsed = time.monotonic() - started
        if elapsed >= timeout_seconds:
            raise FileNotFoundError(
                f"Path did not appear within {timeout_seconds:g} seconds: {path}"
            )
        time.sleep(min(recheck_seconds, timeout_seconds - elapsed))
    return path


def _expected_digest(manifest, relative):
    stored = manifest.get("files", {}).get(relative)
    return stored.get("sha256") if isinstance(stored, dict) else stored


def verify_source(source, manifest, relative):
    path = Path(source) / relative
    expected = _expected_digest(manifest, relative)
    if expected is None or not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Missing, pointer-only, or changed corpus file: {path}")


def catalogue(root):
    """Load the pure-Python SkillManager catalogue without importing the simulator."""
    path = Path(root) / "bvr_sim_source/bvr_sim/agents/skill_manager.py"
    spec = importlib.util.spec_from_file_location("joint_forecasting_skill_catalogue", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load the skill catalogue: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(module.SkillManager().list_skills())


def _source_manifests(root, source):
    if source is None:
        manifests = []
        for parent in (Path(root) / "shared/corpora", Path(root) / "artifacts"):
            if parent.exists():
                manifests.extend(parent.glob("**/manifest.json"))
        return manifests
    candidate = Path(source).expanduser()
    candidate = candidate if candidate.is_absolute() else Path(root) / candidate
    if (candidate / "manifest.json").is_file():
        return [candidate / "manifest.json"]
    return list(candidate.glob("*/manifest.json")) if candidate.is_dir() else []


def discover_corpus(root, source=None):
    """Resolve a complete notebook-32 corpus or its parent run directory.

    Automatic discovery ignores deliberately selected corpora (for example the
    notebook-46 rare-skill corpus) so they cannot silently replace a natural
    training/evaluation distribution.  Passing such a corpus explicitly remains
    supported.
    """
    root = Path(root).resolve()
    ranked = []
    for manifest_path in set(_source_manifests(root, source)):
        schema_path = manifest_path.with_name("schema.json")
        if not schema_path.is_file():
            continue
        manifest, schema = read_json(manifest_path), read_json(schema_path)
        if (
            manifest.get("complete") is True
            and manifest.get("schema_version") == SOURCE_SCHEMA_VERSION
            and manifest.get("observation_size") == POLICY_FEATURES
            and schema.get("schema_version") == SOURCE_SCHEMA_VERSION
            and schema.get("observation_columns") == list(POLICY_COLUMNS)
            and (
                source is not None
                or manifest.get("selection_policy", "natural") == "natural"
            )
        ):
            ranked.append(
                (
                    manifest_path.stat().st_mtime_ns,
                    int(manifest.get("physical_flights", 0)),
                    str(manifest_path.parent),
                    manifest_path.parent.resolve(),
                )
            )
    if not ranked:
        detail = " below the requested path" if source is not None else ""
        raise ValueError(
            f"No complete {POLICY_FEATURES}-feature notebook-32 corpus found{detail}. "
            "Run notebook 32 to completion or set BVR_JOINT_FORECAST_CORPUS."
        )
    return max(ranked)[-1]


def _case_range(case):
    scenario = case.get("scenario", {})
    if "range_m" in scenario:
        return float(scenario["range_m"])
    initial = case.get("initial", {})
    if set(initial) >= set(SIDES):
        return float(
            np.linalg.norm(
                np.asarray(initial["A01"]["position"], dtype=float)
                - np.asarray(initial["B01"]["position"], dtype=float)
            )
        )
    raise ValueError(f"Corpus case has no initial range: {case.get('episode_id')}")


def source_index(root, source):
    """Validate the notebook-32 package and return a two-perspective index."""
    root = Path(root).resolve()
    source = discover_corpus(root, source)
    manifest = read_json(source / "manifest.json")
    for relative in ("config.json", "schema.json", "skill_catalogue.json", "episodes.parquet"):
        verify_source(source, manifest, relative)
    config = read_json(source / "config.json")
    schema = read_json(source / "schema.json")
    skill_catalogue = read_json(source / "skill_catalogue.json")
    if not manifest.get("complete"):
        raise ValueError("The notebook-32 corpus is incomplete")
    if (
        manifest.get("schema_version") != SOURCE_SCHEMA_VERSION
        or schema.get("schema_version") != SOURCE_SCHEMA_VERSION
        or config.get("schema_version") != SOURCE_SCHEMA_VERSION
    ):
        raise ValueError("Expected the notebook-32 radar-aware corpus schema")
    if (
        manifest.get("observation_size") != POLICY_FEATURES
        or config.get("observation_size") != POLICY_FEATURES
        or schema.get("observation_columns") != list(POLICY_COLUMNS)
    ):
        raise ValueError(f"Expected exactly {POLICY_FEATURES} radar-aware policy features")
    features = schema.get("features")
    if (
        not isinstance(features, list)
        or len(features) != POLICY_FEATURES
        or [feature.get("column") for feature in features] != list(POLICY_COLUMNS)
    ):
        raise ValueError("Feature metadata differs from the observation columns")
    names = [feature.get("name") for feature in features]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(
        names
    ):
        raise ValueError("Policy feature names must be unique and nonempty")
    if (
        not np.isclose(config.get("sample_interval_s", np.nan), DT, rtol=0, atol=1e-12)
        or not np.isclose(config.get("decision_interval_s", np.nan), 1.0, rtol=0, atol=1e-12)
        or config.get("history_steps") != HISTORY_STEPS
    ):
        raise ValueError("Expected 10 Hz frames, 1 Hz decisions, and 20-frame policy histories")
    classes = skill_catalogue.get("classes")
    if (
        not isinstance(classes, list)
        or not classes
        or len(classes) != len(set(classes))
        or config.get("skill_catalogue") != classes
        or classes != catalogue(root)
    ):
        raise ValueError("Corpus and checkout skill catalogue orders differ")
    # These calls reject unknown entries and incomplete left/right pairs now,
    # before any large feature map is written.
    intent_policy(classes)
    hierarchy_policy(classes)

    physical = (
        pd.read_parquet(source / "episodes.parquet")
        .sort_values("episode_id")
        .reset_index(drop=True)
    )
    required = {
        "episode_id",
        "scenario_group",
        "seed",
        "pilot_A01",
        "pilot_B01",
        "frames",
        "duration_s",
    }
    if not required.issubset(physical.columns):
        raise ValueError("Physical-flight index is missing required columns")
    if (
        len(physical) != manifest.get("physical_flights")
        or manifest.get("perspective_episodes") != 2 * len(physical)
        or config.get("flights") != len(physical)
        or physical.episode_id.duplicated().any()
        or (physical.frames <= HISTORY_STEPS).any()
        or not np.allclose(
            physical.duration_s.to_numpy(dtype=float),
            (physical.frames.to_numpy(dtype=float) - 1) * DT,
            rtol=0,
            atol=1e-7,
        )
    ):
        raise ValueError("Invalid notebook-32 physical-flight index")
    cases = {case["episode_id"]: case for case in config.get("cases", [])}
    if set(cases) != set(physical.episode_id):
        raise ValueError("Configuration cases and packaged flights differ")
    for row in physical.itertuples():
        case = cases[row.episode_id]
        if (
            case.get("scenario_group") != row.scenario_group
            or int(case.get("seed")) != int(row.seed)
            or case.get("pilots") != {"A01": row.pilot_A01, "B01": row.pilot_B01}
        ):
            raise ValueError(f"Configuration identity differs for {row.episode_id}")
        _case_range(case)

    perspectives = []
    for row in physical.itertuples(index=False):
        for observer_id, target_id in (("A01", "B01"), ("B01", "A01")):
            perspectives.append(
                {
                    "episode_id": row.episode_id,
                    "scenario_group": row.scenario_group,
                    "seed": int(row.seed),
                    "observer_id": observer_id,
                    "target_id": target_id,
                    "pilot_id": getattr(row, f"pilot_{observer_id}"),
                    "target_pilot_id": getattr(row, f"pilot_{target_id}"),
                    "frames": int(row.frames),
                }
            )
    return (
        source,
        manifest,
        config,
        schema,
        classes,
        physical,
        pd.DataFrame(perspectives),
    )


def validate_frames(frame, episode_id, frame_count):
    if (
        len(frame) != frame_count
        or not set(KEY_COLUMNS).issubset(frame.columns)
        or set(frame.episode_id) != {episode_id}
        or not np.array_equal(frame.step.to_numpy(), np.arange(frame_count))
        or not np.allclose(frame.time_s, frame.step * DT, atol=1e-7, rtol=0)
    ):
        raise ValueError(f"Invalid frame cadence or episode: {episode_id}")


def _validate_geometry(observations, tracks):
    raw = observations[list(POLICY_COLUMNS)].to_numpy(dtype=np.float64)
    own = tracks[[f"observer_{field}" for field in ("x", "y", "z", "vx", "vy", "vz")]].to_numpy(
        dtype=np.float64
    )
    target = tracks[[f"target_{field}" for field in ("x", "y", "z", "vx", "vy", "vz")]].to_numpy(
        dtype=np.float64
    )
    scale = np.asarray([50000, 50000, 10000, 600, 600, 600], dtype=np.float64)
    observer_live = tracks.observer_alive.to_numpy(dtype=bool)
    pair_live = observer_live & tracks.target_alive.to_numpy(dtype=bool)
    expected_own = np.where(observer_live[:, None], own / scale, 0)
    relative = target - own
    expected_relative = np.where(pair_live[:, None], relative / scale, 0)
    expected_range = np.where(pair_live, np.linalg.norm(relative[:, :3], axis=1) / 50000, 0)
    comparisons = (
        (raw[:, :6], expected_own),
        (raw[:, 9:15], expected_relative),
        (raw[:, 15], expected_range),
    )
    if any(
        not np.allclose(actual, expected, rtol=1e-6, atol=1e-7) for actual, expected in comparisons
    ):
        raise ValueError("Observation geometry does not match the declared aircraft roles")


def _validate_decisions(decisions, episode_id, aircraft_id, frames, classes, complete=True):
    required = {
        "episode_id",
        "aircraft_id",
        "step",
        "time_s",
        "skill",
        "skill_index",
        "skill_one_hot",
    }
    if not required.issubset(decisions.columns) or decisions.empty:
        raise ValueError(f"Missing decision fields for {episode_id}/{aircraft_id}")
    steps = decisions.step.to_numpy()
    if (
        set(decisions.episode_id) != {episode_id}
        or set(decisions.aircraft_id) != {aircraft_id}
        or decisions.step.duplicated().any()
        or not np.array_equal(steps, np.rint(steps))
        or (steps < 0).any()
        or (steps >= frames).any()
        or (steps % DECISION_STEPS != 0).any()
        or not np.allclose(decisions.time_s, steps * DT, atol=1e-7, rtol=0)
        or not decisions.skill.isin(classes).all()
    ):
        raise ValueError(f"Invalid decisions, role, or timestamps for {episode_id}/{aircraft_id}")
    expected_index = decisions.skill.map({name: index for index, name in enumerate(classes)})
    if not np.array_equal(expected_index.to_numpy(), decisions.skill_index.to_numpy()):
        raise ValueError("Stored skill indices differ from the catalogue order")
    one_hot = np.stack(decisions.skill_one_hot.to_numpy())
    if (
        one_hot.shape != (len(decisions), len(classes))
        or not np.isin(one_hot, (0, 1)).all()
        or not np.array_equal(one_hot.sum(axis=1), np.ones(len(decisions), dtype=int))
        or not np.array_equal(one_hot.argmax(axis=1), expected_index.to_numpy())
    ):
        raise ValueError("Stored skill one-hots differ from the catalogue labels")
    if complete and not np.array_equal(steps, np.arange(0, frames - 1, DECISION_STEPS)):
        raise ValueError("Controller decisions contain a gap; refusing to forward-fill skills")


def current_skill_indices(decisions, episode_id, aircraft_id, frames, classes):
    """Causally hold each 1 Hz decision for the following sub-second frames."""
    _validate_decisions(decisions, episode_id, aircraft_id, frames, classes)
    result = np.full(frames, -1, dtype=np.int16)
    labels = {name: index for index, name in enumerate(classes)}
    for decision in decisions.itertuples():
        start = int(decision.step)
        result[start : min(frames, start + DECISION_STEPS)] = labels[decision.skill]
    return result


def _eligible_origins(tracks):
    live = tracks.observer_alive.to_numpy(dtype=bool) & tracks.target_alive.to_numpy(dtype=bool)
    if any(
        np.diff(tracks[column].to_numpy(dtype=np.int8)).max(initial=0) > 0
        for column in ("observer_alive", "target_alive")
    ):
        raise ValueError("Aircraft resurrected within an episode")
    first = ((HISTORY_STEPS + STRIDE_STEPS - 1) // STRIDE_STEPS) * STRIDE_STEPS
    ends = np.arange(first, len(tracks), STRIDE_STEPS, dtype=np.int64)
    invalid_prefix = np.r_[0, np.cumsum(~live)]
    history_valid = (invalid_prefix[ends + 1] - invalid_prefix[ends - HISTORY_STEPS + 1]) == 0
    future = ends[:, None] + HORIZON_STEPS
    in_bounds = future < len(tracks)
    bounded = np.minimum(future, len(tracks) - 1)
    motion_valid = in_bounds & live[bounded] & history_valid[:, None]
    keep = motion_valid.any(axis=1)
    return ends[keep], bounded[keep], motion_valid[keep]


def _aligned_targets(tracks, opponent_decisions, classes):
    episode_id = tracks.episode_id.iloc[0]
    ends, future, motion_valid = _eligible_origins(tracks)
    observer = tracks[
        [f"observer_{field}" for field in ("x", "y", "z", "vx", "vy", "vz")]
    ].to_numpy(dtype=np.float64)
    target = tracks[[f"target_{field}" for field in ("x", "y", "z", "vx", "vy", "vz")]].to_numpy(
        dtype=np.float64
    )
    current_relative = target[ends] - observer[ends]
    baseline = np.concatenate(
        (
            current_relative[:, None, :3] + current_relative[:, None, 3:] * HORIZONS[None, :, None],
            np.broadcast_to(current_relative[:, None, 3:], (len(ends), len(HORIZONS), 3)),
        ),
        axis=-1,
    )
    truth = target[future] - observer[future]
    residual = truth - baseline
    for values in (truth, residual, baseline):
        values[~motion_valid] = 0

    labels = opponent_decisions.skill.map(
        {name: index for index, name in enumerate(classes)}
    ).to_numpy(dtype=np.int64)
    by_step = pd.Series(labels, index=opponent_decisions.step.to_numpy(dtype=np.int64))
    skill_targets = (
        by_step.reindex(future.reshape(-1), fill_value=-1)
        .to_numpy(dtype=np.int64, copy=True)
        .reshape(len(ends), len(HORIZONS))
    )
    skill_targets[~motion_valid] = -1
    if np.any((skill_targets >= 0) & ~motion_valid):
        raise ValueError(f"Skill target survives an invalid physical horizon: {episode_id}")
    # A live exact controller timestamp must have a decision. The only permitted
    # difference is a live terminal time-limit frame, when no next action exists.
    missing_live = motion_valid & (skill_targets < 0)
    if missing_live.any():
        missing_steps = future[missing_live]
        if np.any(missing_steps != len(tracks) - 1):
            raise ValueError(f"Missing live future skill decision in {episode_id}")
    return (
        ends,
        truth.astype(np.float32),
        residual.astype(np.float32),
        motion_valid,
        baseline.astype(np.float32),
        skill_targets,
    )


def episode_examples(
    observations,
    tracks,
    observer_decisions,
    opponent_decisions,
    classes,
    observer_id,
    target_id,
):
    """Return causal inputs and exact joint targets for one aircraft perspective."""
    episode_id, frames = tracks.episode_id.iloc[0], len(tracks)
    validate_frames(observations, episode_id, frames)
    validate_frames(tracks, episode_id, frames)
    if not observations[list(KEY_COLUMNS)].equals(tracks[list(KEY_COLUMNS)]):
        raise ValueError("Observation and track keys differ")
    raw = observations[list(POLICY_COLUMNS)].to_numpy(dtype=np.float32)
    states = tracks[list(STATE_COLUMNS)].to_numpy(dtype=np.float64)
    if (
        raw.shape != (frames, POLICY_FEATURES)
        or not np.isfinite(raw).all()
        or not np.isfinite(states).all()
    ):
        raise ValueError("Expected finite radar policy frames and physical tracks")
    _validate_geometry(observations, tracks)
    observer_skills = current_skill_indices(
        observer_decisions, episode_id, observer_id, frames, classes
    )
    _validate_decisions(opponent_decisions, episode_id, target_id, frames, classes)
    targets = _aligned_targets(tracks, opponent_decisions, classes)
    ends = targets[0]
    history_steps = ends[:, None] + np.arange(1 - HISTORY_STEPS, 1)
    if np.any(observer_skills[history_steps] < 0):
        raise ValueError("A retained input history contains an unknown observer skill")
    return raw, observer_skills, *targets


def _read_episode(source, manifest, episode_id, side, parts):
    frames = {}
    for part in parts:
        relative = f"{side}/{part}/{episode_id}.parquet"
        verify_source(source, manifest, relative)
        frames[part] = pd.read_parquet(source / relative)
    return frames


def _analysis_rows(source, manifest, perspectives, classes):
    """Stream tracks/decisions and yield target support without reading observations."""
    grouped = perspectives.groupby("episode_id", sort=True)
    for episode_id, pair in grouped:
        decisions = {
            side: _read_episode(source, manifest, episode_id, side, ("target_decisions",))[
                "target_decisions"
            ]
            for side in SIDES
        }
        for row in pair.sort_values("observer_id").itertuples():
            tracks = _read_episode(source, manifest, episode_id, row.observer_id, ("tracks",))[
                "tracks"
            ]
            validate_frames(tracks, episode_id, int(row.frames))
            _validate_decisions(
                decisions[row.observer_id], episode_id, row.observer_id, int(row.frames), classes
            )
            _validate_decisions(
                decisions[row.target_id], episode_id, row.target_id, int(row.frames), classes
            )
            yield row.Index, row, _aligned_targets(tracks, decisions[row.target_id], classes)


def analyze_corpus(root, source=None):
    """Survey joint target support before assigning any physical flight to a split."""
    source, manifest, config, schema, classes, _, perspectives = source_index(root, source)
    skill_counts = np.zeros((len(perspectives), len(HORIZONS), len(classes)), dtype=np.int64)
    motion_counts = np.zeros((len(perspectives), len(HORIZONS)), dtype=np.int64)
    for index, _, (_, _, _, motion_valid, _, skill_targets) in _analysis_rows(
        source, manifest, perspectives, classes
    ):
        motion_counts[index] = motion_valid.sum(axis=0)
        for horizon in range(len(HORIZONS)):
            labels = skill_targets[:, horizon]
            skill_counts[index, horizon] = np.bincount(labels[labels >= 0], minlength=len(classes))
    return {
        "source": str(source),
        "source_manifest_sha256": sha256(source / "manifest.json"),
        "episodes": perspectives,
        "cases": config["cases"],
        "classes": classes,
        "features": [feature["name"] for feature in schema["features"]],
        "skill_counts": skill_counts,
        "motion_counts": motion_counts,
    }


def validate_split_fractions(split_fractions):
    """Return three positive train/test/validation fractions summing to one."""
    fractions = np.asarray(split_fractions, dtype=np.float64)
    if (
        fractions.shape != (len(SPLITS),)
        or not np.isfinite(fractions).all()
        or (fractions <= 0).any()
        or not np.isclose(fractions.sum(), 1.0, rtol=0, atol=1e-12)
    ):
        raise ValueError(
            f"split_fractions must contain positive {SPLITS} fractions summing to one"
        )
    return fractions


def _split_counts(size, split_fractions):
    """Use largest remainders while retaining at least one group per split."""
    fractions = validate_split_fractions(split_fractions)
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < len(SPLITS):
        raise ValueError(f"size must be an integer of at least {len(SPLITS)}")
    desired = fractions * int(size)
    counts = np.maximum(1, np.floor(desired).astype(np.int64))
    while counts.sum() < size:
        counts[int(np.argmax(desired - counts))] += 1
    while counts.sum() > size:
        eligible = counts > 1
        if not eligible.any():
            raise ValueError("Cannot retain one group in every split")
        excess = np.where(eligible, counts - desired, -np.inf)
        counts[int(np.argmax(excess))] -= 1
    return counts


def split_scenarios(analysis, seed=1729, split_fractions=DEFAULT_SPLIT_FRACTIONS):
    """Use range quotas and bounded swaps to balance both joint target tasks."""
    fractions = validate_split_fractions(split_fractions)
    episodes = analysis["episodes"]
    skill_counts = np.asarray(analysis["skill_counts"])
    motion_counts = np.asarray(analysis["motion_counts"])
    names = sorted(episodes.scenario_group.unique())
    if len(names) < 3:
        raise ValueError("At least three independent scenario groups are required")
    group_index = {name: index for index, name in enumerate(names)}
    vectors = np.concatenate(
        [
            (skill_counts > 0).reshape(len(episodes), -1),
            skill_counts.reshape(len(episodes), -1),
            (motion_counts > 0).astype(float),
            motion_counts,
        ],
        axis=1,
    ).astype(float)
    matrix = np.zeros((len(names), vectors.shape[1]), dtype=float)
    np.add.at(matrix, episodes.scenario_group.map(group_index).to_numpy(), vectors)
    totals = matrix.sum(axis=0)
    matrix = matrix[:, totals > 0] / totals[totals > 0]
    if not matrix.shape[1]:
        raise ValueError("No eligible motion or skill targets")
    cases = {case["scenario_group"]: case for case in analysis["cases"]}
    if set(cases) != set(names):
        raise ValueError("Scenario groups and corpus cases differ")
    ranges = {name: _case_range(cases[name]) for name in names}
    distance = np.asarray([ranges[name] for name in names])
    strata = pd.qcut(
        distance,
        q=min(10, max(1, len(names) // 10)),
        labels=False,
        duplicates="drop",
    )
    strata = np.nan_to_num(np.asarray(strata), nan=0).astype(int)
    while len(np.unique(strata)) > 1:
        labels, sizes = np.unique(strata, return_counts=True)
        sparse = labels[sizes < 3]
        if not len(sparse):
            break
        label = sparse[0]
        alternatives = labels[labels != label]
        center = distance[strata == label].mean()
        neighbour = min(
            alternatives,
            key=lambda other: abs(distance[strata == other].mean() - center),
        )
        strata[strata == label] = neighbour
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(4):
        assignment = np.empty(len(names), dtype=np.int8)
        buckets = {}
        for stratum in np.unique(strata):
            indices = rng.permutation(np.flatnonzero(strata == stratum))
            if len(indices) < 3:
                raise ValueError("Range stratum has too few groups for three partitions")
            counts = _split_counts(len(indices), fractions)
            boundaries = np.cumsum(counts[:-1])
            for split, subset in enumerate(
                np.split(indices, boundaries)
            ):
                assignment[subset] = split
            buckets[stratum] = indices
        residual = (
            np.stack([matrix[assignment == index].sum(axis=0) for index in range(3)])
            - fractions[:, None]
        )
        for _pass in range(8):
            improved = False
            for left in rng.permutation(len(names)):
                candidates = rng.choice(
                    buckets[strata[left]],
                    size=min(32, len(buckets[strata[left]])),
                    replace=False,
                )
                candidates = candidates[assignment[candidates] != assignment[left]]
                if not len(candidates):
                    continue
                delta = matrix[candidates] - matrix[left]
                gains = (
                    2 * delta * (residual[assignment[left]] - residual[assignment[candidates]])
                    + 2 * np.square(delta)
                ).sum(axis=1)
                selected = int(np.argmin(gains))
                if gains[selected] < -1e-12:
                    right = candidates[selected]
                    left_split, right_split = assignment[left], assignment[right]
                    residual[left_split] += delta[selected]
                    residual[right_split] -= delta[selected]
                    assignment[left], assignment[right] = right_split, left_split
                    improved = True
            if not improved:
                break
        score = float(np.square(residual).sum())
        if best is None or score < best[0]:
            best = score, assignment.copy()
    return {
        name: {
            "split": SPLITS[int(best[1][index])],
            "initial_range_m": ranges[name],
            "range_stratum": int(strata[index]),
        }
        for index, name in enumerate(names)
    }


def scenario_skill_support(analysis, groups):
    """Summarise pre-materialisation skill support by independent physical group."""
    episodes = analysis["episodes"].reset_index(drop=True)
    counts = np.asarray(analysis["skill_counts"])
    classes = list(analysis["classes"])
    if counts.shape != (len(episodes), len(HORIZONS), len(classes)):
        raise ValueError("Analysis skill counts have an unexpected shape")
    names = set(episodes.scenario_group)
    if set(groups) != names:
        raise ValueError("Scenario assignments and analyzed groups differ")
    assigned = episodes.scenario_group.map(lambda name: groups[name]["split"])
    if not assigned.isin(SPLITS).all():
        raise ValueError("Scenario assignments contain an unknown split")
    rows = []
    for split in SPLITS:
        split_mask = assigned.eq(split).to_numpy()
        for horizon, seconds in enumerate(HORIZONS):
            for class_index, skill in enumerate(classes):
                values = counts[:, horizon, class_index]
                present = split_mask & (values > 0)
                rows.append(
                    {
                        "split": split,
                        "horizon_s": float(seconds),
                        "skill": skill,
                        "windows": int(values[split_mask].sum()),
                        "perspective_episodes": int(present.sum()),
                        "physical_flights": int(
                            episodes.loc[present, "episode_id"].nunique()
                        ),
                        "scenario_groups": int(
                            episodes.loc[present, "scenario_group"].nunique()
                        ),
                    }
                )
    return pd.DataFrame(rows)


def nonoverlapping_train_mask(ends, episode_id, observer_id, seed=1729):
    """Alternate adjacent two-second histories between the two perspectives."""
    if observer_id not in SIDES:
        raise ValueError("Unknown observer aircraft")
    ends = np.asarray(ends)
    first = ((HISTORY_STEPS + STRIDE_STEPS - 1) // STRIDE_STEPS) * STRIDE_STEPS
    starting_view = hashlib.sha256(f"{seed}:{episode_id}".encode()).digest()[0] % len(SIDES)
    slot = (ends - first) // NONOVERLAP_STRIDE_STEPS
    return (
        (ends >= first)
        & ((ends - first) % NONOVERLAP_STRIDE_STEPS == 0)
        & ((slot + starting_view) % len(SIDES) == SIDES.index(observer_id))
    )


def nonoverlap_audit(samples):
    train = samples.loc[samples.split.eq("train")].sort_values(
        ["episode_id", "step", "observer_id"]
    )
    minimum_gap = None
    intervals = 0
    for _, rows in train.groupby("episode_id", sort=False):
        previous_end = -1
        for row in rows.itertuples():
            start = int(row.step) - HISTORY_STEPS + 1
            if start <= previous_end:
                raise ValueError("Training histories overlap across aircraft perspectives")
            if previous_end >= 0:
                gap = start - previous_end - 1
                minimum_gap = gap if minimum_gap is None else min(minimum_gap, gap)
            previous_end = int(row.step)
            intervals += 1
    return {
        "verified": True,
        "training_intervals": intervals,
        "history_steps": HISTORY_STEPS,
        "minimum_gap_frames": 0 if minimum_gap is None else int(minimum_gap),
        "scope": "both observer perspectives on each physical-flight timeline",
    }


def _fit_target_scale(residuals, valid):
    scale = np.ones((len(HORIZONS), len(MOTION_TARGET_FIELDS)), dtype=np.float32)
    for horizon in range(len(HORIZONS)):
        values = residuals[valid[:, horizon], horizon].astype(np.float64)
        if not len(values):
            raise ValueError("Training partition has no valid physical label for a horizon")
        for start in (0, 3):
            rms = np.sqrt(np.mean(np.square(values[:, start : start + 3])))
            scale[horizon, start : start + 3] = max(1.0, rms)
    return scale


def _skill_support(samples, targets, classes):
    rows = []
    for split in SPLITS:
        ids = np.flatnonzero(samples.split.eq(split).to_numpy())
        for horizon, seconds in enumerate(HORIZONS):
            for index, skill in enumerate(classes):
                selected = ids[targets[ids, horizon] == index]
                rows.append(
                    {
                        "split": split,
                        "horizon_s": float(seconds),
                        "skill": skill,
                        "windows": len(selected),
                        "physical_flights": int(samples.iloc[selected].episode_id.nunique()),
                        "scenario_groups": int(samples.iloc[selected].scenario_group.nunique()),
                    }
                )
    return pd.DataFrame(rows)


def _hierarchy_support(samples, targets, names, column):
    rows = []
    for split in SPLITS:
        ids = np.flatnonzero(samples.split.eq(split).to_numpy())
        for horizon, seconds in enumerate(HORIZONS):
            for index, name in enumerate(names):
                rows.append(
                    {
                        "split": split,
                        "horizon_s": float(seconds),
                        column: name,
                        "windows": int((targets[ids, horizon] == index).sum()),
                    }
                )
    return pd.DataFrame(rows)


def prepare_dataset(
    root,
    output,
    source=None,
    split_seed=1729,
    analysis=None,
    split_fractions=DEFAULT_SPLIT_FRACTIONS,
):
    """Write a hash-pinned joint dataset from the notebook-32 corpus."""
    root, output = Path(root).resolve(), Path(output).resolve()
    fractions = validate_split_fractions(split_fractions)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty prepared-data directory or reuse its manifest")
    analysis = analyze_corpus(root, source) if analysis is None else analysis
    source_setting = source if source is not None else analysis["source"]
    source, source_manifest, _, schema, classes, _, perspectives = source_index(
        root, source_setting
    )
    if analysis["source_manifest_sha256"] != sha256(source / "manifest.json"):
        raise ValueError("Source manifest changed after analysis; rerun the survey")
    if analysis["classes"] != classes:
        raise ValueError("Skill catalogue changed after analysis")
    groups = split_scenarios(analysis, split_seed, fractions)
    perspectives = perspectives.copy()
    perspectives["split"] = perspectives.scenario_group.map(lambda name: groups[name]["split"])
    output.mkdir(parents=True, exist_ok=True)
    total_frames = int(perspectives.frames.sum())
    feature_array = np.lib.format.open_memmap(
        output / "features.npy",
        mode="w+",
        dtype="float32",
        shape=(total_frames, POLICY_FEATURES),
    )
    observer_skill_array = np.lib.format.open_memmap(
        output / "observer_skills.npy",
        mode="w+",
        dtype="int16",
        shape=(total_frames,),
    )
    feature_sum = np.zeros(POLICY_FEATURES, dtype=np.float64)
    feature_square_sum = np.zeros(POLICY_FEATURES, dtype=np.float64)
    feature_count = 0
    anchors, motion_targets, motion_residuals = [], [], []
    motion_valid_masks, baselines, skill_targets = [], [], []
    metadata, sampling_rows = [], []
    offset = 0
    by_episode = perspectives.groupby("episode_id", sort=True)
    for episode_id, pair in by_episode:
        decisions = {
            side: _read_episode(source, source_manifest, episode_id, side, ("target_decisions",))[
                "target_decisions"
            ]
            for side in SIDES
        }
        for row in pair.sort_values("observer_id").itertuples():
            frames = _read_episode(
                source,
                source_manifest,
                episode_id,
                row.observer_id,
                ("observations", "tracks"),
            )
            values = episode_examples(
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
            if row.split == "train":
                keep = nonoverlapping_train_mask(ends, row.episode_id, row.observer_id, split_seed)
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
                    "episode_id": row.episode_id,
                    "observer_id": row.observer_id,
                    "split": row.split,
                    "eligible_windows": eligible,
                    "retained_windows": len(ends),
                    "dropped_windows": eligible - len(ends),
                }
            )
            if row.split == "train" and len(ends):
                used = np.zeros(len(frame), dtype=bool)
                for end in ends:
                    used[end - HISTORY_STEPS + 1 : end + 1] = True
                selected = frame[used].astype(np.float64)
                feature_sum += selected.sum(axis=0)
                feature_square_sum += np.square(selected).sum(axis=0)
                feature_count += len(selected)
            anchors.append(ends + offset)
            motion_targets.append(motion_target)
            motion_residuals.append(motion_residual)
            motion_valid_masks.append(motion_valid)
            baselines.append(baseline)
            skill_targets.append(skill_target)
            metadata.extend(
                {
                    "episode_id": row.episode_id,
                    "observer_id": row.observer_id,
                    "target_id": row.target_id,
                    "pilot_id": row.pilot_id,
                    "target_pilot_id": row.target_pilot_id,
                    "scenario_group": row.scenario_group,
                    "split": row.split,
                    "step": int(end),
                    "time_s": float(end * DT),
                }
                for end in ends
            )
            offset += len(frame)
    feature_array.flush()
    observer_skill_array.flush()
    del feature_array, observer_skill_array
    if offset != total_frames or not feature_count:
        raise ValueError("No usable training frames or incomplete corpus traversal")
    samples = pd.DataFrame(metadata)
    arrays = {
        "anchors": np.concatenate(anchors),
        "motion_targets": np.concatenate(motion_targets),
        "motion_residuals": np.concatenate(motion_residuals),
        "motion_valid": np.concatenate(motion_valid_masks),
        "constant_relative_velocity": np.concatenate(baselines),
        "skill_targets": np.concatenate(skill_targets),
    }
    if len(samples) != len(arrays["anchors"]):
        raise ValueError("Prepared sample metadata and target arrays differ")
    for split in SPLITS:
        selected = samples.split.eq(split).to_numpy()
        if (
            not selected.any()
            or not (arrays["motion_valid"][selected].sum(axis=0) > 0).all()
            or not ((arrays["skill_targets"][selected] >= 0).sum(axis=0) > 0).all()
        ):
            raise ValueError(f"No valid {split} labels for one or more horizons")
    raw_mean = feature_sum / feature_count
    raw_std = np.maximum(
        np.sqrt(
            np.maximum(
                feature_square_sum / feature_count - np.square(raw_mean),
                0,
            )
        ),
        0.01,
    )
    input_mean = np.concatenate([raw_mean, np.zeros(len(classes))])
    input_std = np.concatenate([raw_std, np.ones(len(classes))])
    training = samples.split.eq("train").to_numpy()
    target_scale = _fit_target_scale(
        arrays["motion_residuals"][training], arrays["motion_valid"][training]
    )
    hierarchy = hierarchy_policy(classes)
    intent = intent_policy(classes)
    arrays["family_targets"] = map_intent_targets(
        arrays["skill_targets"], hierarchy["skill_to_family"]
    )
    arrays["direction_targets"] = map_intent_targets(
        arrays["skill_targets"], hierarchy["skill_to_direction"]
    )
    arrays["intent_targets"] = map_intent_targets(
        arrays["skill_targets"], intent["skill_to_intent"]
    )
    for name, values in arrays.items():
        np.save(output / f"{name}.npy", values)
    samples.to_parquet(output / "samples.parquet", index=False, compression="zstd")
    perspectives.to_csv(output / "split_assignments.csv", index=False)
    pd.DataFrame(sampling_rows).to_csv(output / "window_sampling_audit.csv", index=False)
    write_json(output / "scenario_splits.json", groups)
    audit = nonoverlap_audit(samples)
    write_json(output / "nonoverlap_audit.json", audit)
    write_json(
        output / "scaling.json",
        {
            "policy_feature_mean": raw_mean.tolist(),
            "policy_feature_std": raw_std.tolist(),
            "input_mean": input_mean.tolist(),
            "input_std": input_std.tolist(),
            "target_residual_scale": target_scale.tolist(),
            "fitted_on": (
                "unique frames in retained training histories and valid training "
                "motion targets only"
            ),
            "observer_skill_features": "catalogue one-hot; unscaled",
            "training_feature_frames": int(feature_count),
        },
    )
    write_json(output / "skill_hierarchy.json", hierarchy)
    write_json(output / "intent_policy.json", intent)
    pd.DataFrame(
        {
            "skill": classes,
            "family": [hierarchy["families"][index] for index in hierarchy["skill_to_family"]],
            "family_index": hierarchy["skill_to_family"],
            "pair_index": hierarchy["skill_to_pair"],
            "direction_index": hierarchy["skill_to_direction"],
            "direction": [
                hierarchy["directions"][index] if index >= 0 else "none"
                for index in hierarchy["skill_to_direction"]
            ],
            "intent": [intent["mapping"][skill] for skill in classes],
            "intent_index": intent["skill_to_intent"],
        }
    ).to_csv(output / "skill_target_mapping.csv", index=False)
    before_skill_rows = []
    before_motion_rows = []
    for horizon, seconds in enumerate(HORIZONS):
        motion_present = analysis["motion_counts"][:, horizon] > 0
        before_motion_rows.append(
            {
                "horizon_s": float(seconds),
                "windows": int(analysis["motion_counts"][:, horizon].sum()),
                "perspective_episodes": int(motion_present.sum()),
                "physical_flights": int(
                    analysis["episodes"].loc[motion_present, "episode_id"].nunique()
                ),
                "scenario_groups": int(
                    analysis["episodes"].loc[motion_present, "scenario_group"].nunique()
                ),
            }
        )
        for class_index, skill in enumerate(classes):
            counts = analysis["skill_counts"][:, horizon, class_index]
            present = counts > 0
            before_skill_rows.append(
                {
                    "horizon_s": float(seconds),
                    "skill": skill,
                    "windows": int(counts.sum()),
                    "perspective_episodes": int(present.sum()),
                    "physical_flights": int(
                        analysis["episodes"].loc[present, "episode_id"].nunique()
                    ),
                    "scenario_groups": int(
                        analysis["episodes"].loc[present, "scenario_group"].nunique()
                    ),
                }
            )
    pd.DataFrame(before_motion_rows).to_csv(output / "motion_support_before_split.csv", index=False)
    pd.DataFrame(before_skill_rows).to_csv(output / "skill_support_before_split.csv", index=False)
    scenario_skill_support(analysis, groups).to_csv(
        output / "skill_group_support_by_split.csv", index=False
    )
    _skill_support(samples, arrays["skill_targets"], classes).to_csv(
        output / "skill_support_by_split.csv", index=False
    )
    _hierarchy_support(samples, arrays["family_targets"], hierarchy["families"], "family").to_csv(
        output / "family_support_by_split.csv", index=False
    )
    _hierarchy_support(samples, arrays["intent_targets"], intent["classes"], "intent").to_csv(
        output / "intent_support_by_split.csv", index=False
    )
    direction_rows = []
    for split in SPLITS:
        ids = np.flatnonzero(samples.split.eq(split).to_numpy())
        for horizon, seconds in enumerate(HORIZONS):
            for pair_index, family in enumerate(hierarchy["paired_families"]):
                skill_in_pair = np.asarray(hierarchy["skill_to_pair"]) == pair_index
                family_mask = np.isin(
                    arrays["skill_targets"][ids, horizon], np.flatnonzero(skill_in_pair)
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
                                    & (arrays["direction_targets"][ids, horizon] == direction_index)
                                ).sum()
                            ),
                        }
                    )
    pd.DataFrame(direction_rows).to_csv(output / "direction_support_by_split.csv", index=False)
    motion_support = []
    for split in SPLITS:
        selected = samples.split.eq(split).to_numpy()
        for horizon, seconds in enumerate(HORIZONS):
            mask = selected & arrays["motion_valid"][:, horizon]
            motion_support.append(
                {
                    "split": split,
                    "horizon_s": float(seconds),
                    "windows": int(mask.sum()),
                    "physical_flights": int(samples.loc[mask, "episode_id"].nunique()),
                    "scenario_groups": int(samples.loc[mask, "scenario_group"].nunique()),
                }
            )
    pd.DataFrame(motion_support).to_csv(output / "motion_support_by_split.csv", index=False)
    try:
        source_name = source.relative_to(root).as_posix()
    except ValueError:
        source_name = str(source)
    feature_names = [feature["name"] for feature in schema["features"]]
    input_names = feature_names + [f"observer_skill_{skill}" for skill in classes]
    summary = {
        "data_contract": DATA_CONTRACT,
        "source": source_name,
        "source_manifest_sha256": analysis["source_manifest_sha256"],
        "source_physical_flights": int(source_manifest["physical_flights"]),
        "source_perspective_episodes": int(source_manifest["perspective_episodes"]),
        "source_schema_version": schema["schema_version"],
        "source_schema_sha256": sha256(source / "schema.json"),
        "source_code_sha256": sha256(__file__),
        "taxonomy_source_sha256": sha256(Path(__file__).resolve().parents[1] / "skill_taxonomy.py"),
        "catalogue_sha256": sha256(root / "bvr_sim_source/bvr_sim/agents/skill_manager.py"),
        "classes": classes,
        "skill_hierarchy": hierarchy,
        "intent_supervision": intent,
        "policy_features": feature_names,
        "features": input_names,
        "policy_feature_columns": list(POLICY_COLUMNS),
        "policy_feature_count": POLICY_FEATURES,
        "observer_skill_start_index": POLICY_FEATURES,
        "input_contract": (
            "The exact 114 radar-aware policy features plus a causally held, unscaled "
            "catalogue one-hot for the observing controller's current skill"
        ),
        "history_steps": HISTORY_STEPS,
        "history_span_s": (HISTORY_STEPS - 1) * DT,
        "candidate_stride_steps": STRIDE_STEPS,
        "horizons_s": HORIZONS.tolist(),
        "motion_target_fields": list(MOTION_TARGET_FIELDS),
        "motion_target_contract": MOTION_TARGET_CONTRACT,
        "motion_target_representation": (
            "physical targets and constant-relative-velocity residuals with independent masks"
        ),
        "motion_target_units": ["m", "m", "m", "m/s", "m/s", "m/s"],
        "skill_target_contract": SKILL_TARGET_CONTRACT,
        "split_seed": split_seed,
        "split_strategy": (
            "scenario-group range-quantile quotas with bounded joint motion/skill support swaps"
        ),
        "split_fractions": dict(zip(SPLITS, fractions.tolist())),
        "test_partition_policy": (
            "held out from scaling, weighting, minibatch sampling, checkpoint selection, and "
            "early stopping; access only during final model evaluation"
        ),
        "window_sampling": {
            "train": (
                "disjoint 20-frame histories across both perspectives, alternating by "
                "physical-flight time"
            ),
            "train_origin_stride_steps": NONOVERLAP_STRIDE_STEPS,
            "test_stride_steps": STRIDE_STEPS,
            "validation_stride_steps": STRIDE_STEPS,
        },
        "missing_target_policy": (
            "motion_valid.npy masks each physical horizon independently; skill/family/intent "
            "use -1; direction also uses -1 for singleton families"
        ),
        "counts": {
            split: {
                "groups": int(
                    perspectives.loc[perspectives.split.eq(split), "scenario_group"].nunique()
                ),
                "perspective_episodes": int(perspectives.split.eq(split).sum()),
                "physical_flights": int(
                    perspectives.loc[perspectives.split.eq(split), "episode_id"].nunique()
                ),
                "windows": int(samples.split.eq(split).sum()),
                "motion_valid_by_horizon": arrays["motion_valid"][samples.split.eq(split)]
                .sum(axis=0)
                .tolist(),
                "skill_labels_by_horizon": (arrays["skill_targets"][samples.split.eq(split)] >= 0)
                .sum(axis=0)
                .tolist(),
            }
            for split in SPLITS
        },
        "nonoverlap_audit": audit,
    }
    summary["files"] = {
        path.name: sha256(path) for path in sorted(output.iterdir()) if path.is_file()
    }
    write_json(output / "manifest.json", summary)
    return summary


class JointForecastData:
    """Integrity-check and load joint motion/skill forecasting data."""

    def __init__(self, directory):
        self.directory = Path(directory).expanduser().resolve()
        self.manifest = read_json(self.directory / "manifest.json")
        if self.manifest.get("data_contract") != DATA_CONTRACT:
            raise ValueError("Expected notebook-33 joint radar motion/skill data")
        for name, digest in self.manifest.get("files", {}).items():
            if sha256(self.directory / name) != digest:
                raise ValueError(f"Prepared data changed: {name}")
        self.classes = list(self.manifest["classes"])
        self.features = np.load(self.directory / "features.npy", mmap_mode="r")
        self.observer_skills = np.load(self.directory / "observer_skills.npy", mmap_mode="r")
        self.anchors = np.load(self.directory / "anchors.npy")
        self.motion_targets = np.load(self.directory / "motion_targets.npy")
        self.motion_residuals = np.load(self.directory / "motion_residuals.npy")
        self.motion_valid = np.load(self.directory / "motion_valid.npy")
        self.baseline = np.load(self.directory / "constant_relative_velocity.npy")
        self.skill_targets = np.load(self.directory / "skill_targets.npy")
        self.family_targets = np.load(self.directory / "family_targets.npy")
        self.direction_targets = np.load(self.directory / "direction_targets.npy")
        self.intent_targets = np.load(self.directory / "intent_targets.npy")
        self.samples = pd.read_parquet(self.directory / "samples.parquet")
        scaling = read_json(self.directory / "scaling.json")
        self.policy_mean = np.asarray(scaling["policy_feature_mean"], dtype=np.float32)
        self.policy_std = np.asarray(scaling["policy_feature_std"], dtype=np.float32)
        self.mean = np.asarray(scaling["input_mean"], dtype=np.float32)
        self.std = np.asarray(scaling["input_std"], dtype=np.float32)
        self.target_scale = np.asarray(scaling["target_residual_scale"], dtype=np.float32)
        hierarchy = hierarchy_policy(self.classes)
        intent = intent_policy(self.classes)
        if (
            self.manifest.get("skill_hierarchy") != hierarchy
            or read_json(self.directory / "skill_hierarchy.json") != hierarchy
            or self.manifest.get("intent_supervision") != intent
            or read_json(self.directory / "intent_policy.json") != intent
        ):
            raise ValueError("Prepared hierarchy or intent taxonomy changed")
        self.family_classes = hierarchy["families"]
        self.direction_classes = hierarchy["directions"]
        self.intent_classes = intent["classes"]
        sample_shape = (len(self.samples), len(HORIZONS))
        motion_shape = (*sample_shape, len(MOTION_TARGET_FIELDS))
        input_width = POLICY_FEATURES + len(self.classes)
        if (
            self.features.ndim != 2
            or self.features.shape[1] != POLICY_FEATURES
            or self.observer_skills.shape != (len(self.features),)
            or self.policy_mean.shape != (POLICY_FEATURES,)
            or self.policy_std.shape != (POLICY_FEATURES,)
            or self.mean.shape != (input_width,)
            or self.std.shape != (input_width,)
            or self.target_scale.shape != (len(HORIZONS), len(MOTION_TARGET_FIELDS))
            or self.anchors.shape != (len(self.samples),)
            or self.motion_targets.shape != motion_shape
            or self.motion_residuals.shape != motion_shape
            or self.motion_valid.shape != sample_shape
            or self.baseline.shape != motion_shape
            or self.skill_targets.shape != sample_shape
            or self.family_targets.shape != sample_shape
            or self.direction_targets.shape != sample_shape
            or self.intent_targets.shape != sample_shape
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.std).all()
            or not np.isfinite(self.target_scale).all()
            or (self.std <= 0).any()
            or (self.target_scale <= 0).any()
            or not np.array_equal(self.mean[POLICY_FEATURES:], np.zeros(len(self.classes)))
            or not np.array_equal(self.std[POLICY_FEATURES:], np.ones(len(self.classes)))
        ):
            raise ValueError("Prepared array, taxonomy, or scaling shape is invalid")
        if not np.allclose(
            self.motion_targets[self.motion_valid],
            (self.baseline + self.motion_residuals)[self.motion_valid],
            rtol=1e-5,
            atol=1e-3,
        ):
            raise ValueError("Physical targets do not equal baseline plus residual")
        if (
            not np.array_equal(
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
            raise ValueError("Derived skill targets differ from the frozen taxonomy")
        for left_index, left in enumerate(SPLITS):
            left_groups = set(self.samples.loc[self.samples.split.eq(left), "scenario_group"])
            for right in SPLITS[left_index + 1 :]:
                if left_groups & set(
                    self.samples.loc[self.samples.split.eq(right), "scenario_group"]
                ):
                    raise ValueError("Scenario leakage across partitions")
        nonoverlap_audit(self.samples)
        self.indices = {
            split: np.flatnonzero(self.samples.split.eq(split).to_numpy()) for split in SPLITS
        }

    def policy_history(self, ids, standardize=True):
        ids = np.asarray(ids, dtype=np.int64)
        steps = self.anchors[ids, None] + np.arange(1 - HISTORY_STEPS, 1)
        history = np.asarray(self.features[steps], dtype=np.float32)
        if standardize:
            history = (history - self.policy_mean) / self.policy_std
        return history

    def history(self, ids, standardize=True):
        ids = np.asarray(ids, dtype=np.int64)
        steps = self.anchors[ids, None] + np.arange(1 - HISTORY_STEPS, 1)
        policy = self.policy_history(ids, standardize=standardize)
        skill_ids = np.asarray(self.observer_skills[steps], dtype=np.int64)
        if (skill_ids < 0).any() or (skill_ids >= len(self.classes)).any():
            raise ValueError("Input history contains an invalid observer skill")
        one_hot = np.eye(len(self.classes), dtype=np.float32)[skill_ids]
        return np.concatenate([policy, one_hot], axis=-1)

    def batch(self, ids, device="cpu"):
        import torch

        ids = np.asarray(ids, dtype=np.int64)
        return {
            "inputs": torch.from_numpy(self.history(ids).astype(np.float32)).to(device),
            "motion_targets": torch.from_numpy(
                (self.motion_residuals[ids] / self.target_scale).astype(np.float32)
            ).to(device),
            "motion_valid": torch.from_numpy(self.motion_valid[ids]).to(device),
            "skill_targets": torch.from_numpy(self.skill_targets[ids]).to(device),
            "family_targets": torch.from_numpy(self.family_targets[ids]).to(device),
            "direction_targets": torch.from_numpy(self.direction_targets[ids]).to(device),
            "intent_targets": torch.from_numpy(self.intent_targets[ids]).to(device),
        }
