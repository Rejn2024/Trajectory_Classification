"""Materialize heading-relative spherical inputs from notebook-37 data."""

from pathlib import Path

import numpy as np

from bvr_behavior_prediction.rl.observation_features import (
    RADAR_POLICY_OBSERVATION_SIZE,
    observation_feature_schema,
)

from .joint_forecasting import HISTORY_STEPS, read_json, sha256, write_json
from .transition_forecasting import TransitionForecastData

DATA_CONTRACT = "nn-duel-radar-joint-motion-skill-transition-observer-heading-spherical-v2"
POLICY_FEATURES = 143
POSITION_SCALE = np.asarray([50_000.0, 50_000.0, 10_000.0], dtype=np.float32)
AIRCRAFT_VELOCITY_SCALE = 600.0
RELATIVE_VELOCITY_SCALE = 1_200.0
RANGE_SCALE = 50_000.0

SOURCE_SCHEMA = observation_feature_schema(RADAR_POLICY_OBSERVATION_SIZE)
SOURCE_NAMES = tuple(field["name"] for field in SOURCE_SCHEMA)


def _spherical_names(prefix, include_presence=False):
    fields = (
        "range",
        "azimuth_sin",
        "azimuth_cos",
        "elevation_sin",
        "elevation_cos",
        "relative_speed",
        "relative_velocity_azimuth_sin",
        "relative_velocity_azimuth_cos",
        "relative_velocity_elevation_sin",
        "relative_velocity_elevation_cos",
    )
    names = [f"{prefix}_present"] if include_presence else []
    return names + [f"{prefix}_{field}" for field in fields]


FEATURE_NAMES = tuple(
    [
        *SOURCE_NAMES[:7],
        "observer_heading_reference_sin",
        "observer_heading_reference_cos",
    ]
    + _spherical_names("target")
    + [SOURCE_NAMES[18]]
    + [
        name
        for slot in range(4)
        for name in _spherical_names(f"friendly_{slot}", include_presence=True)
    ]
    + [
        name
        for slot in range(4)
        for name in (
            *_spherical_names(f"hostile_{slot}", include_presence=True),
            f"hostile_{slot}_closing_speed",
            f"hostile_{slot}_seeker_active",
        )
    ]
    + [*SOURCE_NAMES[87:]]
)
if len(FEATURE_NAMES) != POLICY_FEATURES:
    raise RuntimeError("Heading-spherical feature schema width is inconsistent")

OWN_SLICE = slice(0, 9)
TARGET_SLICE = slice(9, 19)
INCOMING_INDEX = 19
FRIENDLY_SLICE = slice(20, 64)
HOSTILE_SLICE = slice(64, 116)
RADAR_SLICE = slice(116, 139)
ENERGY_SLICE = slice(139, 143)


def heading_relative_spherical_features(vectors, observer_velocity):
    """Return magnitude and cyclic angles in observer-aircraft-heading axes."""
    vectors = np.asarray(vectors, dtype=np.float32)
    observer_velocity = np.asarray(observer_velocity, dtype=np.float32)
    if vectors.shape != observer_velocity.shape or vectors.shape[-1] != 3:
        raise ValueError("Expected matching (..., 3) NWU vectors and observer velocities")
    epsilon = np.finfo(np.float32).eps
    heading_norm = np.linalg.norm(observer_velocity[..., :2], axis=-1)
    heading_cos = np.divide(
        observer_velocity[..., 0],
        np.maximum(heading_norm, epsilon),
        out=np.ones_like(heading_norm),
        where=heading_norm > epsilon,
    )
    heading_sin = np.divide(
        observer_velocity[..., 1],
        np.maximum(heading_norm, epsilon),
        out=np.zeros_like(heading_norm),
        where=heading_norm > epsilon,
    )
    forward = vectors[..., 0] * heading_cos + vectors[..., 1] * heading_sin
    lateral = -vectors[..., 0] * heading_sin + vectors[..., 1] * heading_cos
    horizontal = np.sqrt(np.square(forward) + np.square(lateral))
    magnitude = np.sqrt(np.square(horizontal) + np.square(vectors[..., 2]))
    azimuth_sin = np.divide(
        lateral,
        np.maximum(horizontal, epsilon),
        out=np.zeros_like(horizontal),
        where=horizontal > epsilon,
    )
    azimuth_cos = np.divide(
        forward,
        np.maximum(horizontal, epsilon),
        out=np.ones_like(horizontal),
        where=horizontal > epsilon,
    )
    elevation_sin = np.divide(
        vectors[..., 2],
        np.maximum(magnitude, epsilon),
        out=np.zeros_like(magnitude),
        where=magnitude > epsilon,
    )
    elevation_cos = np.divide(
        horizontal,
        np.maximum(magnitude, epsilon),
        out=np.ones_like(magnitude),
        where=magnitude > epsilon,
    )
    return np.stack(
        (magnitude, azimuth_sin, azimuth_cos, elevation_sin, elevation_cos), axis=-1
    ).astype(np.float32, copy=False)


def _scaled_pair(position, relative_velocity, observer_velocity):
    position_spherical = heading_relative_spherical_features(position, observer_velocity)
    velocity_spherical = heading_relative_spherical_features(relative_velocity, observer_velocity)
    position_spherical[..., 0] /= RANGE_SCALE
    velocity_spherical[..., 0] /= RELATIVE_VELOCITY_SCALE
    return np.concatenate((position_spherical, velocity_spherical), axis=-1)


def convert_policy_frames(frames):
    """Convert finite 114-field policy frames to the 143-field spherical contract."""
    frames = np.asarray(frames, dtype=np.float32)
    if (
        frames.ndim != 2
        or frames.shape[1] != RADAR_POLICY_OBSERVATION_SIZE
        or not np.isfinite(frames).all()
    ):
        raise ValueError("Expected finite (frames, 114) radar policy observations")
    own_velocity = frames[:, 3:6] * AIRCRAFT_VELOCITY_SCALE
    own = frames[:, :9].copy()
    own[:, 7] = 0.0
    own[:, 8] = 1.0
    position_scale = POSITION_SCALE[None]

    target = _scaled_pair(
        frames[:, 9:12] * position_scale,
        frames[:, 12:15] * AIRCRAFT_VELOCITY_SCALE,
        own_velocity,
    )

    friendly = frames[:, 19:47].reshape(-1, 4, 7)
    friendly_present = np.any(friendly != 0, axis=-1, keepdims=True).astype(np.float32)
    repeated_heading = np.broadcast_to(own_velocity[:, None], friendly[..., :3].shape)
    friendly_spherical = _scaled_pair(
        friendly[..., :3] * POSITION_SCALE,
        friendly[..., 3:6] * RELATIVE_VELOCITY_SCALE,
        repeated_heading,
    )
    friendly_output = np.concatenate((friendly_present, friendly_spherical), axis=-1)

    hostile = frames[:, 47:87].reshape(-1, 4, 10)
    hostile_spherical = _scaled_pair(
        hostile[..., 1:4] * POSITION_SCALE,
        hostile[..., 4:7] * RELATIVE_VELOCITY_SCALE,
        repeated_heading,
    )
    hostile_output = np.concatenate(
        (hostile[..., :1], hostile_spherical, hostile[..., 8:10]), axis=-1
    )

    converted = np.concatenate(
        (
            own,
            target,
            frames[:, 18:19],
            friendly_output.reshape(len(frames), -1),
            hostile_output.reshape(len(frames), -1),
            frames[:, 87:],
        ),
        axis=-1,
    ).astype(np.float32, copy=False)
    if converted.shape != (len(frames), POLICY_FEATURES) or not np.isfinite(converted).all():
        raise ValueError("Spherical conversion produced an invalid feature matrix")
    return converted


def prepare_spherical_dataset(source, output, chunk_size=65_536):
    """Materialize all notebook-37 policy frames under the spherical contract."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    data = TransitionForecastData(source)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory exists and is not empty")
    output.mkdir(parents=True, exist_ok=True)
    converted = np.lib.format.open_memmap(
        output / "spherical_features.npy",
        mode="w+",
        dtype="float32",
        shape=(len(data.features), POLICY_FEATURES),
    )
    for start in range(0, len(data.features), chunk_size):
        stop = min(start + chunk_size, len(data.features))
        converted[start:stop] = convert_policy_frames(data.features[start:stop])
    converted.flush()
    del converted

    manifest = {
        **data.manifest,
        "complete": True,
        "data_contract": DATA_CONTRACT,
        "source_data_contract": data.manifest["data_contract"],
        "source_directory": str(source),
        "source_manifest_sha256": sha256(source / "manifest.json"),
        "features": list(FEATURE_NAMES),
        "policy_feature_count": POLICY_FEATURES,
        "input_contract": (
            "Notebook-37 causal policy frames with every target/friendly/hostile relative "
            "position and velocity materialized as range/speed plus observer-aircraft-heading-"
            "relative sin/cos azimuth and elevation; absolute own heading is replaced by the "
            "neutral observer reference and observer skill remains a causal one-hot"
        ),
        "coordinate_transform": {
            "reference": "observer aircraft heading for every stored angle and bearing",
            "heading": "horizontal projection of observer velocity in world NWU",
            "own_heading_encoding": {
                "sin": 0.0,
                "cos": 1.0,
                "meaning": "zero angle relative to the observer's own heading",
            },
            "radar_angles": "already relative to observer body axes and retained",
            "position_magnitude_scale_m": RANGE_SCALE,
            "velocity_magnitude_scale_mps": RELATIVE_VELOCITY_SCALE,
            "angles": "sine/cosine pairs; zero vectors use neutral zero angles",
            "scope": "all source frames across train, test, and validation episodes",
        },
        "files": {
            "spherical_features.npy": {
                "sha256": sha256(output / "spherical_features.npy"),
                "rows": len(data.features),
                "columns": POLICY_FEATURES,
            }
        },
        "preparation_source_sha256": sha256(Path(__file__)),
    }
    write_json(output / "manifest.json", manifest)
    return manifest


class SphericalTransitionForecastData(TransitionForecastData):
    """Notebook-37 labels and physical truth paired with materialized spherical inputs."""

    def __init__(self, directory):
        directory = Path(directory).expanduser().resolve()
        manifest = read_json(directory / "manifest.json")
        if manifest.get("data_contract") != DATA_CONTRACT or not manifest.get("complete"):
            raise ValueError("Expected a complete heading-spherical prepared dataset")
        source = Path(manifest["source_directory"]).expanduser().resolve()
        if sha256(source / "manifest.json") != manifest.get("source_manifest_sha256"):
            raise ValueError("Notebook-37 source manifest changed after spherical conversion")
        super().__init__(source)
        if manifest.get("source_data_contract") != self.manifest.get("data_contract"):
            raise ValueError("Spherical dataset references an incompatible notebook-37 dataset")
        spherical_path = directory / "spherical_features.npy"
        expected = manifest.get("files", {}).get("spherical_features.npy", {})
        if not spherical_path.is_file() or sha256(spherical_path) != expected.get("sha256"):
            raise ValueError("Spherical feature array is missing or changed")
        features = np.load(spherical_path, mmap_mode="r")
        if (
            features.shape != (len(self.features), POLICY_FEATURES)
            or manifest.get("features") != list(FEATURE_NAMES)
            or not np.isfinite(features).all()
        ):
            raise ValueError("Spherical feature array or schema is invalid")
        self.source_directory = source
        self.directory = directory
        self.manifest = manifest
        self.features = features
        self.policy_features = POLICY_FEATURES
        self.policy_mean = np.zeros(POLICY_FEATURES, dtype=np.float32)
        self.policy_std = np.ones(POLICY_FEATURES, dtype=np.float32)
        self.mean = np.concatenate(
            (self.policy_mean, np.zeros(len(self.classes), dtype=np.float32))
        )
        self.std = np.concatenate((self.policy_std, np.ones(len(self.classes), dtype=np.float32)))

    def policy_history(self, ids, standardize=True):
        ids = np.asarray(ids, dtype=np.int64)
        steps = self.anchors[ids, None] + np.arange(1 - HISTORY_STEPS, 1)
        return np.asarray(self.features[steps], dtype=np.float32)
