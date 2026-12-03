"""Materialize absolute-bearing, log-range inputs from notebook-37 data."""

from pathlib import Path

import numpy as np

from bvr_behavior_prediction.rl.observation_features import (
    RADAR_POLICY_OBSERVATION_SIZE,
    observation_feature_schema,
)

from .joint_forecasting import HISTORY_STEPS, read_json, sha256, write_json
from .transition_forecasting import TransitionForecastData

DATA_CONTRACT = (
    "nn-duel-radar-joint-motion-skill-transition-absolute-bearing-log-range-speed-altitude-v1"
)
POLICY_FEATURES = 152
POSITION_SCALE = np.asarray([50_000.0, 50_000.0, 10_000.0], dtype=np.float32)
AIRCRAFT_VELOCITY_SCALE = 600.0
RELATIVE_VELOCITY_SCALE = 1_200.0
RANGE_SCALE = 50_000.0
ALTITUDE_SCALE = 10_000.0

SOURCE_SCHEMA = observation_feature_schema(RADAR_POLICY_OBSERVATION_SIZE)
SOURCE_NAMES = tuple(field["name"] for field in SOURCE_SCHEMA)


def _spherical_names(prefix, include_presence=False):
    fields = (
        "log_range",
        "absolute_bearing_sin",
        "absolute_bearing_cos",
        "elevation_sin",
        "elevation_cos",
        "absolute_altitude",
        "log_relative_speed",
        "relative_velocity_absolute_bearing_sin",
        "relative_velocity_absolute_bearing_cos",
        "relative_velocity_elevation_sin",
        "relative_velocity_elevation_cos",
    )
    names = [f"{prefix}_present"] if include_presence else []
    return names + [f"{prefix}_{field}" for field in fields]


FEATURE_NAMES = tuple(
    [*SOURCE_NAMES[:9]]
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
    raise RuntimeError("Absolute-bearing feature schema width is inconsistent")

OWN_SLICE = slice(0, 9)
TARGET_SLICE = slice(9, 20)
INCOMING_INDEX = 20
FRIENDLY_SLICE = slice(21, 69)
HOSTILE_SLICE = slice(69, 125)
RADAR_SLICE = slice(125, 148)
ENERGY_SLICE = slice(148, 152)


def absolute_spherical_features(vectors):
    """Return magnitude and cyclic absolute bearing/elevation for NWU vectors."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape[-1] != 3 or not np.isfinite(vectors).all():
        raise ValueError("Expected finite (..., 3) NWU vectors")
    epsilon = np.finfo(np.float32).eps
    horizontal = np.sqrt(np.square(vectors[..., 0]) + np.square(vectors[..., 1]))
    magnitude = np.sqrt(np.square(horizontal) + np.square(vectors[..., 2]))
    bearing_sin = np.divide(
        vectors[..., 1],
        np.maximum(horizontal, epsilon),
        out=np.zeros_like(horizontal),
        where=horizontal > epsilon,
    )
    bearing_cos = np.divide(
        vectors[..., 0],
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
        (magnitude, bearing_sin, bearing_cos, elevation_sin, elevation_cos), axis=-1
    ).astype(np.float32, copy=False)


def log_range(range_metres):
    """Apply the physically scaled ``log(1 + range / s)`` transform."""
    range_metres = np.asarray(range_metres, dtype=np.float32)
    if not np.isfinite(range_metres).all() or (range_metres < 0).any():
        raise ValueError("Ranges must be finite and nonnegative")
    return np.log1p(range_metres / RANGE_SCALE).astype(np.float32, copy=False)


def inverse_log_range(transformed):
    """Recover metres from the log-range representation."""
    transformed = np.asarray(transformed, dtype=np.float32)
    if not np.isfinite(transformed).all() or (transformed < 0).any():
        raise ValueError("Transformed ranges must be finite and nonnegative")
    return (RANGE_SCALE * np.expm1(transformed)).astype(np.float32, copy=False)


def log_speed(speed_metres_per_second):
    """Apply ``log(1 + speed / s_v)`` to a nonnegative speed magnitude."""
    speed_metres_per_second = np.asarray(speed_metres_per_second, dtype=np.float32)
    if not np.isfinite(speed_metres_per_second).all() or (speed_metres_per_second < 0).any():
        raise ValueError("Speeds must be finite and nonnegative")
    return np.log1p(speed_metres_per_second / RELATIVE_VELOCITY_SCALE).astype(
        np.float32, copy=False
    )


def inverse_log_speed(transformed):
    """Recover metres per second from the log-speed representation."""
    transformed = np.asarray(transformed, dtype=np.float32)
    if not np.isfinite(transformed).all() or (transformed < 0).any():
        raise ValueError("Transformed speeds must be finite and nonnegative")
    return (RELATIVE_VELOCITY_SCALE * np.expm1(transformed)).astype(np.float32, copy=False)


def _scaled_pair(position, relative_velocity, absolute_altitude):
    position_spherical = absolute_spherical_features(position)
    velocity_spherical = absolute_spherical_features(relative_velocity)
    position_spherical[..., 0] = log_range(position_spherical[..., 0])
    velocity_spherical[..., 0] = log_speed(velocity_spherical[..., 0])
    return np.concatenate(
        (position_spherical, np.asarray(absolute_altitude)[..., None], velocity_spherical),
        axis=-1,
    )


def convert_policy_frames(frames):
    """Convert finite 114-field policy frames to the 152-field absolute contract."""
    frames = np.asarray(frames, dtype=np.float32)
    if (
        frames.ndim != 2
        or frames.shape[1] != RADAR_POLICY_OBSERVATION_SIZE
        or not np.isfinite(frames).all()
    ):
        raise ValueError("Expected finite (frames, 114) radar policy observations")
    position_scale = POSITION_SCALE[None]
    own_altitude_metres = frames[:, 6] * ALTITUDE_SCALE

    target = _scaled_pair(
        frames[:, 9:12] * position_scale,
        frames[:, 12:15] * AIRCRAFT_VELOCITY_SCALE,
        (own_altitude_metres + frames[:, 11] * POSITION_SCALE[2]) / ALTITUDE_SCALE,
    )

    friendly = frames[:, 19:47].reshape(-1, 4, 7)
    friendly_present = np.any(friendly != 0, axis=-1, keepdims=True).astype(np.float32)
    friendly_spherical = _scaled_pair(
        friendly[..., :3] * POSITION_SCALE,
        friendly[..., 3:6] * RELATIVE_VELOCITY_SCALE,
        (own_altitude_metres[:, None] + friendly[..., 2] * POSITION_SCALE[2])
        / ALTITUDE_SCALE
        * friendly_present[..., 0],
    )
    friendly_output = np.concatenate((friendly_present, friendly_spherical), axis=-1)

    hostile = frames[:, 47:87].reshape(-1, 4, 10)
    hostile_spherical = _scaled_pair(
        hostile[..., 1:4] * POSITION_SCALE,
        hostile[..., 4:7] * RELATIVE_VELOCITY_SCALE,
        (own_altitude_metres[:, None] + hostile[..., 3] * POSITION_SCALE[2])
        / ALTITUDE_SCALE
        * hostile[..., 0],
    )
    hostile_output = np.concatenate(
        (hostile[..., :1], hostile_spherical, hostile[..., 8:10]), axis=-1
    )

    converted = np.concatenate(
        (
            frames[:, :9],
            target,
            frames[:, 18:19],
            friendly_output.reshape(len(frames), -1),
            hostile_output.reshape(len(frames), -1),
            frames[:, 87:],
        ),
        axis=-1,
    ).astype(np.float32, copy=False)
    if converted.shape != (len(frames), POLICY_FEATURES) or not np.isfinite(converted).all():
        raise ValueError("Absolute-bearing conversion produced an invalid feature matrix")
    return converted


def prepare_absolute_bearing_dataset(source, output, chunk_size=65_536):
    """Materialize all notebook-37 policy frames under the absolute contract."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    data = TransitionForecastData(source)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory exists and is not empty")
    output.mkdir(parents=True, exist_ok=True)
    converted = np.lib.format.open_memmap(
        output / "absolute_bearing_features.npy",
        mode="w+",
        dtype="float32",
        shape=(len(data.features), POLICY_FEATURES),
    )
    for start in range(0, len(data.features), chunk_size):
        stop = min(start + chunk_size, len(data.features))
        converted[start:stop] = convert_policy_frames(data.features[start:stop])
    converted.flush()
    del converted

    feature_path = output / "absolute_bearing_features.npy"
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
            "Notebook-37 causal policy frames with target/friendly/hostile relative position "
            "encoded as log1p(range/50000m), absolute-NWU-bearing/elevation sin/cos, and explicit "
            "absolute altitude/10000m; relative velocity uses log1p(speed/1200mps) plus absolute-"
            "bearing/elevation sin/cos; observer skill remains a causal one-hot"
        ),
        "coordinate_transform": {
            "bearing_reference": "absolute north in the world NWU frame",
            "bearing_convention": "sin=bearing toward west; cos=bearing toward north",
            "range_transform": "log(1 + range_m / range_scale_m)",
            "range_inverse": "range_scale_m * expm1(transformed_range)",
            "range_scale_m": RANGE_SCALE,
            "speed_transform": "log(1 + speed_mps / speed_scale_mps)",
            "speed_inverse": "speed_scale_mps * expm1(transformed_speed)",
            "speed_scale_mps": RELATIVE_VELOCITY_SCALE,
            "signed_closing_speed": "retained with linear 1200mps scaling",
            "altitude_transform": "absolute_altitude_m / altitude_scale_m",
            "altitude_scale_m": ALTITUDE_SCALE,
            "angles": "sine/cosine pairs; zero vectors use neutral zero angles",
            "radar_angles": "observer-body-relative radar state retained from notebook 37",
            "scope": "all source frames across train, test, and validation episodes",
        },
        "files": {
            feature_path.name: {
                "sha256": sha256(feature_path),
                "rows": len(data.features),
                "columns": POLICY_FEATURES,
            }
        },
        "preparation_source_sha256": sha256(Path(__file__)),
    }
    write_json(output / "manifest.json", manifest)
    return manifest


class AbsoluteBearingTransitionForecastData(TransitionForecastData):
    """Notebook-37 supervision paired with absolute-bearing/log-range inputs."""

    def __init__(self, directory):
        directory = Path(directory).expanduser().resolve()
        manifest = read_json(directory / "manifest.json")
        if manifest.get("data_contract") != DATA_CONTRACT or not manifest.get("complete"):
            raise ValueError("Expected complete notebook-41 absolute-bearing prepared data")
        source = Path(manifest["source_directory"]).expanduser().resolve()
        if sha256(source / "manifest.json") != manifest.get("source_manifest_sha256"):
            raise ValueError("Notebook-37 source manifest changed after absolute conversion")
        super().__init__(source)
        if manifest.get("source_data_contract") != self.manifest.get("data_contract"):
            raise ValueError("Absolute dataset references incompatible notebook-37 data")
        feature_path = directory / "absolute_bearing_features.npy"
        expected = manifest.get("files", {}).get(feature_path.name, {})
        if not feature_path.is_file() or sha256(feature_path) != expected.get("sha256"):
            raise ValueError("Absolute-bearing feature array is missing or changed")
        features = np.load(feature_path, mmap_mode="r")
        if (
            features.shape != (len(self.features), POLICY_FEATURES)
            or manifest.get("features") != list(FEATURE_NAMES)
            or not np.isfinite(features).all()
        ):
            raise ValueError("Absolute-bearing feature array or schema is invalid")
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
