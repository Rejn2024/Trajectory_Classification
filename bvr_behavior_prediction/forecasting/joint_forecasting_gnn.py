"""Joint relative-motion and hierarchical-skill HGT/TCN training.

This is the training counterpart to :mod:`joint_forecasting`.  A shared HGT-v2
encodes every radar-aware policy frame.  Three independent causal TCN sections,
one per +1/+2/+5 second horizon, jointly predict a scaled physical-motion
residual, skill family and conditional direction, and auxiliary intent.
"""

from __future__ import annotations

import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from bvr_behavior_prediction.enemy_missile_models import (
    HGT_THREAT_EDGE_FEATURES,
    CausalTemporalConvEncoder,
    _HGTBlock,
    masked_summary,
)

from . import absolute_bearing_transition_forecasting as absolute_data
from . import spherical_transition_forecasting as spherical_data
from .joint_forecasting import (
    HISTORY_STEPS,
    HORIZONS,
    MOTION_TARGET_FIELDS,
    POLICY_FEATURES,
    SPLITS,
    JointForecastData,
    read_json,
    sha256,
    write_json,
)

MODEL_CONTRACT = "joint-motion-skill-hgt-v2-horizon-tcn-v1"
ARCHITECTURE = "hgt_v2_horizon_tcn_joint_motion_skill"
SEPARATE_TCN_MODEL_CONTRACT = "joint-motion-skill-hgt-v2-separate-horizon-tcn-v1"
SEPARATE_TCN_ARCHITECTURE = "hgt_v2_separate_horizon_tcn_joint_motion_skill"
TRANSITION_TCN_MODEL_CONTRACT = "joint-motion-skill-transition-hgt-v2-separate-horizon-tcn-v1"
TRANSITION_TCN_ARCHITECTURE = "hgt_v2_separate_horizon_tcn_joint_motion_skill_transition"
HEADING_SPHERICAL_TRANSITION_TCN_MODEL_CONTRACT = (
    "joint-motion-skill-transition-hgt-v2-observer-heading-spherical-separate-horizon-tcn-v2"
)
HEADING_SPHERICAL_TRANSITION_TCN_ARCHITECTURE = (
    "hgt_v2_heading_spherical_separate_horizon_tcn_joint_motion_skill_transition"
)
ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_MODEL_CONTRACT = (
    "joint-motion-skill-transition-hgt-v2-absolute-bearing-log-range-speed-altitude-six-tcn-v1"
)
ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_ARCHITECTURE = (
    "hgt_v2_absolute_bearing_log_range_separate_horizon_tcn_joint_motion_skill_transition"
)
HEADING_SPHERICAL_EDGE_FEATURES = (
    "line_of_sight_azimuth_sin",
    "line_of_sight_azimuth_cos",
    "line_of_sight_elevation_sin",
    "line_of_sight_elevation_cos",
    "relative_velocity_azimuth_sin",
    "relative_velocity_azimuth_cos",
    "distance",
    "closing_speed",
    "closest_approach_time",
    "closest_approach_distance",
    "bearing_alignment",
    "relative_speed",
    "relative_velocity_elevation_sin",
    "relative_velocity_elevation_cos",
    "source_kinetic_energy",
    "source_potential_energy",
    "source_total_energy",
    "destination_kinetic_energy",
    "destination_potential_energy",
    "destination_total_energy",
)
ABSOLUTE_BEARING_LOG_RANGE_EDGE_FEATURES = (
    "line_of_sight_absolute_bearing_sin",
    "line_of_sight_absolute_bearing_cos",
    "line_of_sight_elevation_sin",
    "line_of_sight_elevation_cos",
    "relative_velocity_absolute_bearing_sin",
    "relative_velocity_absolute_bearing_cos",
    "log_range",
    "closing_speed",
    "closest_approach_time",
    "log_closest_approach_range",
    "source_velocity_alignment",
    "log_relative_speed",
    "relative_velocity_elevation_sin",
    "relative_velocity_elevation_cos",
    "source_kinetic_energy",
    "source_potential_energy",
    "source_total_energy",
    "destination_kinetic_energy",
    "destination_potential_energy",
    "destination_total_energy",
)
MODEL_CONTRACTS = {
    ARCHITECTURE: MODEL_CONTRACT,
    SEPARATE_TCN_ARCHITECTURE: SEPARATE_TCN_MODEL_CONTRACT,
    TRANSITION_TCN_ARCHITECTURE: TRANSITION_TCN_MODEL_CONTRACT,
    HEADING_SPHERICAL_TRANSITION_TCN_ARCHITECTURE: (
        HEADING_SPHERICAL_TRANSITION_TCN_MODEL_CONTRACT
    ),
    ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_ARCHITECTURE: (
        ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_MODEL_CONTRACT
    ),
}
TRANSITION_ARCHITECTURES = {
    TRANSITION_TCN_ARCHITECTURE,
    HEADING_SPHERICAL_TRANSITION_TCN_ARCHITECTURE,
    ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_ARCHITECTURE,
}
PREPARED_ARCHITECTURE_DATA_CONTRACTS = {
    HEADING_SPHERICAL_TRANSITION_TCN_ARCHITECTURE: spherical_data.DATA_CONTRACT,
    ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_ARCHITECTURE: absolute_data.DATA_CONTRACT,
}


def default_training_config(architecture=ARCHITECTURE):
    """Return notebook-36-style defaults plus notebook-28 skill objectives."""
    if architecture not in MODEL_CONTRACTS:
        raise ValueError(f"Unknown joint forecasting architecture: {architecture}")
    absolute_bearing = architecture == ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_ARCHITECTURE
    return {
        "architecture": architecture,
        "seed": 42,
        "width": 128 if absolute_bearing else 96,
        "graph_width": 72 if absolute_bearing else 64,
        "graph_layers": 2,
        "graph_heads": 4,
        "dropout": 0.25,
        "threat_cpa_horizon_s": 30.0,
        "threat_time_scale_s": 5.0,
        "threat_prior_strength": 1.0,
        "missile_distance_floor_m": 1000.0,
        "missile_distance_power": 1.0,
        "tcn_kernel_size": 3,
        "tcn_dilations": [1, 2, 4, 8],
        "epochs": 100,
        "batch_size": 256,
        "evaluation_batch_size": 256,
        "evaluation_interval": 1,
        "evaluate_train_split": True,
        "evaluation_precision": "fp32",
        "fused_adamw": False,
        "learning_rate": 3e-4,
        "weight_decay": 0.01,
        "gradient_clip": 1.0,
        "huber_beta": 1.0,
        "motion_loss_weight": 1.0,
        "skill_loss_weight": 1.0,
        "intent_loss_weight": 0.25,
        "transition_loss_weight": 0.25,
        "transition_positive_weighting": "sqrt_inverse",
        "max_transition_positive_weight": 20.0,
        "sampling_strategy": "uniform",
        "natural_draw_weight": 3.0,
        "priority_draw_weight": 1.0,
        "hierarchical_loss": "partial_credit",
        "family_reward": 1.0,
        "handedness_reward": 1.0,
        "class_weighting": "family_sqrt_inverse",
        "max_class_weight_ratio": 100.0,
        "handedness_weighting": "sqrt_inverse",
        "max_handedness_weight_ratio": 20.0,
        "selection_motion_weight": 1.0,
        "selection_skill_weight": 1.0,
        "l1_lambda": 1e-6,
        "lr_schedule": "warmup_cosine",
        "warmup_fraction": 0.05,
        "warmup_start_ratio": 0.1,
        "min_lr_ratio": 0.05,
        "early_stopping": True,
        "early_stopping_min_epochs": 20,
        "early_stopping_patience": 10,
        "precision": "bf16",
        "cpu_threads": 4,
    }


class _JointFrameHGT(nn.Module):
    """Shared HGT-v2 frame encoder for prepared policy fields plus own skill."""

    EDGE_FEATURES = HGT_THREAT_EDGE_FEATURES
    EDGE_COORDINATE_SYSTEM = "world-frame Cartesian NWU"
    EDGE_ANGLE_ENCODING = "not applicable"
    EDGE_RANGE_ENCODING = "linear physical scaling"
    EDGE_SPEED_ENCODING = "linear physical scaling"
    OBSERVER_NODE_FEATURES = 35
    OPPONENT_NODE_FEATURES = 11
    FRIENDLY_MISSILE_NODE_FEATURES = 7
    HOSTILE_MISSILE_NODE_FEATURES = 10

    def __init__(
        self,
        *,
        num_classes,
        width=96,
        graph_width=64,
        graph_layers=2,
        graph_heads=4,
        dropout=0.25,
        threat_cpa_horizon_s=30.0,
        threat_time_scale_s=5.0,
        threat_prior_strength=1.0,
        missile_distance_floor_m=1000.0,
        missile_distance_power=1.0,
        policy_features=POLICY_FEATURES,
        mean=None,
        std=None,
    ):
        super().__init__()
        for name, value in (
            ("num_classes", num_classes),
            ("width", width),
            ("graph_width", graph_width),
            ("graph_layers", graph_layers),
            ("graph_heads", graph_heads),
            ("policy_features", policy_features),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if graph_width % graph_heads:
            raise ValueError("graph_width must be divisible by graph_heads")
        for name, value in (
            ("threat_cpa_horizon_s", threat_cpa_horizon_s),
            ("threat_time_scale_s", threat_time_scale_s),
            ("threat_prior_strength", threat_prior_strength),
            ("missile_distance_floor_m", missile_distance_floor_m),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if (
            isinstance(missile_distance_power, bool)
            or not isinstance(missile_distance_power, (int, float))
            or not math.isfinite(missile_distance_power)
            or missile_distance_power < 0
        ):
            raise ValueError("missile_distance_power must be finite and nonnegative")

        self.policy_features = policy_features
        input_features = policy_features + num_classes
        mean = torch.zeros(input_features) if mean is None else torch.as_tensor(mean)
        std = torch.ones(input_features) if std is None else torch.as_tensor(std)
        if (
            mean.shape != (input_features,)
            or std.shape != (input_features,)
            or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all()
            or (std <= 0).any()
        ):
            raise ValueError(
                f"Supply finite mean and positive std for all {input_features} input fields"
            )
        self.register_buffer("feature_mean", mean.detach().clone().float())
        self.register_buffer("feature_std", std.detach().clone().float())
        self.num_classes = num_classes
        self.input_features = input_features
        self.graph_width = graph_width
        self.threat_cpa_horizon_s = float(threat_cpa_horizon_s)
        self.threat_time_scale_s = float(threat_time_scale_s)
        self.missile_distance_floor_m = float(missile_distance_floor_m)
        self.missile_distance_power = float(missile_distance_power)

        # The observer gets its complete state, incoming flag, radar state,
        # energies, and causal own-skill one-hot. Every prepared input is used.
        self.observer = nn.Sequential(
            nn.Linear(self.OBSERVER_NODE_FEATURES + num_classes, graph_width), nn.GELU()
        )
        self.opponent = nn.Sequential(
            nn.Linear(self.OPPONENT_NODE_FEATURES, graph_width), nn.GELU()
        )
        self.friendly_missile = nn.Sequential(
            nn.Linear(self.FRIENDLY_MISSILE_NODE_FEATURES, graph_width),
            nn.GELU(),
            nn.Linear(graph_width, graph_width),
            nn.GELU(),
        )
        self.hostile_missile = nn.Sequential(
            nn.Linear(self.HOSTILE_MISSILE_NODE_FEATURES, graph_width),
            nn.GELU(),
            nn.Linear(graph_width, graph_width),
            nn.GELU(),
        )
        self.role = nn.Embedding(4, graph_width)
        self.register_buffer("roles", torch.tensor([0, 1, 2, 2, 2, 2, 3, 3, 3, 3]))

        sources, destinations, relations = [0, 1], [1, 0], [0, 0]
        for missile in range(2, 10):
            owner = 0 if missile < 6 else 1
            for aircraft in range(2):
                owning = aircraft == owner
                sources.extend((aircraft, missile))
                destinations.extend((missile, aircraft))
                relations.extend((1 if owning else 3, 2 if owning else 4))
        self.register_buffer("sources", torch.tensor(sources))
        self.register_buffer("destinations", torch.tensor(destinations))
        self.register_buffer("relations", torch.tensor(relations))
        self.edge_feature_names = tuple(self.EDGE_FEATURES)
        self.messages = nn.ModuleList(
            [
                _HGTBlock(
                    graph_width,
                    graph_heads,
                    dropout,
                    edge_features=len(self.edge_feature_names),
                    relation_family_gates=True,
                )
                for _ in range(graph_layers)
            ]
        )
        initial = threat_prior_strength + math.log(-math.expm1(-threat_prior_strength))
        self.threat_prior_raw_strength = nn.Parameter(torch.full((graph_heads,), initial))
        self.threat_prior = nn.Sequential(
            nn.Linear(len(self.edge_feature_names), 32),
            nn.GELU(),
            nn.Linear(32, graph_heads),
        )
        nn.init.zeros_(self.threat_prior[-1].weight)
        nn.init.zeros_(self.threat_prior[-1].bias)
        self.register_buffer("target_edge_indices", torch.where(self.relations == 4)[0])
        self.register_buffer(
            "edge_missile_indices",
            (torch.maximum(self.sources, self.destinations) - 2).clamp_min(0),
        )
        self.projection = nn.Linear(6 * graph_width + 2, width)

    def _decode_rows(self, frames):
        if frames.ndim != 2 or frames.shape[1] != self.input_features:
            raise ValueError(f"Expected normalized (frames, {self.input_features}) input features")
        normalized = frames.float()
        raw = normalized * self.feature_std + self.feature_mean

        friendly_indices = torch.arange(19, 47, device=frames.device)
        friendly = raw[:, friendly_indices].reshape(-1, 4, 7)
        sentinel = (-self.feature_mean / self.feature_std)[friendly_indices]
        tolerance = 8 * torch.finfo(normalized.dtype).eps * (1 + sentinel.abs())
        friendly_present = (
            ((normalized[:, friendly_indices] - sentinel).abs() > tolerance)
            .reshape(-1, 4, 7)
            .any(-1)
        )
        hostile = raw[:, 47:87].reshape(-1, 4, 10)
        hostile_present = hostile[:, :, 0] > 0.5
        friendly = friendly * friendly_present.unsqueeze(-1)
        hostile = hostile * hostile_present.unsqueeze(-1)

        observer_features = torch.cat(
            (
                raw[:, :9],
                raw[:, 18:19],
                raw[:, 87:110],
                raw[:, 110:112],
                raw[:, self.policy_features :],
            ),
            -1,
        )
        opponent_features = torch.cat((raw[:, 9:18], raw[:, 112:114]), -1)
        aircraft = torch.stack(
            (self.observer(observer_features), self.opponent(opponent_features)), 1
        )
        missiles = torch.cat((self.friendly_missile(friendly), self.hostile_missile(hostile)), 1)
        nodes = torch.cat((aircraft, missiles), 1)
        present = torch.cat(
            (torch.ones_like(friendly_present[:, :2]), friendly_present, hostile_present), -1
        )
        nodes = (nodes + self.role(self.roles).to(nodes.dtype)) * present.unsqueeze(-1)
        return raw, friendly, hostile, nodes, present

    def _world_states(self, raw, friendly, hostile):
        position_scale = raw.new_tensor([50000, 50000, 10000])
        own_position = torch.zeros_like(raw[:, None, 9:12])
        opponent_position = raw[:, None, 9:12] * position_scale
        missile_positions = torch.cat((friendly[:, :, :3], hostile[:, :, 1:4]), 1) * position_scale
        positions = torch.cat((own_position, opponent_position, missile_positions), 1)

        own_velocity = raw[:, None, 3:6] * 600
        opponent_velocity = own_velocity + raw[:, None, 12:15] * 600
        missile_relative_velocity = torch.cat((friendly[:, :, 3:6], hostile[:, :, 4:7]), 1) * 1200
        missile_velocities = own_velocity + missile_relative_velocity
        velocities = torch.cat((own_velocity, opponent_velocity, missile_velocities), 1)
        return positions, velocities

    def _edge_geometry(self, raw, friendly, hostile):
        position_scale = raw.new_tensor([50000, 50000, 10000])
        positions, velocities = self._world_states(raw, friendly, hostile)
        relative_position = positions[:, self.sources] - positions[:, self.destinations]
        relative_velocity = velocities[:, self.sources] - velocities[:, self.destinations]
        distance = torch.linalg.vector_norm(relative_position, dim=-1, keepdim=True)
        closing = -(relative_position * relative_velocity).sum(
            -1, keepdim=True
        ) / distance.clamp_min(1)
        base = torch.cat(
            (
                relative_position / position_scale,
                relative_velocity / 1200,
                distance / 50000,
                closing / 1200,
            ),
            -1,
        )

        speed_square = relative_velocity.square().sum(-1)
        approach_time = (
            -(relative_position * relative_velocity).sum(-1) / speed_square.clamp_min(1)
        ).clamp(min=0, max=self.threat_cpa_horizon_s)
        approach_distance = torch.linalg.vector_norm(
            relative_position + approach_time.unsqueeze(-1) * relative_velocity, dim=-1
        )
        source_velocity = velocities[:, self.sources]
        bearing_alignment = -(relative_position * source_velocity).sum(-1) / (
            distance.squeeze(-1) * torch.linalg.vector_norm(source_velocity, dim=-1)
        ).clamp_min(1)
        bearing_alignment = bearing_alignment.clamp(-1, 1)
        relative_speed = torch.linalg.vector_norm(relative_velocity, dim=-1)

        observer_altitude = raw[:, None, 6] * 10000
        altitude = observer_altitude + positions[:, :, 2]
        kinetic = 0.5 * velocities.square().sum(-1)
        potential = 9.80665 * altitude
        energy = torch.stack((kinetic, potential, kinetic + potential), -1) / 1e6
        threat = torch.stack(
            (
                approach_time / self.threat_cpa_horizon_s,
                approach_distance / 50000,
                bearing_alignment,
                relative_speed / 1200,
            ),
            -1,
        )
        return torch.cat((base, threat, energy[:, self.sources], energy[:, self.destinations]), -1)

    def _edge_log_prior(self, geometry, present):
        distance = self._edge_range_metres(geometry[:, self.target_edge_indices, 6])
        occupied = present[:, 2:].reshape(-1, 2, 4)
        distance = distance.reshape(-1, 2, 4)
        nearest = distance.masked_fill(~occupied, float("inf")).amin(-1, keepdim=True)
        nearest = torch.where(occupied.any(-1, keepdim=True), nearest, 0)
        log_weight = self.missile_distance_power * (
            (nearest + self.missile_distance_floor_m).log()
            - (distance + self.missile_distance_floor_m).log()
        )
        features = geometry[:, self.target_edge_indices].float()
        cpa_distance = self._edge_range_metres(features[:, :, 9]).reshape(-1, 2, 4)
        cpa_time = features[:, :, 8].reshape(-1, 2, 4) * self.threat_cpa_horizon_s
        alignment = features[:, :, 10].reshape(-1, 2, 4)
        physical_score = (
            log_weight
            - torch.log1p(cpa_distance / self.missile_distance_floor_m)
            - torch.log1p(cpa_time / self.threat_time_scale_s)
            + alignment
        )
        residual = self.threat_prior(features).float().reshape(*physical_score.shape, -1)
        score = (
            physical_score.unsqueeze(-1)
            * nn.functional.softplus(self.threat_prior_raw_strength.float())
            + residual
        )
        mask = occupied.unsqueeze(-1)
        minimum = torch.finfo(score.dtype).min
        maximum = score.masked_fill(~mask, minimum).amax(2, keepdim=True)
        maximum = torch.where(mask.any(2, keepdim=True), maximum, 0)
        score = (score - maximum).masked_fill(~mask, 0).flatten(1, 2)
        return score[:, self.edge_missile_indices] * (self.relations >= 3)[None, :, None]

    def _edge_range_metres(self, encoded):
        """Invert an edge range feature for physical threat-prior calculations."""
        return encoded.float() * 50000

    def encode_frame_rows(self, frames):
        raw, friendly, hostile, nodes, present = self._decode_rows(frames)
        geometry = self._edge_geometry(raw, friendly, hostile)
        prior = self._edge_log_prior(geometry, present)
        for block in self.messages:
            nodes = block(
                nodes,
                present,
                geometry,
                self.sources,
                self.destinations,
                self.relations,
                self.roles,
                prior,
            )
        readout = torch.cat(
            (
                nodes[:, 0],
                nodes[:, 1],
                masked_summary(nodes[:, 2:6], present[:, 2:6]),
                masked_summary(nodes[:, 6:], present[:, 6:]),
            ),
            -1,
        )
        return self.projection(readout)

    def encode_frames(self, windows):
        expected = (HISTORY_STEPS, self.input_features)
        if windows.ndim != 3 or tuple(windows.shape[1:]) != expected:
            raise ValueError(f"Expected (batch, {expected[0]}, {expected[1]}) histories")
        return self.encode_frame_rows(windows.reshape(-1, self.input_features)).reshape(
            windows.shape[0], HISTORY_STEPS, -1
        )


def _history_tcn(width, kernel_size, dilations, dropout):
    temporal = CausalTemporalConvEncoder(width, kernel_size, dilations, dropout)
    if temporal.receptive_field < HISTORY_STEPS:
        raise ValueError(f"TCN receptive field must cover all {HISTORY_STEPS} history frames")
    return temporal


def _prediction_head(width, output_width, dropout):
    return nn.Sequential(
        nn.Linear(width, width),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(width, output_width),
    )


class _JointTemporalSection(nn.Module):
    """One horizon's independent TCN and motion/skill/intent readouts."""

    def __init__(
        self,
        width,
        kernel_size,
        dilations,
        dropout,
        num_families,
        num_pairs,
        num_intents,
    ):
        super().__init__()
        self.temporal = _history_tcn(width, kernel_size, dilations, dropout)
        self.norm = nn.LayerNorm(width)
        self.motion_head = _prediction_head(width, len(MOTION_TARGET_FIELDS), dropout)
        self.family_head = _prediction_head(width, num_families, dropout)
        self.direction_head = _prediction_head(width, num_pairs * 2, dropout)
        self.intent_head = _prediction_head(width, num_intents, dropout)
        self.num_pairs = num_pairs

    def forward(self, frames):
        shared = self.norm(self.temporal(frames)[:, -1])
        return {
            "motion": self.motion_head(shared),
            "family_logits": self.family_head(shared),
            "direction_logits": self.direction_head(shared).reshape(-1, self.num_pairs, 2),
            "intent_logits": self.intent_head(shared),
        }


class JointForecastHGTHorizonTCN(_JointFrameHGT):
    """Shared frame HGT and three independent joint-task causal TCN sections."""

    def __init__(
        self,
        *,
        num_classes,
        skill_hierarchy,
        num_intents=3,
        width=96,
        tcn_kernel_size=3,
        tcn_dilations=(1, 2, 4, 8),
        dropout=0.25,
        **graph_options,
    ):
        self._validate_hierarchy(num_classes, skill_hierarchy)
        super().__init__(num_classes=num_classes, width=width, dropout=dropout, **graph_options)
        self.skill_hierarchy = skill_hierarchy
        num_families = len(skill_hierarchy["families"])
        num_pairs = len(skill_hierarchy["paired_families"])
        self.sections = nn.ModuleList(
            [
                _JointTemporalSection(
                    width,
                    tcn_kernel_size,
                    tcn_dilations,
                    dropout,
                    num_families,
                    num_pairs,
                    num_intents,
                )
                for _ in HORIZONS
            ]
        )
        self.register_buffer(
            "skill_to_family",
            torch.tensor(skill_hierarchy["skill_to_family"], dtype=torch.long),
        )
        self.register_buffer(
            "skill_to_pair",
            torch.tensor(skill_hierarchy["skill_to_pair"], dtype=torch.long),
        )
        self.register_buffer(
            "skill_to_direction",
            torch.tensor(skill_hierarchy["skill_to_direction"], dtype=torch.long),
        )

    @staticmethod
    def _validate_hierarchy(num_classes, policy):
        required = {
            "families",
            "paired_families",
            "directions",
            "skill_to_family",
            "skill_to_pair",
            "skill_to_direction",
        }
        if not isinstance(policy, dict) or not required.issubset(policy):
            raise ValueError("Supply the prepared family/direction hierarchy")
        if len(policy["directions"]) != 2:
            raise ValueError("The hierarchy must contain exactly two directions")
        arrays = [
            np.asarray(policy[name], dtype=np.int64)
            for name in ("skill_to_family", "skill_to_pair", "skill_to_direction")
        ]
        family, pair, direction = arrays
        if any(values.shape != (num_classes,) for values in arrays):
            raise ValueError("Hierarchy mappings must contain one value per skill")
        if (family < 0).any() or (family >= len(policy["families"])).any():
            raise ValueError("Invalid skill-to-family mapping")
        paired = pair >= 0
        if (
            (pair >= len(policy["paired_families"])).any()
            or not np.array_equal(paired, direction >= 0)
            or (direction[paired] >= 2).any()
        ):
            raise ValueError("Invalid conditional direction mapping")
        for family_index in range(len(policy["families"])):
            leaves = np.flatnonzero(family == family_index)
            if len(leaves) == 1:
                if paired[leaves[0]]:
                    raise ValueError("Singleton skill family cannot have a direction")
            elif len(leaves) == 2:
                if (
                    not paired[leaves].all()
                    or pair[leaves[0]] != pair[leaves[1]]
                    or set(direction[leaves]) != {0, 1}
                ):
                    raise ValueError("Mirrored family must contain one left and one right skill")
            else:
                raise ValueError("Every family must be singleton or a mirrored pair")

    def compose_skill_log_probabilities(self, family_logits, direction_logits):
        family_log = family_logits.float().log_softmax(-1)
        direction_log = direction_logits.float().log_softmax(-1)
        result = family_log.index_select(-1, self.skill_to_family)
        paired = self.skill_to_pair >= 0
        conditional = direction_log[
            :,
            :,
            self.skill_to_pair.clamp_min(0),
            self.skill_to_direction.clamp_min(0),
        ]
        return result + torch.where(paired[None, None], conditional, 0)

    def forward(self, windows):
        frames = self.encode_frames(windows)
        section_outputs = [section(frames) for section in self.sections]
        result = {
            key: torch.stack([output[key] for output in section_outputs], dim=1)
            for key in ("motion", "family_logits", "direction_logits", "intent_logits")
        }
        result["skill_log_probs"] = self.compose_skill_log_probabilities(
            result["family_logits"], result["direction_logits"]
        )
        return result


class _MotionTemporalSection(nn.Module):
    """One horizon's trajectory-only causal TCN and residual head."""

    def __init__(self, width, kernel_size, dilations, dropout):
        super().__init__()
        self.temporal = _history_tcn(width, kernel_size, dilations, dropout)
        self.norm = nn.LayerNorm(width)
        self.motion_head = _prediction_head(width, len(MOTION_TARGET_FIELDS), dropout)

    def forward(self, frames):
        return self.motion_head(self.norm(self.temporal(frames)[:, -1]))


class _SkillTemporalSection(nn.Module):
    """One horizon's skill-only causal TCN and hierarchy/intent heads."""

    def __init__(
        self,
        width,
        kernel_size,
        dilations,
        dropout,
        num_families,
        num_pairs,
        num_intents,
        predict_transition=False,
    ):
        super().__init__()
        self.temporal = _history_tcn(width, kernel_size, dilations, dropout)
        self.norm = nn.LayerNorm(width)
        self.family_head = _prediction_head(width, num_families, dropout)
        self.direction_head = _prediction_head(width, num_pairs * 2, dropout)
        self.intent_head = _prediction_head(width, num_intents, dropout)
        self.transition_head = _prediction_head(width, 1, dropout) if predict_transition else None
        self.num_pairs = num_pairs

    def forward(self, frames):
        shared = self.norm(self.temporal(frames)[:, -1])
        result = {
            "family_logits": self.family_head(shared),
            "direction_logits": self.direction_head(shared).reshape(-1, self.num_pairs, 2),
            "intent_logits": self.intent_head(shared),
        }
        if self.transition_head is not None:
            result["transition_logits"] = self.transition_head(shared).squeeze(-1)
        return result


class JointForecastHGTSeparateHorizonTCN(_JointFrameHGT):
    """Shared frame HGT with separate motion and skill TCNs at every horizon."""

    def __init__(
        self,
        *,
        num_classes,
        skill_hierarchy,
        num_intents=3,
        width=96,
        tcn_kernel_size=3,
        tcn_dilations=(1, 2, 4, 8),
        dropout=0.25,
        predict_transition=False,
        **graph_options,
    ):
        JointForecastHGTHorizonTCN._validate_hierarchy(num_classes, skill_hierarchy)
        super().__init__(num_classes=num_classes, width=width, dropout=dropout, **graph_options)
        self.skill_hierarchy = skill_hierarchy
        num_families = len(skill_hierarchy["families"])
        num_pairs = len(skill_hierarchy["paired_families"])
        self.motion_sections = nn.ModuleList(
            [
                _MotionTemporalSection(width, tcn_kernel_size, tcn_dilations, dropout)
                for _ in HORIZONS
            ]
        )
        self.skill_sections = nn.ModuleList(
            [
                _SkillTemporalSection(
                    width,
                    tcn_kernel_size,
                    tcn_dilations,
                    dropout,
                    num_families,
                    num_pairs,
                    num_intents,
                    predict_transition,
                )
                for _ in HORIZONS
            ]
        )
        self.register_buffer(
            "skill_to_family",
            torch.tensor(skill_hierarchy["skill_to_family"], dtype=torch.long),
        )
        self.register_buffer(
            "skill_to_pair",
            torch.tensor(skill_hierarchy["skill_to_pair"], dtype=torch.long),
        )
        self.register_buffer(
            "skill_to_direction",
            torch.tensor(skill_hierarchy["skill_to_direction"], dtype=torch.long),
        )

    def compose_skill_log_probabilities(self, family_logits, direction_logits):
        return JointForecastHGTHorizonTCN.compose_skill_log_probabilities(
            self, family_logits, direction_logits
        )

    def forward(self, windows):
        frames = self.encode_frames(windows)
        motion = torch.stack([section(frames) for section in self.motion_sections], dim=1)
        skill_outputs = [section(frames) for section in self.skill_sections]
        output_keys = ["family_logits", "direction_logits", "intent_logits"]
        if "transition_logits" in skill_outputs[0]:
            output_keys.append("transition_logits")
        result = {
            "motion": motion,
            **{
                key: torch.stack([output[key] for output in skill_outputs], dim=1)
                for key in output_keys
            },
        }
        result["skill_log_probs"] = self.compose_skill_log_probabilities(
            result["family_logits"], result["direction_logits"]
        )
        return result


class JointForecastHGTTransitionSeparateHorizonTCN(JointForecastHGTSeparateHorizonTCN):
    """Six task-specific TCNs plus one transition head per skill horizon."""

    def __init__(self, **options):
        super().__init__(predict_transition=True, **options)


def heading_relative_spherical_features(vectors, reference_velocity):
    """Encode NWU vectors as magnitude and cyclic angles about a reference heading.

    Heading is the supplied velocity projected into the North/West plane. The
    observer velocity is supplied throughout the spherical model, so all its
    angles use one observer-aircraft reference. The returned fields are
    magnitude, sin/cos azimuth, then sin/cos elevation. Zero-magnitude vectors
    use the neutral direction (azimuth=elevation=0).
    """
    if vectors.shape != reference_velocity.shape or vectors.shape[-1] != 3:
        raise ValueError("Expected matching (..., 3) NWU vectors and reference velocities")
    vectors = vectors.float()
    reference_velocity = reference_velocity.float()
    epsilon = torch.finfo(vectors.dtype).eps

    heading_norm = torch.linalg.vector_norm(reference_velocity[..., :2], dim=-1)
    heading_cos = torch.where(
        heading_norm > epsilon,
        reference_velocity[..., 0] / heading_norm.clamp_min(epsilon),
        torch.ones_like(heading_norm),
    )
    heading_sin = torch.where(
        heading_norm > epsilon,
        reference_velocity[..., 1] / heading_norm.clamp_min(epsilon),
        torch.zeros_like(heading_norm),
    )
    forward = vectors[..., 0] * heading_cos + vectors[..., 1] * heading_sin
    lateral = -vectors[..., 0] * heading_sin + vectors[..., 1] * heading_cos
    horizontal = torch.sqrt(forward.square() + lateral.square())
    magnitude = torch.sqrt(horizontal.square() + vectors[..., 2].square())

    azimuth_sin = torch.where(
        horizontal > epsilon,
        lateral / horizontal.clamp_min(epsilon),
        torch.zeros_like(horizontal),
    )
    azimuth_cos = torch.where(
        horizontal > epsilon,
        forward / horizontal.clamp_min(epsilon),
        torch.ones_like(horizontal),
    )
    elevation_sin = torch.where(
        magnitude > epsilon,
        vectors[..., 2] / magnitude.clamp_min(epsilon),
        torch.zeros_like(magnitude),
    )
    elevation_cos = torch.where(
        magnitude > epsilon,
        horizontal / magnitude.clamp_min(epsilon),
        torch.ones_like(magnitude),
    )
    return torch.stack((magnitude, azimuth_sin, azimuth_cos, elevation_sin, elevation_cos), dim=-1)


def heading_relative_cartesian(spherical, reference_velocity):
    """Invert heading-relative magnitude/sin/cos angles into world NWU vectors."""
    if spherical.shape[:-1] != reference_velocity.shape[:-1] or (
        spherical.shape[-1] != 5 or reference_velocity.shape[-1] != 3
    ):
        raise ValueError("Expected matching (..., 5) spherical and (..., 3) heading inputs")
    spherical = spherical.float()
    reference_velocity = reference_velocity.float()
    epsilon = torch.finfo(spherical.dtype).eps
    heading_norm = torch.linalg.vector_norm(reference_velocity[..., :2], dim=-1)
    heading_cos = torch.where(
        heading_norm > epsilon,
        reference_velocity[..., 0] / heading_norm.clamp_min(epsilon),
        torch.ones_like(heading_norm),
    )
    heading_sin = torch.where(
        heading_norm > epsilon,
        reference_velocity[..., 1] / heading_norm.clamp_min(epsilon),
        torch.zeros_like(heading_norm),
    )
    magnitude = spherical[..., 0]
    horizontal = magnitude * spherical[..., 4]
    forward = horizontal * spherical[..., 2]
    lateral = horizontal * spherical[..., 1]
    north = forward * heading_cos - lateral * heading_sin
    west = forward * heading_sin + lateral * heading_cos
    up = magnitude * spherical[..., 3]
    return torch.stack((north, west, up), dim=-1)


class JointForecastHGTHeadingSphericalTransitionSeparateHorizonTCN(
    JointForecastHGTTransitionSeparateHorizonTCN
):
    """Six-TCN model with all spherical angles relative to observer heading."""

    EDGE_FEATURES = HEADING_SPHERICAL_EDGE_FEATURES
    EDGE_COORDINATE_SYSTEM = (
        "observer-aircraft-heading-relative spherical node and edge "
        "line-of-sight/relative-velocity geometry"
    )
    EDGE_ANGLE_ENCODING = "sine/cosine pairs relative to observer heading"
    OPPONENT_NODE_FEATURES = 12
    FRIENDLY_MISSILE_NODE_FEATURES = 10
    HOSTILE_MISSILE_NODE_FEATURES = 13

    def _decode_rows(self, frames):
        if frames.ndim != 2 or frames.shape[1] != self.input_features:
            raise ValueError(f"Expected normalized (frames, {self.input_features}) input features")
        if self.policy_features != spherical_data.POLICY_FEATURES:
            raise ValueError("Heading-spherical architecture requires notebook-39 inputs")
        prepared = frames.float() * self.feature_std + self.feature_mean
        own = prepared[:, spherical_data.OWN_SLICE]
        opponent_geometry = prepared[:, spherical_data.TARGET_SLICE]
        friendly_prepared = prepared[:, spherical_data.FRIENDLY_SLICE].reshape(-1, 4, 11)
        hostile_prepared = prepared[:, spherical_data.HOSTILE_SLICE].reshape(-1, 4, 13)
        radar = prepared[:, spherical_data.RADAR_SLICE]
        energy_features = prepared[:, spherical_data.ENERGY_SLICE]
        skills = prepared[:, self.policy_features :]
        friendly_present = friendly_prepared[..., 0] > 0.5
        hostile_present = hostile_prepared[..., 0] > 0.5
        friendly_geometry = friendly_prepared[..., 1:]
        hostile_geometry = hostile_prepared[..., 1:11]
        observer_features = torch.cat(
            (
                own,
                prepared[:, spherical_data.INCOMING_INDEX : spherical_data.INCOMING_INDEX + 1],
                radar,
                energy_features[:, :2],
                skills,
            ),
            -1,
        )
        opponent_features = torch.cat((opponent_geometry, energy_features[:, 2:]), -1)
        aircraft = torch.stack(
            (self.observer(observer_features), self.opponent(opponent_features)), 1
        )
        missiles = torch.cat(
            (
                self.friendly_missile(friendly_geometry),
                self.hostile_missile(hostile_prepared),
            ),
            1,
        )
        nodes = torch.cat((aircraft, missiles), 1)
        present = torch.cat(
            (torch.ones_like(friendly_present[:, :2]), friendly_present, hostile_present), -1
        )
        nodes = (nodes + self.role(self.roles).to(nodes.dtype)) * present.unsqueeze(-1)

        own_velocity = own[:, 3:6] * 600
        repeated_heading = own_velocity[:, None].expand(-1, 4, -1)
        position_scale = prepared.new_tensor([50000, 50000, 10000])
        opponent_position = heading_relative_cartesian(
            torch.cat((opponent_geometry[:, :1] * 50000, opponent_geometry[:, 1:5]), -1),
            own_velocity,
        )
        opponent_relative_velocity = heading_relative_cartesian(
            torch.cat((opponent_geometry[:, 5:6] * 1200, opponent_geometry[:, 6:]), -1),
            own_velocity,
        )
        friendly_position = heading_relative_cartesian(
            torch.cat((friendly_geometry[..., :1] * 50000, friendly_geometry[..., 1:5]), -1),
            repeated_heading,
        )
        friendly_velocity = heading_relative_cartesian(
            torch.cat((friendly_geometry[..., 5:6] * 1200, friendly_geometry[..., 6:]), -1),
            repeated_heading,
        )
        hostile_position = heading_relative_cartesian(
            torch.cat((hostile_geometry[..., :1] * 50000, hostile_geometry[..., 1:5]), -1),
            repeated_heading,
        )
        hostile_velocity = heading_relative_cartesian(
            torch.cat((hostile_geometry[..., 5:6] * 1200, hostile_geometry[..., 6:]), -1),
            repeated_heading,
        )

        raw = prepared.new_zeros((len(prepared), POLICY_FEATURES + skills.shape[1]))
        raw[:, :9] = own
        raw[:, 9:12] = opponent_position / position_scale
        raw[:, 12:15] = opponent_relative_velocity / 600
        raw[:, 15] = opponent_geometry[:, 0]
        raw[:, 16:18] = opponent_geometry[:, 1:3]
        raw[:, 18] = prepared[:, spherical_data.INCOMING_INDEX]
        raw[:, 87:110] = radar
        raw[:, 110:114] = energy_features
        raw[:, POLICY_FEATURES:] = skills

        friendly = prepared.new_zeros((len(prepared), 4, 7))
        friendly[..., :3] = friendly_position / position_scale
        friendly[..., 3:6] = friendly_velocity / 1200
        friendly[..., 6] = friendly_geometry[..., 0]
        friendly *= friendly_present.unsqueeze(-1)

        hostile = prepared.new_zeros((len(prepared), 4, 10))
        hostile[..., 0] = hostile_prepared[..., 0]
        hostile[..., 1:4] = hostile_position / position_scale
        hostile[..., 4:7] = hostile_velocity / 1200
        hostile[..., 7] = hostile_geometry[..., 0]
        hostile[..., 8:10] = hostile_prepared[..., 11:13]
        hostile *= hostile_present.unsqueeze(-1)
        return raw, friendly, hostile, nodes, present

    def _edge_geometry(self, raw, friendly, hostile):
        positions, velocities = self._world_states(raw, friendly, hostile)
        source_velocity = velocities[:, self.sources]
        observer_velocity = velocities[:, :1].expand(-1, len(self.sources), -1)
        line_of_sight = positions[:, self.destinations] - positions[:, self.sources]
        relative_velocity = velocities[:, self.destinations] - source_velocity
        line_of_sight_spherical = heading_relative_spherical_features(
            line_of_sight, observer_velocity
        )
        relative_velocity_spherical = heading_relative_spherical_features(
            relative_velocity, observer_velocity
        )

        distance = line_of_sight_spherical[..., 0]
        relative_speed = relative_velocity_spherical[..., 0]
        closing = -(line_of_sight * relative_velocity).sum(-1) / distance.clamp_min(1)
        speed_square = relative_velocity.square().sum(-1)
        approach_time = (
            -(line_of_sight * relative_velocity).sum(-1) / speed_square.clamp_min(1)
        ).clamp(min=0, max=self.threat_cpa_horizon_s)
        approach_distance = torch.linalg.vector_norm(
            line_of_sight + approach_time.unsqueeze(-1) * relative_velocity, dim=-1
        )
        bearing_alignment = (line_of_sight * observer_velocity).sum(-1) / (
            distance * torch.linalg.vector_norm(observer_velocity, dim=-1)
        ).clamp_min(1)
        bearing_alignment = bearing_alignment.clamp(-1, 1)

        observer_altitude = raw[:, None, 6] * 10000
        altitude = observer_altitude + positions[:, :, 2]
        kinetic = 0.5 * velocities.square().sum(-1)
        potential = 9.80665 * altitude
        energy = torch.stack((kinetic, potential, kinetic + potential), -1) / 1e6
        geometry = torch.stack(
            (
                line_of_sight_spherical[..., 1],
                line_of_sight_spherical[..., 2],
                line_of_sight_spherical[..., 3],
                line_of_sight_spherical[..., 4],
                relative_velocity_spherical[..., 1],
                relative_velocity_spherical[..., 2],
                distance / 50000,
                closing / 1200,
                approach_time / self.threat_cpa_horizon_s,
                approach_distance / 50000,
                bearing_alignment,
                relative_speed / 1200,
                relative_velocity_spherical[..., 3],
                relative_velocity_spherical[..., 4],
            ),
            -1,
        )
        return torch.cat((geometry, energy[:, self.sources], energy[:, self.destinations]), dim=-1)


def absolute_spherical_features(vectors):
    """Encode NWU vectors as magnitude and cyclic bearing relative to north."""
    if vectors.shape[-1] != 3:
        raise ValueError("Expected (..., 3) NWU vectors")
    vectors = vectors.float()
    epsilon = torch.finfo(vectors.dtype).eps
    horizontal = torch.sqrt(vectors[..., 0].square() + vectors[..., 1].square())
    magnitude = torch.sqrt(horizontal.square() + vectors[..., 2].square())
    bearing_sin = torch.where(
        horizontal > epsilon,
        vectors[..., 1] / horizontal.clamp_min(epsilon),
        torch.zeros_like(horizontal),
    )
    bearing_cos = torch.where(
        horizontal > epsilon,
        vectors[..., 0] / horizontal.clamp_min(epsilon),
        torch.ones_like(horizontal),
    )
    elevation_sin = torch.where(
        magnitude > epsilon,
        vectors[..., 2] / magnitude.clamp_min(epsilon),
        torch.zeros_like(magnitude),
    )
    elevation_cos = torch.where(
        magnitude > epsilon,
        horizontal / magnitude.clamp_min(epsilon),
        torch.ones_like(magnitude),
    )
    return torch.stack((magnitude, bearing_sin, bearing_cos, elevation_sin, elevation_cos), dim=-1)


def absolute_spherical_cartesian(spherical):
    """Invert magnitude and absolute-bearing/elevation pairs into world NWU."""
    if spherical.shape[-1] != 5:
        raise ValueError("Expected (..., 5) absolute spherical features")
    spherical = spherical.float()
    magnitude = spherical[..., 0]
    horizontal = magnitude * spherical[..., 4]
    north = horizontal * spherical[..., 2]
    west = horizontal * spherical[..., 1]
    up = magnitude * spherical[..., 3]
    return torch.stack((north, west, up), dim=-1)


class JointForecastHGTAbsoluteBearingLogRangeTransitionSeparateHorizonTCN(
    JointForecastHGTTransitionSeparateHorizonTCN
):
    """Six-TCN model with absolute bearings and invertible log-range inputs."""

    EDGE_FEATURES = ABSOLUTE_BEARING_LOG_RANGE_EDGE_FEATURES
    EDGE_COORDINATE_SYSTEM = (
        "absolute-north-bearing spherical node and edge geometry with logarithmic ranges"
    )
    EDGE_ANGLE_ENCODING = "sine/cosine pairs relative to absolute north"
    EDGE_RANGE_ENCODING = "log(1 + range_m / 50000)"
    EDGE_SPEED_ENCODING = "log(1 + speed_mps / 1200) for speed magnitudes"
    OPPONENT_NODE_FEATURES = 13
    FRIENDLY_MISSILE_NODE_FEATURES = 11
    HOSTILE_MISSILE_NODE_FEATURES = 14

    def _decode_rows(self, frames):
        if frames.ndim != 2 or frames.shape[1] != self.input_features:
            raise ValueError(f"Expected normalized (frames, {self.input_features}) input features")
        if self.policy_features != absolute_data.POLICY_FEATURES:
            raise ValueError("Absolute-bearing architecture requires notebook-41 inputs")
        prepared = frames.float() * self.feature_std + self.feature_mean
        own = prepared[:, absolute_data.OWN_SLICE]
        opponent_geometry = prepared[:, absolute_data.TARGET_SLICE]
        friendly_prepared = prepared[:, absolute_data.FRIENDLY_SLICE].reshape(-1, 4, 12)
        hostile_prepared = prepared[:, absolute_data.HOSTILE_SLICE].reshape(-1, 4, 14)
        radar = prepared[:, absolute_data.RADAR_SLICE]
        energy_features = prepared[:, absolute_data.ENERGY_SLICE]
        skills = prepared[:, self.policy_features :]
        friendly_present = friendly_prepared[..., 0] > 0.5
        hostile_present = hostile_prepared[..., 0] > 0.5
        friendly_geometry = friendly_prepared[..., 1:]
        hostile_geometry = hostile_prepared[..., 1:12]
        observer_features = torch.cat(
            (
                own,
                prepared[:, absolute_data.INCOMING_INDEX : absolute_data.INCOMING_INDEX + 1],
                radar,
                energy_features[:, :2],
                skills,
            ),
            -1,
        )
        opponent_features = torch.cat((opponent_geometry, energy_features[:, 2:]), -1)
        aircraft = torch.stack(
            (self.observer(observer_features), self.opponent(opponent_features)), 1
        )
        missiles = torch.cat(
            (
                self.friendly_missile(friendly_geometry),
                self.hostile_missile(hostile_prepared),
            ),
            1,
        )
        nodes = torch.cat((aircraft, missiles), 1)
        present = torch.cat(
            (torch.ones_like(friendly_present[:, :2]), friendly_present, hostile_present), -1
        )
        nodes = (nodes + self.role(self.roles).to(nodes.dtype)) * present.unsqueeze(-1)

        position_scale = prepared.new_tensor([50000, 50000, 10000])
        opponent_position = absolute_spherical_cartesian(
            torch.cat(
                (50000 * torch.expm1(opponent_geometry[:, :1]), opponent_geometry[:, 1:5]),
                -1,
            )
        )
        opponent_relative_velocity = absolute_spherical_cartesian(
            torch.cat(
                (1200 * torch.expm1(opponent_geometry[:, 6:7]), opponent_geometry[:, 7:]),
                -1,
            )
        )
        friendly_position = absolute_spherical_cartesian(
            torch.cat(
                (
                    50000 * torch.expm1(friendly_geometry[..., :1]),
                    friendly_geometry[..., 1:5],
                ),
                -1,
            )
        )
        friendly_velocity = absolute_spherical_cartesian(
            torch.cat(
                (
                    1200 * torch.expm1(friendly_geometry[..., 6:7]),
                    friendly_geometry[..., 7:],
                ),
                -1,
            )
        )
        hostile_position = absolute_spherical_cartesian(
            torch.cat(
                (
                    50000 * torch.expm1(hostile_geometry[..., :1]),
                    hostile_geometry[..., 1:5],
                ),
                -1,
            )
        )
        hostile_velocity = absolute_spherical_cartesian(
            torch.cat(
                (
                    1200 * torch.expm1(hostile_geometry[..., 6:7]),
                    hostile_geometry[..., 7:],
                ),
                -1,
            )
        )

        raw = prepared.new_zeros((len(prepared), POLICY_FEATURES + skills.shape[1]))
        raw[:, :9] = own
        raw[:, 9:12] = opponent_position / position_scale
        raw[:, 12:15] = opponent_relative_velocity / 600
        raw[:, 15] = torch.expm1(opponent_geometry[:, 0])
        raw[:, 16:18] = opponent_geometry[:, 1:3]
        raw[:, 18] = prepared[:, absolute_data.INCOMING_INDEX]
        raw[:, 87:110] = radar
        raw[:, 110:114] = energy_features
        raw[:, POLICY_FEATURES:] = skills

        friendly = prepared.new_zeros((len(prepared), 4, 7))
        friendly[..., :3] = friendly_position / position_scale
        friendly[..., 3:6] = friendly_velocity / 1200
        friendly[..., 6] = torch.expm1(friendly_geometry[..., 0])
        friendly *= friendly_present.unsqueeze(-1)

        hostile = prepared.new_zeros((len(prepared), 4, 10))
        hostile[..., 0] = hostile_prepared[..., 0]
        hostile[..., 1:4] = hostile_position / position_scale
        hostile[..., 4:7] = hostile_velocity / 1200
        hostile[..., 7] = torch.expm1(hostile_geometry[..., 0])
        hostile[..., 8:10] = hostile_prepared[..., 12:14]
        hostile *= hostile_present.unsqueeze(-1)
        return raw, friendly, hostile, nodes, present

    def _edge_geometry(self, raw, friendly, hostile):
        positions, velocities = self._world_states(raw, friendly, hostile)
        source_velocity = velocities[:, self.sources]
        line_of_sight = positions[:, self.destinations] - positions[:, self.sources]
        relative_velocity = velocities[:, self.destinations] - source_velocity
        line_of_sight_spherical = absolute_spherical_features(line_of_sight)
        relative_velocity_spherical = absolute_spherical_features(relative_velocity)

        distance = line_of_sight_spherical[..., 0]
        relative_speed = relative_velocity_spherical[..., 0]
        closing = -(line_of_sight * relative_velocity).sum(-1) / distance.clamp_min(1)
        speed_square = relative_velocity.square().sum(-1)
        approach_time = (
            -(line_of_sight * relative_velocity).sum(-1) / speed_square.clamp_min(1)
        ).clamp(min=0, max=self.threat_cpa_horizon_s)
        approach_distance = torch.linalg.vector_norm(
            line_of_sight + approach_time.unsqueeze(-1) * relative_velocity, dim=-1
        )
        source_alignment = (line_of_sight * source_velocity).sum(-1) / (
            distance * torch.linalg.vector_norm(source_velocity, dim=-1)
        ).clamp_min(1)
        source_alignment = source_alignment.clamp(-1, 1)

        observer_altitude = raw[:, None, 6] * 10000
        altitude = observer_altitude + positions[:, :, 2]
        kinetic = 0.5 * velocities.square().sum(-1)
        potential = 9.80665 * altitude
        energy = torch.stack((kinetic, potential, kinetic + potential), -1) / 1e6
        geometry = torch.stack(
            (
                line_of_sight_spherical[..., 1],
                line_of_sight_spherical[..., 2],
                line_of_sight_spherical[..., 3],
                line_of_sight_spherical[..., 4],
                relative_velocity_spherical[..., 1],
                relative_velocity_spherical[..., 2],
                torch.log1p(distance / 50000),
                closing / 1200,
                approach_time / self.threat_cpa_horizon_s,
                torch.log1p(approach_distance / 50000),
                source_alignment,
                torch.log1p(relative_speed / 1200),
                relative_velocity_spherical[..., 3],
                relative_velocity_spherical[..., 4],
            ),
            -1,
        )
        return torch.cat((geometry, energy[:, self.sources], energy[:, self.destinations]), dim=-1)

    def _edge_range_metres(self, encoded):
        return 50000 * torch.expm1(encoded.float())


def model_configuration(config):
    if config.get("architecture") not in MODEL_CONTRACTS:
        raise ValueError(f"Unknown joint forecasting architecture: {config.get('architecture')}")
    keys = (
        "width",
        "graph_width",
        "graph_layers",
        "graph_heads",
        "dropout",
        "threat_cpa_horizon_s",
        "threat_time_scale_s",
        "threat_prior_strength",
        "missile_distance_floor_m",
        "missile_distance_power",
        "tcn_kernel_size",
        "tcn_dilations",
    )
    return {key: config[key] for key in keys}


def _validate_architecture_data_pair(architecture, data):
    """Keep raw, observer-relative, and absolute-bearing contracts isolated."""
    data_contract = data.manifest.get("data_contract")
    expected = PREPARED_ARCHITECTURE_DATA_CONTRACTS.get(architecture)
    prepared_contracts = set(PREPARED_ARCHITECTURE_DATA_CONTRACTS.values())
    if (expected is None and data_contract in prepared_contracts) or (
        expected is not None and data_contract != expected
    ):
        raise ValueError(
            "Architecture and prepared data must match: use notebook-39 data with the "
            "observer-heading model, notebook-41 data with the absolute-bearing/log-range "
            "model, and notebook-37 data with the Cartesian models"
        )


def make_model(config, data):
    if not isinstance(data, JointForecastData):
        raise TypeError("Expected notebook-33 joint forecasting data")
    _validate_architecture_data_pair(config.get("architecture"), data)
    options = model_configuration(config)
    model_type = {
        ARCHITECTURE: JointForecastHGTHorizonTCN,
        SEPARATE_TCN_ARCHITECTURE: JointForecastHGTSeparateHorizonTCN,
        TRANSITION_TCN_ARCHITECTURE: JointForecastHGTTransitionSeparateHorizonTCN,
        HEADING_SPHERICAL_TRANSITION_TCN_ARCHITECTURE: (
            JointForecastHGTHeadingSphericalTransitionSeparateHorizonTCN
        ),
        ABSOLUTE_BEARING_LOG_RANGE_TRANSITION_TCN_ARCHITECTURE: (
            JointForecastHGTAbsoluteBearingLogRangeTransitionSeparateHorizonTCN
        ),
    }[config["architecture"]]
    return model_type(
        **options,
        num_classes=len(data.classes),
        num_intents=len(data.intent_classes),
        skill_hierarchy=data.manifest["skill_hierarchy"],
        policy_features=data.features.shape[1],
        mean=data.mean,
        std=data.std,
    )


def fit_class_weighting(data, config):
    """Fit notebook-28 family-frequency weights on retained training labels."""
    mode = config["class_weighting"]
    cap = config["max_class_weight_ratio"]
    if mode not in ("none", "family_sqrt_inverse"):
        raise ValueError("class_weighting must be none or family_sqrt_inverse")
    if (
        isinstance(cap, bool)
        or not isinstance(cap, (int, float))
        or not math.isfinite(cap)
        or cap < 1
    ):
        raise ValueError("max_class_weight_ratio must be finite and at least one")
    if mode == "none":
        return None
    hierarchy = data.manifest["skill_hierarchy"]
    family_map = np.asarray(hierarchy["skill_to_family"], dtype=np.int64)
    targets = np.asarray(data.skill_targets[data.indices["train"]])
    counts, family_counts, family_weights, weights = [], [], [], []
    for horizon in range(len(HORIZONS)):
        labels = targets[:, horizon]
        count = np.bincount(labels[labels >= 0], minlength=len(data.classes))
        grouped = np.bincount(
            family_map,
            weights=count,
            minlength=len(hierarchy["families"]),
        ).astype(np.int64)
        present = grouped > 0
        if not present.any():
            raise ValueError(f"No retained training skill labels at +{HORIZONS[horizon]:g}s")
        weight = np.zeros(len(grouped), dtype=np.float64)
        weight[present] = np.minimum(cap, np.sqrt(grouped.max() / grouped[present]))
        weight /= np.dot(grouped, weight) / grouped.sum()
        counts.append(count.tolist())
        family_counts.append(grouped.tolist())
        family_weights.append(weight.tolist())
        weights.append(weight[family_map].tolist())
    return {
        "mode": mode,
        "max_class_weight_ratio": float(cap),
        "classes": list(data.classes),
        "families": hierarchy["families"],
        "skill_to_family": hierarchy["skill_to_family"],
        "horizons_s": HORIZONS.tolist(),
        "counts": counts,
        "family_counts": family_counts,
        "family_weights": family_weights,
        "weights": weights,
        "fitted_on": "retained training skill labels only; missing=-1 excluded",
        "normalisation": (
            "training-frequency weighted mean one across families at each horizon; "
            "both directions share their family weight"
        ),
        "zero_support": "unseen families have zero weight",
    }


def class_weight_table(state):
    if state is None:
        return pd.DataFrame()
    rows = []
    for horizon_index, seconds in enumerate(state["horizons_s"]):
        total = sum(state["counts"][horizon_index])
        for class_index, skill in enumerate(state["classes"]):
            rows.append(
                {
                    "horizon_s": seconds,
                    "skill": skill,
                    "family": state["families"][state["skill_to_family"][class_index]],
                    "training_support": state["counts"][horizon_index][class_index],
                    "training_frequency": (
                        state["counts"][horizon_index][class_index] / total if total else 0
                    ),
                    "weight": state["weights"][horizon_index][class_index],
                }
            )
    return pd.DataFrame(rows)


def fit_handedness_weighting(data, config):
    """Fit L/R weights inside each mirrored family/horizon on training only."""
    mode = config["handedness_weighting"]
    cap = config["max_handedness_weight_ratio"]
    if mode not in ("none", "sqrt_inverse", "inverse"):
        raise ValueError("handedness_weighting must be none, sqrt_inverse or inverse")
    if (
        isinstance(cap, bool)
        or not isinstance(cap, (int, float))
        or not math.isfinite(cap)
        or cap < 1
    ):
        raise ValueError("max_handedness_weight_ratio must be finite and at least one")
    if mode == "none":
        return None
    hierarchy = data.manifest["skill_hierarchy"]
    targets = np.asarray(data.skill_targets[data.indices["train"]])
    pairs = len(hierarchy["paired_families"])
    counts = np.zeros((len(HORIZONS), pairs, 2), dtype=np.int64)
    skill_pair = np.asarray(hierarchy["skill_to_pair"], dtype=np.int64)
    skill_direction = np.asarray(hierarchy["skill_to_direction"], dtype=np.int64)
    for horizon in range(len(HORIZONS)):
        labels = targets[:, horizon]
        leaf_counts = np.bincount(labels[labels >= 0], minlength=len(data.classes))
        for class_index, (pair, direction) in enumerate(zip(skill_pair, skill_direction)):
            if pair >= 0:
                counts[horizon, pair, direction] = leaf_counts[class_index]
    weights = np.zeros_like(counts, dtype=np.float64)
    power = 0.5 if mode == "sqrt_inverse" else 1.0
    for horizon in range(len(HORIZONS)):
        for pair in range(pairs):
            support = counts[horizon, pair]
            present = support > 0
            if present.any():
                raw = np.zeros(2, dtype=np.float64)
                raw[present] = np.minimum(cap, (support.max() / support[present]) ** power)
                weights[horizon, pair] = raw / (np.dot(support, raw) / support.sum())
    return {
        "mode": mode,
        "max_handedness_weight_ratio": float(cap),
        "horizons_s": HORIZONS.tolist(),
        "paired_families": hierarchy["paired_families"],
        "directions": hierarchy["directions"],
        "counts": counts.tolist(),
        "weights": weights.tolist(),
        "fitted_on": "retained training directional labels only",
        "normalisation": "conditional training-frequency weighted mean one per pair/horizon",
        "application": "multiplies only the handedness penalty after family weighting",
        "zero_support": "unseen directions receive zero target weight",
    }


def handedness_weight_table(state):
    if state is None:
        return pd.DataFrame()
    rows = []
    for horizon_index, seconds in enumerate(state["horizons_s"]):
        for pair_index, family in enumerate(state["paired_families"]):
            total = sum(state["counts"][horizon_index][pair_index])
            for direction_index, direction in enumerate(state["directions"]):
                count = state["counts"][horizon_index][pair_index][direction_index]
                rows.append(
                    {
                        "horizon_s": seconds,
                        "family": family,
                        "direction": direction,
                        "training_support": count,
                        "conditional_frequency": count / total if total else 0,
                        "weight": state["weights"][horizon_index][pair_index][direction_index],
                    }
                )
    return pd.DataFrame(rows)


def hierarchy_mapping_tensors(policy, device):
    return {
        name: torch.tensor(policy[f"skill_to_{name}"], dtype=torch.long, device=device)
        for name in ("family", "pair", "direction")
    }


def _class_weight_tensor(state, device):
    return (
        None
        if state is None
        else torch.tensor(state["weights"], dtype=torch.float32, device=device)
    )


def _handedness_weight_tensor(state, device):
    return (
        None
        if state is None
        else torch.tensor(state["weights"], dtype=torch.float32, device=device)
    )


def fit_transition_weighting(data, config):
    """Fit positive-class weights on retained training transition labels only."""
    if not hasattr(data, "transition_targets"):
        return None
    mode = config["transition_positive_weighting"]
    cap = config["max_transition_positive_weight"]
    if mode not in ("none", "sqrt_inverse", "inverse"):
        raise ValueError("transition_positive_weighting must be none, sqrt_inverse or inverse")
    targets = np.asarray(data.transition_targets[data.indices["train"]])
    negative = (targets == 0).sum(axis=0)
    positive = (targets == 1).sum(axis=0)
    if mode == "none":
        weights = np.ones(len(HORIZONS), dtype=np.float64)
    else:
        power = 0.5 if mode == "sqrt_inverse" else 1.0
        ratio = np.divide(
            negative,
            positive,
            out=np.ones(len(HORIZONS), dtype=np.float64),
            where=positive > 0,
        )
        weights = np.minimum(cap, np.maximum(1.0, ratio**power))
    return {
        "mode": mode,
        "max_transition_positive_weight": float(cap),
        "horizons_s": HORIZONS.tolist(),
        "negative_counts": negative.tolist(),
        "positive_counts": positive.tolist(),
        "positive_weights": weights.tolist(),
        "fitted_on": "retained training transition labels only; missing=-1 excluded",
    }


def _transition_weight_tensor(state, device):
    return (
        None
        if state is None
        else torch.tensor(state["positive_weights"], dtype=torch.float32, device=device)
    )


def transition_weight_table(state):
    if state is None:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "horizon_s": state["horizons_s"],
            "persistent_training_windows": state["negative_counts"],
            "transition_training_windows": state["positive_counts"],
            "positive_weight": state["positive_weights"],
        }
    )


def masked_huber_loss(prediction, target, valid, beta=1.0):
    if prediction.shape != target.shape or prediction.shape[-2:] != (3, 6):
        raise ValueError("Expected matching (batch, 3, 6) motion predictions and targets")
    if valid.shape != prediction.shape[:2] or not valid.any():
        raise ValueError("Expected at least one valid motion target")
    values = nn.functional.smooth_l1_loss(
        prediction.float(), target.float(), beta=beta, reduction="none"
    ).mean(-1)
    return (values * valid).sum() / valid.sum()


def masked_loss(logits, targets):
    """Equal-horizon cross entropy with independently missing labels."""
    losses = nn.functional.cross_entropy(
        logits.float().transpose(1, 2), targets, ignore_index=-1, reduction="none"
    )
    counts = (targets >= 0).sum(0)
    active = counts > 0
    per_horizon = losses.sum(0) / counts.clamp_min(1)
    return (per_horizon * active).sum() / active.sum().clamp_min(1)


def masked_transition_loss(logits, targets, positive_weights=None):
    """Equal-horizon binary transition loss with independently missing labels."""
    if logits.shape != targets.shape or logits.shape[1] != len(HORIZONS):
        raise ValueError("Expected matching (batch, horizons) transition logits and targets")
    valid = targets >= 0
    safe = targets.clamp_min(0).float()
    losses = nn.functional.binary_cross_entropy_with_logits(logits.float(), safe, reduction="none")
    if positive_weights is not None:
        if positive_weights.shape != (len(HORIZONS),):
            raise ValueError("Expected one transition positive weight per horizon")
        losses = losses * torch.where(safe > 0, positive_weights[None], 1)
    counts = valid.sum(0)
    active = counts > 0
    per_horizon = (losses * valid).sum(0) / counts.clamp_min(1)
    return (per_horizon * active).sum() / active.sum().clamp_min(1)


def training_minibatches(data, config, rng):
    """Return one epoch of uniform or natural/priority mixed minibatches."""
    training = np.asarray(data.indices["train"], dtype=np.int64)
    batch_size = config["batch_size"]
    if config["sampling_strategy"] == "uniform":
        order = rng.permutation(training)
        return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]
    if not hasattr(data, "priority_sampling_scores"):
        raise ValueError("mixed_priority sampling requires transition-prepared data")
    priority = training[data.priority_sampling_scores[training] > 0]
    if not len(priority):
        raise ValueError("No priority training windows are available")
    probabilities = data.priority_sampling_scores[priority].astype(np.float64)
    probabilities /= probabilities.sum()
    natural_fraction = config["natural_draw_weight"] / (
        config["natural_draw_weight"] + config["priority_draw_weight"]
    )
    natural_order = rng.permutation(training)
    natural_cursor = 0
    batches = []
    for start in range(0, len(training), batch_size):
        size = min(batch_size, len(training) - start)
        natural_count = min(size, max(1, round(size * natural_fraction)))
        priority_count = size - natural_count
        natural = natural_order[natural_cursor : natural_cursor + natural_count]
        natural_cursor += natural_count
        selected = (
            rng.choice(priority, size=priority_count, replace=True, p=probabilities)
            if priority_count
            else np.empty(0, dtype=np.int64)
        )
        batch = np.concatenate((natural, selected))
        batches.append(batch[rng.permutation(len(batch))])
    return batches


def masked_joint_skill_nll(log_probabilities, targets):
    if log_probabilities.shape[:2] != targets.shape:
        raise ValueError("Skill probabilities and targets have incompatible shapes")
    valid = targets >= 0
    selected = -log_probabilities.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    counts = valid.sum(0)
    active = counts > 0
    per_horizon = (selected * valid).sum(0) / counts.clamp_min(1)
    return (per_horizon * active).sum() / active.sum().clamp_min(1)


def hierarchical_target_losses(family_logits, direction_logits, targets, mapping):
    """Per-label family and true-family direction losses from notebook 28."""
    valid = targets >= 0
    safe = targets.clamp_min(0)
    family_targets = torch.where(valid, mapping["family"][safe], -1)
    pair = mapping["pair"][safe]
    direction_targets = torch.where(valid & (pair >= 0), mapping["direction"][safe], -1)
    family_ce = nn.functional.cross_entropy(
        family_logits.float().transpose(1, 2),
        family_targets,
        ignore_index=-1,
        reduction="none",
    )
    if direction_logits.shape[2]:
        selected = direction_logits.gather(
            2, pair.clamp_min(0)[:, :, None, None].expand(-1, -1, 1, 2)
        ).squeeze(2)
        direction_ce = nn.functional.cross_entropy(
            selected.float().transpose(1, 2),
            direction_targets,
            ignore_index=-1,
            reduction="none",
        )
    else:
        direction_ce = torch.zeros_like(family_ce)
    return family_ce, direction_ce, family_targets, direction_targets


def hierarchical_loss_settings(config):
    mode = config.get("hierarchical_loss", "partial_credit")
    if mode not in ("joint_nll", "partial_credit"):
        raise ValueError("hierarchical_loss must be joint_nll or partial_credit")
    result = {"hierarchical_loss": mode}
    for name, default in (("family_reward", 1.0), ("handedness_reward", 1.0)):
        value = config.get(name, default)
        valid = (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and value >= 0
            and (name != "family_reward" or value > 0)
        )
        if not valid:
            requirement = "positive" if name == "family_reward" else "nonnegative"
            raise ValueError(f"{name} must be finite and {requirement}")
        result[name] = float(value)
    return result


def hierarchical_example_loss(
    family_ce,
    direction_ce,
    paired,
    *,
    hierarchical_loss="partial_credit",
    family_reward=1.0,
    handedness_reward=1.0,
    handedness_weight=None,
):
    if hierarchical_loss == "joint_nll":
        side = direction_ce if handedness_weight is None else direction_ce * handedness_weight
        return family_ce + torch.where(paired, side, 0)
    if handedness_reward == 0:
        return family_ce
    log_family = math.log(family_reward)
    log_direction = math.log(handedness_reward)
    normalizer = float(np.logaddexp(log_family, log_direction))
    log_credit = torch.logaddexp(direction_ce.new_tensor(log_family), log_direction - direction_ce)
    side_penalty = (normalizer - log_credit).clamp_min(0)
    if handedness_weight is not None:
        side_penalty = side_penalty * handedness_weight
    return family_ce + torch.where(paired, side_penalty, 0)


def target_handedness_weights(targets, mapping, weights):
    if weights is None:
        return None
    if weights.ndim != 3 or tuple(weights.shape[::2]) != (len(HORIZONS), 2):
        raise ValueError("Expected handedness weights in (horizons, pairs, 2) order")
    if weights.shape[1] == 0:
        return torch.ones_like(targets, dtype=torch.float32)
    safe = targets.clamp_min(0)
    pair = mapping["pair"][safe]
    direction = mapping["direction"][safe]
    selected = weights[
        torch.arange(len(HORIZONS), device=targets.device)[None],
        pair.clamp_min(0),
        direction.clamp_min(0),
    ]
    return torch.where((targets >= 0) & (pair >= 0), selected, 1)


def hierarchical_example_losses(
    family_logits,
    direction_logits,
    targets,
    mapping,
    class_weights=None,
    handedness_weights=None,
    **settings,
):
    family_ce, direction_ce, _, direction_targets = hierarchical_target_losses(
        family_logits, direction_logits, targets, mapping
    )
    hand_weight = target_handedness_weights(targets, mapping, handedness_weights)
    combined = hierarchical_example_loss(
        family_ce,
        direction_ce,
        direction_targets >= 0,
        handedness_weight=hand_weight,
        **settings,
    )
    if class_weights is not None:
        if class_weights.ndim != 2 or class_weights.shape[0] != len(HORIZONS):
            raise ValueError("Expected class weights in (horizons, skills) order")
        combined = combined * class_weights.gather(1, targets.clamp_min(0).T).T
    return combined


def masked_hierarchical_skill_loss(
    family_logits,
    direction_logits,
    targets,
    mapping,
    class_weights=None,
    handedness_weights=None,
    **settings,
):
    combined = hierarchical_example_losses(
        family_logits,
        direction_logits,
        targets,
        mapping,
        class_weights,
        handedness_weights,
        **settings,
    )
    counts = (targets >= 0).sum(0)
    active = counts > 0
    per_horizon = combined.sum(0) / counts.clamp_min(1)
    return (per_horizon * active).sum() / active.sum().clamp_min(1)


def l1_penalty(model):
    values = [parameter.abs().sum() for parameter in model.parameters() if parameter.ndim > 1]
    return torch.stack(values).sum() if values else next(model.parameters()).new_zeros(())


def effective_precision(device, requested):
    device = torch.device(device)
    if requested not in ("bf16", "fp32"):
        raise ValueError("precision must be bf16 or fp32")
    if requested == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return "bf16"
    return "fp32"


def _autocast(device, precision):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=precision == "bf16",
    )


def joint_data_loss(
    outputs,
    batch,
    config,
    mapping,
    class_weights=None,
    handedness_weights=None,
    transition_positive_weights=None,
):
    settings = hierarchical_loss_settings(config)
    motion = masked_huber_loss(
        outputs["motion"],
        batch["motion_targets"],
        batch["motion_valid"],
        config["huber_beta"],
    )
    skill = masked_hierarchical_skill_loss(
        outputs["family_logits"],
        outputs["direction_logits"],
        batch["skill_targets"],
        mapping,
        class_weights,
        handedness_weights,
        **settings,
    )
    intent = masked_loss(outputs["intent_logits"], batch["intent_targets"])
    transition = motion.new_zeros(())
    if "transition_logits" in outputs:
        if "transition_targets" not in batch:
            raise ValueError("Transition architecture requires transition targets")
        transition = masked_transition_loss(
            outputs["transition_logits"],
            batch["transition_targets"],
            transition_positive_weights,
        )
    total = config["motion_loss_weight"] * motion + config["skill_loss_weight"] * (
        skill
        + config["intent_loss_weight"] * intent
        + config["transition_loss_weight"] * transition
    )
    return {
        "total": total,
        "motion": motion,
        "skill": skill,
        "intent": intent,
        "transition": transition,
    }


def _metric_accumulators(num_classes):
    motion = [
        {
            "count": 0,
            "normalized_squared": 0.0,
            "position": 0.0,
            "position_squared": 0.0,
            "velocity": 0.0,
            "velocity_squared": 0.0,
            "baseline_position": 0.0,
            "baseline_position_squared": 0.0,
            "baseline_velocity": 0.0,
            "baseline_velocity_squared": 0.0,
            "component_squared": np.zeros(6, dtype=np.float64),
        }
        for _ in HORIZONS
    ]
    skill = [
        {
            "count": 0,
            "nll": 0.0,
            "correct": 0,
            "family_correct": 0,
            "direction_count": 0,
            "direction_correct": 0,
            "intent_correct": 0,
            "credit": 0.0,
            "confusion": np.zeros((num_classes, num_classes), dtype=np.int64),
            "class_nll": np.zeros(num_classes, dtype=np.float64),
            "class_count": np.zeros(num_classes, dtype=np.int64),
        }
        for _ in HORIZONS
    ]
    return motion, skill


def _macro_f1(confusion):
    true_positive = np.diag(confusion).astype(np.float64)
    predicted = confusion.sum(0)
    actual = confusion.sum(1)
    precision = np.divide(
        true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0
    )
    recall = np.divide(true_positive, actual, out=np.zeros_like(true_positive), where=actual > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) > 0,
    )
    return float(f1[actual > 0].mean()) if (actual > 0).any() else float("nan")


def evaluate(
    model,
    data,
    split,
    device,
    batch_size,
    config,
    class_weight_state=None,
    handedness_weight_state=None,
    transition_weight_state=None,
    collect=False,
):
    """Stream physical motion and exact/hierarchical skill metrics."""
    model.eval()
    device = torch.device(device)
    evaluation_precision = effective_precision(device, config.get("evaluation_precision", "fp32"))
    ids = data.indices[split]
    if not len(ids):
        raise ValueError(f"No samples in {split}")
    mapping = hierarchy_mapping_tensors(data.manifest["skill_hierarchy"], device)
    class_weights = _class_weight_tensor(class_weight_state, device)
    handedness_weights = _handedness_weight_tensor(handedness_weight_state, device)
    transition_positive_weights = _transition_weight_tensor(transition_weight_state, device)
    settings = hierarchical_loss_settings(config)
    hierarchy = data.manifest["skill_hierarchy"]
    skill_family = np.asarray(hierarchy["skill_to_family"], dtype=np.int64)
    skill_pair = np.asarray(hierarchy["skill_to_pair"], dtype=np.int64)
    skill_direction = np.asarray(hierarchy["skill_to_direction"], dtype=np.int64)
    intent_map = np.asarray(data.manifest["intent_supervision"]["skill_to_intent"])
    family_reward = settings["family_reward"]
    handedness_reward = settings["handedness_reward"]
    credit_denominator = family_reward + handedness_reward
    motion_acc, skill_acc = _metric_accumulators(len(data.classes))
    loss_sums = {
        "motion": np.zeros(len(HORIZONS), dtype=np.float64),
        "skill": np.zeros(len(HORIZONS), dtype=np.float64),
        "intent": np.zeros(len(HORIZONS), dtype=np.float64),
        "transition": np.zeros(len(HORIZONS), dtype=np.float64),
    }
    loss_counts = {
        "motion": np.zeros(len(HORIZONS), dtype=np.int64),
        "skill": np.zeros(len(HORIZONS), dtype=np.int64),
        "intent": np.zeros(len(HORIZONS), dtype=np.int64),
        "transition": np.zeros(len(HORIZONS), dtype=np.int64),
    }
    transition_acc = [
        {"count": 0, "positive": 0, "correct": 0, "tp": 0, "fp": 0, "fn": 0, "nll": 0.0}
        for _ in HORIZONS
    ]
    conditioned_skill_acc = [
        [
            {
                "count": 0,
                "nll": 0.0,
                "confusion": np.zeros((len(data.classes), len(data.classes)), dtype=np.int64),
            }
            for _ in range(2)
        ]
        for _ in HORIZONS
    ]
    collected = {
        name: []
        for name in (
            "motion",
            "skill_probabilities",
            "family_probabilities",
            "direction_probabilities",
            "intent_probabilities",
            "transition_probabilities",
        )
    }
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start : start + batch_size]
            batch = data.batch(batch_ids, device)
            with _autocast(device, evaluation_precision):
                outputs = model(batch["inputs"])
            motion_element = nn.functional.smooth_l1_loss(
                outputs["motion"].float(),
                batch["motion_targets"],
                beta=config["huber_beta"],
                reduction="none",
            ).mean(-1)
            skill_element = hierarchical_example_losses(
                outputs["family_logits"].float(),
                outputs["direction_logits"].float(),
                batch["skill_targets"],
                mapping,
                class_weights,
                handedness_weights,
                **settings,
            )
            intent_element = nn.functional.cross_entropy(
                outputs["intent_logits"].float().transpose(1, 2),
                batch["intent_targets"],
                ignore_index=-1,
                reduction="none",
            )
            loss_items = [
                ("motion", motion_element, batch["motion_valid"]),
                ("skill", skill_element, batch["skill_targets"] >= 0),
                ("intent", intent_element, batch["intent_targets"] >= 0),
            ]
            transition_probabilities = None
            if "transition_logits" in outputs:
                transition_targets = batch["transition_targets"]
                transition_valid = transition_targets >= 0
                transition_safe = transition_targets.clamp_min(0).float()
                transition_element = nn.functional.binary_cross_entropy_with_logits(
                    outputs["transition_logits"].float(),
                    transition_safe,
                    reduction="none",
                )
                if transition_positive_weights is not None:
                    transition_element = transition_element * torch.where(
                        transition_safe > 0,
                        transition_positive_weights[None],
                        1,
                    )
                loss_items.append(("transition", transition_element, transition_valid))
                transition_probabilities = outputs["transition_logits"].float().sigmoid()
            for name, values, mask in loss_items:
                loss_sums[name] += (values * mask).sum(0).cpu().numpy()
                loss_counts[name] += mask.sum(0).cpu().numpy()

            prediction_scaled = outputs["motion"].float().cpu().numpy()
            predicted_motion = (
                data.baseline[batch_ids] + prediction_scaled * data.target_scale[None]
            )
            truth_motion = data.motion_targets[batch_ids]
            baseline = data.baseline[batch_ids]
            motion_mask = data.motion_valid[batch_ids]
            normalized_error = prediction_scaled - (
                data.motion_residuals[batch_ids] / data.target_scale[None]
            )
            physical_error = predicted_motion - truth_motion
            baseline_error = baseline - truth_motion

            skill_log = outputs["skill_log_probs"].float().cpu().numpy()
            skill_prediction = skill_log.argmax(-1)
            family_prediction = outputs["family_logits"].float().argmax(-1).cpu().numpy()
            direction_prediction = outputs["direction_logits"].float().argmax(-1).cpu().numpy()
            intent_prediction = outputs["intent_logits"].float().argmax(-1).cpu().numpy()
            skill_truth = data.skill_targets[batch_ids]

            if transition_probabilities is not None:
                transition_probability = transition_probabilities.cpu().numpy()
                transition_truth = data.transition_targets[batch_ids]
                transition_prediction = transition_probability >= 0.5
                for horizon in range(len(HORIZONS)):
                    valid_transition = transition_truth[:, horizon] >= 0
                    truth_transition = transition_truth[valid_transition, horizon]
                    predicted_transition = transition_prediction[valid_transition, horizon]
                    probability = np.clip(
                        transition_probability[valid_transition, horizon], 1e-7, 1 - 1e-7
                    )
                    accumulator = transition_acc[horizon]
                    accumulator["count"] += len(truth_transition)
                    accumulator["positive"] += int(truth_transition.sum())
                    accumulator["correct"] += int((predicted_transition == truth_transition).sum())
                    accumulator["tp"] += int((predicted_transition & (truth_transition == 1)).sum())
                    accumulator["fp"] += int((predicted_transition & (truth_transition == 0)).sum())
                    accumulator["fn"] += int(
                        ((~predicted_transition) & (truth_transition == 1)).sum()
                    )
                    accumulator["nll"] += float(
                        -(
                            truth_transition * np.log(probability)
                            + (1 - truth_transition) * np.log(1 - probability)
                        ).sum()
                    )

            for horizon in range(len(HORIZONS)):
                selected = motion_mask[:, horizon]
                if selected.any():
                    errors = physical_error[selected, horizon]
                    reference = baseline_error[selected, horizon]
                    position = np.linalg.norm(errors[:, :3], axis=1)
                    velocity = np.linalg.norm(errors[:, 3:], axis=1)
                    baseline_position = np.linalg.norm(reference[:, :3], axis=1)
                    baseline_velocity = np.linalg.norm(reference[:, 3:], axis=1)
                    values = motion_acc[horizon]
                    values["count"] += int(selected.sum())
                    values["normalized_squared"] += float(
                        np.square(normalized_error[selected, horizon]).sum()
                    )
                    values["position"] += float(position.sum())
                    values["position_squared"] += float(np.square(position).sum())
                    values["velocity"] += float(velocity.sum())
                    values["velocity_squared"] += float(np.square(velocity).sum())
                    values["baseline_position"] += float(baseline_position.sum())
                    values["baseline_position_squared"] += float(np.square(baseline_position).sum())
                    values["baseline_velocity"] += float(baseline_velocity.sum())
                    values["baseline_velocity_squared"] += float(np.square(baseline_velocity).sum())
                    values["component_squared"] += np.square(errors).sum(axis=0)

                valid = skill_truth[:, horizon] >= 0
                if valid.any():
                    truth = skill_truth[valid, horizon]
                    predicted = skill_prediction[valid, horizon]
                    predicted_family = family_prediction[valid, horizon]
                    true_family = skill_family[truth]
                    pair = skill_pair[truth]
                    true_direction = skill_direction[truth]
                    true_intent = intent_map[truth]
                    nll = -skill_log[valid, horizon, truth]
                    values = skill_acc[horizon]
                    values["count"] += len(truth)
                    values["nll"] += float(nll.sum())
                    values["correct"] += int((predicted == truth).sum())
                    family_correct = predicted_family == true_family
                    values["family_correct"] += int(family_correct.sum())
                    values["intent_correct"] += int(
                        (intent_prediction[valid, horizon] == true_intent).sum()
                    )
                    directional = pair >= 0
                    if directional.any():
                        predicted_direction = direction_prediction[
                            np.flatnonzero(valid)[directional], horizon, pair[directional]
                        ]
                        direction_correct = predicted_direction == true_direction[directional]
                        values["direction_count"] += int(directional.sum())
                        values["direction_correct"] += int(direction_correct.sum())
                    else:
                        direction_correct = np.empty(0, dtype=bool)
                    credit = family_reward * family_correct.astype(np.float64)
                    if handedness_reward:
                        side_credit = np.zeros(len(truth), dtype=np.float64)
                        side_credit[directional] = family_correct[directional] & direction_correct
                        credit += handedness_reward * side_credit
                        denominator = np.where(directional, credit_denominator, family_reward)
                    else:
                        denominator = np.full(len(truth), family_reward)
                    values["credit"] += float((credit / denominator).sum())
                    np.add.at(values["confusion"], (truth, predicted), 1)
                    np.add.at(values["class_nll"], truth, nll)
                    np.add.at(values["class_count"], truth, 1)
                    if hasattr(data, "transition_targets"):
                        transition_state = data.transition_targets[batch_ids[valid], horizon]
                        for state in (0, 1):
                            state_mask = transition_state == state
                            condition = conditioned_skill_acc[horizon][state]
                            condition["count"] += int(state_mask.sum())
                            condition["nll"] += float(nll[state_mask].sum())
                            np.add.at(
                                condition["confusion"],
                                (truth[state_mask], predicted[state_mask]),
                                1,
                            )

            if collect:
                collected["motion"].append(predicted_motion.astype(np.float32))
                collected["skill_probabilities"].append(np.exp(skill_log).astype(np.float32))
                collected["family_probabilities"].append(
                    outputs["family_logits"].float().softmax(-1).cpu().numpy().astype(np.float32)
                )
                collected["direction_probabilities"].append(
                    outputs["direction_logits"].float().softmax(-1).cpu().numpy().astype(np.float32)
                )
                collected["intent_probabilities"].append(
                    outputs["intent_logits"].float().softmax(-1).cpu().numpy().astype(np.float32)
                )
                if transition_probabilities is not None:
                    collected["transition_probabilities"].append(
                        transition_probabilities.cpu().numpy().astype(np.float32)
                    )

    motion_rows = []
    skill_rows = []
    per_class_rows = []
    for horizon, seconds in enumerate(HORIZONS):
        motion_values = motion_acc[horizon]
        count = motion_values["count"]
        if not count:
            raise ValueError(f"No valid {split} motion targets at +{seconds:g}s")
        component_rmse = np.sqrt(motion_values["component_squared"] / count)
        motion_rows.append(
            {
                "split": split,
                "horizon_s": float(seconds),
                "samples": count,
                "normalized_rmse": math.sqrt(motion_values["normalized_squared"] / (count * 6)),
                "position_mae_m": motion_values["position"] / count,
                "position_rmse_m": math.sqrt(motion_values["position_squared"] / count),
                "velocity_mae_mps": motion_values["velocity"] / count,
                "velocity_rmse_mps": math.sqrt(motion_values["velocity_squared"] / count),
                "baseline_position_mae_m": motion_values["baseline_position"] / count,
                "baseline_position_rmse_m": math.sqrt(
                    motion_values["baseline_position_squared"] / count
                ),
                "baseline_velocity_mae_mps": motion_values["baseline_velocity"] / count,
                "baseline_velocity_rmse_mps": math.sqrt(
                    motion_values["baseline_velocity_squared"] / count
                ),
                **{
                    f"{field}_rmse": float(component_rmse[index])
                    for index, field in enumerate(MOTION_TARGET_FIELDS)
                },
            }
        )
        skill_values = skill_acc[horizon]
        skill_count = skill_values["count"]
        if not skill_count:
            raise ValueError(f"No valid {split} skill targets at +{seconds:g}s")
        skill_rows.append(
            {
                "split": split,
                "horizon_s": float(seconds),
                "samples": skill_count,
                "nll": skill_values["nll"] / skill_count,
                "accuracy": skill_values["correct"] / skill_count,
                "macro_f1": _macro_f1(skill_values["confusion"]),
                "family_accuracy": skill_values["family_correct"] / skill_count,
                "direction_accuracy": (
                    skill_values["direction_correct"] / skill_values["direction_count"]
                    if skill_values["direction_count"]
                    else float("nan")
                ),
                "intent_accuracy": skill_values["intent_correct"] / skill_count,
                "hierarchical_credit": skill_values["credit"] / skill_count,
            }
        )
        confusion = skill_values["confusion"]
        true_positive = np.diag(confusion).astype(np.float64)
        predicted_count = confusion.sum(0)
        true_count = confusion.sum(1)
        for class_index, skill in enumerate(data.classes):
            precision = (
                true_positive[class_index] / predicted_count[class_index]
                if predicted_count[class_index]
                else 0.0
            )
            recall = (
                true_positive[class_index] / true_count[class_index]
                if true_count[class_index]
                else 0.0
            )
            per_class_rows.append(
                {
                    "split": split,
                    "horizon_s": float(seconds),
                    "skill": skill,
                    "support": int(true_count[class_index]),
                    "nll": (
                        skill_values["class_nll"][class_index] / true_count[class_index]
                        if true_count[class_index]
                        else float("nan")
                    ),
                    "precision": precision,
                    "recall": recall,
                    "f1": (
                        2 * precision * recall / (precision + recall) if precision + recall else 0.0
                    ),
                }
            )

    transition_rows = []
    conditioned_skill_rows = []
    if "transition_logits" in outputs:
        for horizon, seconds in enumerate(HORIZONS):
            values = transition_acc[horizon]
            count = values["count"]
            precision = (
                values["tp"] / (values["tp"] + values["fp"]) if values["tp"] + values["fp"] else 0.0
            )
            recall = (
                values["tp"] / (values["tp"] + values["fn"]) if values["tp"] + values["fn"] else 0.0
            )
            transition_rows.append(
                {
                    "split": split,
                    "horizon_s": float(seconds),
                    "samples": count,
                    "transitions": values["positive"],
                    "transition_rate": values["positive"] / count,
                    "nll": values["nll"] / count,
                    "accuracy": values["correct"] / count,
                    "precision": precision,
                    "recall": recall,
                    "f1": (
                        2 * precision * recall / (precision + recall) if precision + recall else 0.0
                    ),
                }
            )
            for state, name in enumerate(("persistent", "transition")):
                condition = conditioned_skill_acc[horizon][state]
                conditioned_skill_rows.append(
                    {
                        "split": split,
                        "horizon_s": float(seconds),
                        "condition": name,
                        "samples": condition["count"],
                        "exact_skill_nll": (
                            condition["nll"] / condition["count"]
                            if condition["count"]
                            else float("nan")
                        ),
                        "exact_skill_accuracy": (
                            np.trace(condition["confusion"]) / condition["count"]
                            if condition["count"]
                            else float("nan")
                        ),
                        "exact_skill_macro_f1": _macro_f1(condition["confusion"]),
                    }
                )

    # The motion training objective averages every valid sample-horizon pair,
    # while notebook 28's categorical objectives first average each horizon.
    averaged_losses = {"motion": float(loss_sums["motion"].sum() / loss_counts["motion"].sum())}
    for name in ("skill", "intent", "transition"):
        active = loss_counts[name] > 0
        averaged_losses[name] = (
            float(np.mean(loss_sums[name][active] / loss_counts[name][active]))
            if active.any()
            else 0.0
        )
    averaged_losses["total"] = config["motion_loss_weight"] * averaged_losses["motion"] + config[
        "skill_loss_weight"
    ] * (
        averaged_losses["skill"]
        + config["intent_loss_weight"] * averaged_losses["intent"]
        + config.get("transition_loss_weight", 0.0) * averaged_losses["transition"]
    )
    return {
        "losses": averaged_losses,
        "motion_metrics": pd.DataFrame(motion_rows),
        "skill_metrics": pd.DataFrame(skill_rows),
        "transition_metrics": pd.DataFrame(transition_rows),
        "conditioned_skill_metrics": pd.DataFrame(conditioned_skill_rows),
        "skill_per_class": pd.DataFrame(per_class_rows),
        "predictions": (
            {name: np.concatenate(values) for name, values in collected.items() if values}
            if collect
            else None
        ),
        "ids": ids,
    }


def selection_score(result, config, num_classes):
    motion = float(result["motion_metrics"].normalized_rmse.mean())
    skill = float(result["skill_metrics"].nll.mean()) / math.log(num_classes)
    motion_weight = config["selection_motion_weight"]
    skill_weight = config["selection_skill_weight"]
    return (motion_weight * motion + skill_weight * skill) / (motion_weight + skill_weight)


def _warmup_cosine(update, total, warmup, start_ratio, minimum_ratio):
    if warmup and update < warmup:
        return start_ratio + (1 - start_ratio) * update / max(1, warmup - 1)
    progress = (update - warmup) / max(1, total - warmup - 1)
    return minimum_ratio + 0.5 * (1 - minimum_ratio) * (1 + math.cos(math.pi * progress))


def _atomic_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _validate_training_config(config):
    if config.get("architecture") not in MODEL_CONTRACTS:
        raise ValueError(f"Unknown joint forecasting architecture: {config.get('architecture')}")
    integer_fields = (
        "seed",
        "epochs",
        "batch_size",
        "evaluation_batch_size",
        "evaluation_interval",
        "cpu_threads",
        "early_stopping_min_epochs",
        "early_stopping_patience",
    )
    for name in integer_fields:
        value = config[name]
        minimum = 0 if name == "seed" else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer at least {minimum}")
    positive_fields = (
        "learning_rate",
        "gradient_clip",
        "huber_beta",
        "motion_loss_weight",
        "skill_loss_weight",
        "selection_motion_weight",
        "selection_skill_weight",
        "natural_draw_weight",
        "priority_draw_weight",
    )
    for name in positive_fields:
        value = config[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be finite and positive")
    for name in (
        "weight_decay",
        "l1_lambda",
        "intent_loss_weight",
        "transition_loss_weight",
    ):
        value = config[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be finite and nonnegative")
    for name in (
        "warmup_fraction",
        "warmup_start_ratio",
        "min_lr_ratio",
    ):
        value = config[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{name} must be finite and between zero and one")
    if config["sampling_strategy"] not in ("uniform", "mixed_priority"):
        raise ValueError("sampling_strategy must be uniform or mixed_priority")
    if config["transition_positive_weighting"] not in (
        "none",
        "sqrt_inverse",
        "inverse",
    ):
        raise ValueError("Invalid transition_positive_weighting")
    transition_cap = config["max_transition_positive_weight"]
    if (
        isinstance(transition_cap, bool)
        or not isinstance(transition_cap, (int, float))
        or not math.isfinite(transition_cap)
        or transition_cap < 1
    ):
        raise ValueError("max_transition_positive_weight must be finite and at least one")
    if config["lr_schedule"] != "warmup_cosine":
        raise ValueError("Only warmup_cosine scheduling is supported")
    if not isinstance(config["early_stopping"], bool):
        raise TypeError("early_stopping must be boolean")
    if not isinstance(config["evaluate_train_split"], bool):
        raise TypeError("evaluate_train_split must be boolean")
    if not isinstance(config["fused_adamw"], bool):
        raise TypeError("fused_adamw must be boolean")
    effective_precision(torch.device("cpu"), config["precision"])
    effective_precision(torch.device("cpu"), config["evaluation_precision"])
    hierarchical_loss_settings(config)


def _checkpoint_payload(
    model,
    optimizer,
    scheduler,
    epoch,
    history,
    best_score,
    best_epoch,
    best_components,
    stale_epochs,
    optimizer_steps,
    rng,
    config,
    data,
    run,
    class_weight_state,
    handedness_weight_state,
    transition_weight_state,
):
    return {
        "model_contract": run["model_contract"],
        "model_state": model.state_dict(),
        "model_config": model_configuration(config),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "epoch": epoch,
        "history": history,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "best_components": best_components,
        "stale_epochs": stale_epochs,
        "optimizer_steps": optimizer_steps,
        "numpy_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else None,
        "training": config,
        "data_manifest_sha256": run["data_manifest_sha256"],
        "feature_names": data.manifest["features"],
        "motion_target_contract": data.manifest["motion_target_contract"],
        "skill_target_contract": data.manifest["skill_target_contract"],
        "transition_target_contract": data.manifest.get("transition_target_contract"),
        "skill_hierarchy": data.manifest["skill_hierarchy"],
        "intent_supervision": data.manifest["intent_supervision"],
        "feature_mean": data.mean,
        "feature_std": data.std,
        "target_scale": data.target_scale,
        "class_weighting": class_weight_state,
        "handedness_weighting": handedness_weight_state,
        "transition_weighting": transition_weight_state,
    }


def train_model(
    data,
    output,
    config=None,
    device=None,
    resume=False,
    callback=None,
    progress_callback=None,
):
    """Fit the joint network, selecting on test motion RMSE and exact skill NLL.

    ``progress_callback`` receives the history row after every epoch. ``callback``
    retains its existing, heavier contract and runs only when full evaluation is
    scheduled.
    """
    if not isinstance(data, JointForecastData):
        raise TypeError("Expected notebook-33 or transition-aware joint forecasting data")
    overrides = config or {}
    architecture = overrides.get("architecture", ARCHITECTURE)
    config = {**default_training_config(architecture), **overrides}
    config["tcn_dilations"] = list(config["tcn_dilations"])
    _validate_training_config(config)
    transition_architecture = architecture in TRANSITION_ARCHITECTURES
    if transition_architecture and not hasattr(data, "transition_targets"):
        raise ValueError("Transition architecture requires notebook-37 prepared data")
    _validate_architecture_data_pair(architecture, data)
    if config["sampling_strategy"] == "mixed_priority" and not hasattr(
        data, "priority_sampling_scores"
    ):
        raise ValueError("Mixed-priority sampling requires notebook-37 prepared data")
    output = Path(output).expanduser().resolve()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    precision = effective_precision(device, config["precision"])

    class_weight_state = fit_class_weighting(data, config)
    handedness_weight_state = fit_handedness_weighting(data, config)
    transition_weight_state = fit_transition_weighting(data, config)
    model = make_model(config, data).to(device)
    mapping = hierarchy_mapping_tensors(data.manifest["skill_hierarchy"], device)
    class_weights = _class_weight_tensor(class_weight_state, device)
    handedness_weights = _handedness_weight_tensor(handedness_weight_state, device)
    transition_positive_weights = _transition_weight_tensor(transition_weight_state, device)
    fused_adamw = bool(config["fused_adamw"] and device.type == "cuda")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        fused=fused_adamw,
    )
    steps_per_epoch = math.ceil(len(data.indices["train"]) / config["batch_size"])
    total_updates = config["epochs"] * steps_per_epoch
    warmup_updates = min(
        total_updates - 1, max(1, round(total_updates * config["warmup_fraction"]))
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda update: _warmup_cosine(
            update,
            total_updates,
            warmup_updates,
            config["warmup_start_ratio"],
            config["min_lr_ratio"],
        ),
    )

    source_path = Path(__file__)
    hgt_path = source_path.parents[1] / "enemy_missile_models.py"
    run = {
        "model_contract": MODEL_CONTRACTS[architecture],
        "architecture": architecture,
        "model": model_configuration(config),
        "edge_geometry": {
            "coordinate_system": model.EDGE_COORDINATE_SYSTEM,
            "features": list(model.edge_feature_names),
            "angle_encoding": model.EDGE_ANGLE_ENCODING,
            "range_encoding": model.EDGE_RANGE_ENCODING,
            "speed_encoding": model.EDGE_SPEED_ENCODING,
        },
        "training": config,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "data_manifest_sha256": sha256(data.directory / "manifest.json"),
        "data_contract": data.manifest["data_contract"],
        "feature_names": data.manifest["features"],
        "input_contract": data.manifest["input_contract"],
        "motion_target_contract": data.manifest["motion_target_contract"],
        "skill_target_contract": data.manifest["skill_target_contract"],
        "transition_target_contract": data.manifest.get("transition_target_contract"),
        "motion_target_fields": data.manifest["motion_target_fields"],
        "skill_hierarchy": data.manifest["skill_hierarchy"],
        "intent_supervision": data.manifest["intent_supervision"],
        "horizons_s": data.manifest["horizons_s"],
        "history_steps": data.manifest["history_steps"],
        "source_sha256": sha256(source_path),
        "hgt_source_sha256": sha256(hgt_path),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "device": str(device),
        "effective_precision": precision,
        "effective_evaluation_precision": effective_precision(
            device, config["evaluation_precision"]
        ),
        "effective_fused_adamw": fused_adamw,
        "class_weighting": class_weight_state,
        "handedness_weighting": handedness_weight_state,
        "transition_weighting": transition_weight_state,
        "sampling": {
            "strategy": config["sampling_strategy"],
            "natural_draw_weight": config["natural_draw_weight"],
            "priority_draw_weight": config["priority_draw_weight"],
            "natural_draw_fraction": config["natural_draw_weight"]
            / (config["natural_draw_weight"] + config["priority_draw_weight"]),
            "priority_draw_fraction": config["priority_draw_weight"]
            / (config["natural_draw_weight"] + config["priority_draw_weight"]),
            "epoch_draws": len(data.indices["train"]),
            "priority_pool": int((data.priority_sampling_scores[data.indices["train"]] > 0).sum())
            if hasattr(data, "priority_sampling_scores")
            else 0,
            "held_out_distribution": "natural and never resampled",
        },
        "epoch_efficiency": {
            "optimizer_steps_per_epoch": steps_per_epoch,
            "loss_metric_device_transfers_per_epoch": 1,
            "evaluate_train_split": config["evaluate_train_split"],
            "test_evaluation_interval": config["evaluation_interval"],
        },
        "training_objective": (
            "motion_weight * masked normalized Smooth-L1 + skill_weight * "
            "(hierarchical partial-credit loss + intent_weight * intent CE + "
            "transition_weight * transition BCE) + L1"
            if transition_architecture
            else "motion_weight * masked normalized Smooth-L1 + skill_weight * "
            "(hierarchical partial-credit loss + intent_weight * intent CE) + L1"
        ),
        "selection": (
            "Lowest weighted mean of equal-horizon normalized motion RMSE and "
            "equal-horizon exact-skill NLL/log(number of skills) on test"
        ),
        "validation_policy": "Validation evaluated only after checkpoint selection",
    }

    rng = np.random.default_rng(config["seed"])
    history = []
    best_score, best_epoch, stale_epochs = float("inf"), 0, 0
    best_components = {}
    optimizer_steps, first_epoch = 0, 1
    if resume:
        saved_run = read_json(output / "run.json")
        compared = (
            "model_contract",
            "model",
            "training",
            "data_manifest_sha256",
            "source_sha256",
            "hgt_source_sha256",
            "class_weighting",
            "handedness_weighting",
            "transition_weighting",
        )
        if any(saved_run.get(key) != run.get(key) for key in compared):
            raise ValueError(
                "Resume requires identical model, data, configuration, weighting, and source"
            )
        saved = torch.load(output / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        history = saved["history"]
        best_score, best_epoch = saved["best_score"], saved["best_epoch"]
        best_components = saved["best_components"]
        stale_epochs, optimizer_steps = saved["stale_epochs"], saved["optimizer_steps"]
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
        first_epoch = saved["epoch"] + 1
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Run directory exists; resume it or choose a fresh directory")
        (output / "checkpoints").mkdir(parents=True)
        (output / "epochs").mkdir()
        write_json(output / "run.json", run)
        write_json(output / "class_weighting.json", class_weight_state)
        write_json(output / "handedness_weighting.json", handedness_weight_state)
        write_json(output / "transition_weighting.json", transition_weight_state)
        class_weight_table(class_weight_state).to_csv(output / "class_weights.csv", index=False)
        handedness_weight_table(handedness_weight_state).to_csv(
            output / "handedness_weights.csv", index=False
        )
        transition_weight_table(transition_weight_state).to_csv(
            output / "transition_weights.csv", index=False
        )
        shutil.copy2(source_path, output / "training_source.py")
        shutil.copy2(hgt_path, output / "hgt_source.py")

    for epoch in range(first_epoch, config["epochs"] + 1):
        started = time.perf_counter()
        model.train()
        loss_names = ("total", "motion", "skill", "intent", "transition")
        batch_loss_sums = {
            name: torch.zeros((), dtype=torch.float32, device=device) for name in loss_names
        }
        batch_count = 0
        for batch_ids in training_minibatches(data, config, rng):
            batch = data.batch(batch_ids, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, precision):
                outputs = model(batch["inputs"])
                losses = joint_data_loss(
                    outputs,
                    batch,
                    config,
                    mapping,
                    class_weights,
                    handedness_weights,
                    transition_positive_weights,
                )
                penalty = config["l1_lambda"] * l1_penalty(model)
                loss = losses["total"] + penalty
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite joint training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            optimizer.step()
            scheduler.step()
            optimizer_steps += 1
            for name in loss_names:
                batch_loss_sums[name].add_(losses[name].detach().float())
            batch_count += 1

        evaluated = epoch % config["evaluation_interval"] == 0 or epoch == config["epochs"]
        train_result = test_result = None
        if not batch_count:
            raise ValueError("No training minibatches were produced")
        batch_means = (
            torch.stack([batch_loss_sums[name] for name in loss_names])
            .div(batch_count)
            .cpu()
            .numpy()
        )
        batch_mean = dict(zip(loss_names, batch_means.tolist()))
        score = test_motion = test_skill_nll = float("nan")
        improved = stopped = False
        if evaluated:
            if config["evaluate_train_split"]:
                train_result = evaluate(
                    model,
                    data,
                    "train",
                    device,
                    config["evaluation_batch_size"],
                    config,
                    class_weight_state,
                    handedness_weight_state,
                    transition_weight_state,
                )
            test_result = evaluate(
                model,
                data,
                "test",
                device,
                config["evaluation_batch_size"],
                config,
                class_weight_state,
                handedness_weight_state,
                transition_weight_state,
            )
            score = selection_score(test_result, config, len(data.classes))
            test_motion = float(test_result["motion_metrics"].normalized_rmse.mean())
            test_skill_nll = float(test_result["skill_metrics"].nll.mean())
            improved = score < best_score
            if improved:
                best_score, best_epoch, stale_epochs = score, epoch, 0
                best_components = {
                    "test_mean_normalized_motion_rmse": test_motion,
                    "test_mean_exact_skill_nll": test_skill_nll,
                    "test_normalized_skill_nll": test_skill_nll / math.log(len(data.classes)),
                }
            elif epoch >= config["early_stopping_min_epochs"]:
                stale_epochs += 1
            stopped = bool(
                config["early_stopping"]
                and epoch >= config["early_stopping_min_epochs"]
                and stale_epochs >= config["early_stopping_patience"]
            )
        row = {
            "epoch": epoch,
            "evaluated": evaluated,
            "train_total_loss": (
                train_result["losses"]["total"] if train_result is not None else batch_mean["total"]
            ),
            "test_total_loss": test_result["losses"]["total"] if evaluated else float("nan"),
            "train_motion_huber": (
                train_result["losses"]["motion"]
                if train_result is not None
                else batch_mean["motion"]
            ),
            "test_motion_huber": (test_result["losses"]["motion"] if evaluated else float("nan")),
            "train_skill_loss": (
                train_result["losses"]["skill"] if train_result is not None else batch_mean["skill"]
            ),
            "test_skill_loss": test_result["losses"]["skill"] if evaluated else float("nan"),
            "train_intent_nll": (
                train_result["losses"]["intent"]
                if train_result is not None
                else batch_mean["intent"]
            ),
            "test_intent_nll": test_result["losses"]["intent"] if evaluated else float("nan"),
            "train_transition_bce": (
                train_result["losses"]["transition"]
                if train_result is not None
                else batch_mean["transition"]
            ),
            "test_transition_bce": (
                test_result["losses"]["transition"] if evaluated else float("nan")
            ),
            "test_mean_transition_f1": (
                float(test_result["transition_metrics"].f1.mean())
                if evaluated and not test_result["transition_metrics"].empty
                else float("nan")
            ),
            "test_mean_normalized_motion_rmse": test_motion,
            "test_mean_exact_skill_nll": test_skill_nll,
            "test_selection_score": score,
            "train_batch_total_loss": batch_mean["total"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "improved": improved,
            "best_epoch": best_epoch,
            "best_test_selection_score": best_score,
            "stale_epochs": stale_epochs,
            "early_stopped": stopped,
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        if evaluated:
            if train_result is not None:
                train_result["motion_metrics"].to_csv(
                    output / "epochs" / f"epoch_{epoch:03d}_train_motion.csv",
                    index=False,
                )
                train_result["skill_metrics"].to_csv(
                    output / "epochs" / f"epoch_{epoch:03d}_train_skill.csv",
                    index=False,
                )
            test_result["motion_metrics"].to_csv(
                output / "epochs" / f"epoch_{epoch:03d}_test_motion.csv", index=False
            )
            test_result["skill_metrics"].to_csv(
                output / "epochs" / f"epoch_{epoch:03d}_test_skill.csv", index=False
            )
            if not test_result["transition_metrics"].empty:
                if train_result is not None:
                    train_result["transition_metrics"].to_csv(
                        output / "epochs" / f"epoch_{epoch:03d}_train_transition.csv",
                        index=False,
                    )
                    train_result["conditioned_skill_metrics"].to_csv(
                        output / "epochs" / f"epoch_{epoch:03d}_train_skill_by_transition.csv",
                        index=False,
                    )
                test_result["transition_metrics"].to_csv(
                    output / "epochs" / f"epoch_{epoch:03d}_test_transition.csv",
                    index=False,
                )
                test_result["conditioned_skill_metrics"].to_csv(
                    output / "epochs" / f"epoch_{epoch:03d}_test_skill_by_transition.csv",
                    index=False,
                )
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        payload = _checkpoint_payload(
            model,
            optimizer,
            scheduler,
            epoch,
            history,
            best_score,
            best_epoch,
            best_components,
            stale_epochs,
            optimizer_steps,
            rng,
            config,
            data,
            run,
            class_weight_state,
            handedness_weight_state,
            transition_weight_state,
        )
        if improved:
            checkpoint = output / "checkpoints" / f"epoch_{epoch:03d}.pt"
            _atomic_checkpoint(checkpoint, payload)
            temporary = output / "best.tmp"
            shutil.copy2(checkpoint, temporary)
            temporary.replace(output / "best.pt")
        _atomic_checkpoint(output / "last.pt", payload)
        write_json(
            output / "training_status.json",
            {
                "status": "early_stopped" if stopped else "running",
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_test_selection_score": best_score if math.isfinite(best_score) else None,
                **best_components,
            },
        )
        if progress_callback:
            progress_callback(row)
        if callback and evaluated:
            callback(
                row,
                (train_result["motion_metrics"] if train_result is not None else pd.DataFrame()),
                test_result["motion_metrics"],
                (train_result["skill_metrics"] if train_result is not None else pd.DataFrame()),
                test_result["skill_metrics"],
            )
        if stopped:
            break

    if not history:
        raise ValueError("No epochs remain; increase epochs only in a fresh run")
    final_status = "early_stopped" if history[-1]["early_stopped"] else "completed"
    write_json(
        output / "training_status.json",
        {
            "status": final_status,
            "epoch": history[-1]["epoch"],
            "best_epoch": best_epoch,
            "best_test_selection_score": best_score,
            **best_components,
        },
    )
    return pd.DataFrame(history)


def load_selected_model(data, run, device="cpu"):
    run = Path(run).expanduser().resolve()
    device = torch.device(device)
    metadata = read_json(run / "run.json")
    architecture = metadata.get("architecture")
    contract = MODEL_CONTRACTS.get(architecture)
    if contract is None or metadata.get("model_contract") != contract:
        raise ValueError("Unsupported joint motion/skill HGT horizon-TCN run")
    if metadata["data_manifest_sha256"] != sha256(data.directory / "manifest.json"):
        raise ValueError("Run and prepared dataset differ")
    checkpoint = torch.load(run / "best.pt", map_location=device, weights_only=False)
    if (
        checkpoint.get("model_contract") != contract
        or checkpoint.get("data_manifest_sha256") != metadata["data_manifest_sha256"]
        or checkpoint.get("feature_names") != data.manifest["features"]
        or checkpoint.get("skill_hierarchy") != data.manifest["skill_hierarchy"]
        or checkpoint.get("intent_supervision") != data.manifest["intent_supervision"]
        or checkpoint.get("transition_target_contract")
        != data.manifest.get("transition_target_contract")
    ):
        raise ValueError("Checkpoint contract, data, features, or taxonomy differs")
    config = {**checkpoint["training"], **checkpoint["model_config"]}
    model = make_model(config, data).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), checkpoint


def final_evaluation(data, run, device="cpu", batch_size=256, overwrite=False):
    """Evaluate the selected checkpoint on all splits, accessing validation last."""
    run = Path(run).expanduser().resolve()
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    metadata = read_json(run / "run.json")
    contract = MODEL_CONTRACTS.get(metadata.get("architecture"))
    if (
        contract is None
        or metadata.get("model_contract") != contract
        or metadata.get("data_manifest_sha256") != sha256(data.directory / "manifest.json")
    ):
        raise ValueError("Run contract or prepared dataset differs")
    required = [
        run / "final_motion_metrics.csv",
        run / "final_skill_metrics.csv",
        run / "final_skill_per_class.csv",
        run / "selection.json",
        *[run / f"predictions_{split}.npz" for split in SPLITS],
    ]
    has_transition = metadata.get("architecture") in TRANSITION_ARCHITECTURES
    if has_transition:
        required.extend(
            (
                run / "final_transition_metrics.csv",
                run / "final_skill_by_transition_metrics.csv",
            )
        )
    if not overwrite and all(path.exists() for path in required):
        results = {
            "motion": pd.read_csv(run / "final_motion_metrics.csv"),
            "skill": pd.read_csv(run / "final_skill_metrics.csv"),
            "per_class": pd.read_csv(run / "final_skill_per_class.csv"),
        }
        if has_transition:
            results["transition"] = pd.read_csv(run / "final_transition_metrics.csv")
            results["conditioned_skill"] = pd.read_csv(
                run / "final_skill_by_transition_metrics.csv"
            )
        return results
    model, checkpoint = load_selected_model(data, run, device)
    config = checkpoint["training"]
    motion_rows, skill_rows, per_class_rows, transition_rows, conditioned_rows = (
        [],
        [],
        [],
        [],
        [],
    )
    for split in SPLITS:
        result = evaluate(
            model,
            data,
            split,
            torch.device(device),
            batch_size,
            config,
            checkpoint["class_weighting"],
            checkpoint["handedness_weighting"],
            checkpoint.get("transition_weighting"),
            collect=True,
        )
        motion_rows.append(result["motion_metrics"])
        skill_rows.append(result["skill_metrics"])
        per_class_rows.append(result["skill_per_class"])
        if not result["transition_metrics"].empty:
            transition_rows.append(result["transition_metrics"])
            conditioned_rows.append(result["conditioned_skill_metrics"])
        ids = result["ids"]
        predictions = result["predictions"]
        prediction_payload = {
            "sample_ids": ids,
            "motion_prediction": predictions["motion"],
            "motion_target": data.motion_targets[ids],
            "motion_baseline": data.baseline[ids],
            "motion_valid": data.motion_valid[ids],
            "skill_probabilities": predictions["skill_probabilities"],
            "skill_target": data.skill_targets[ids],
            "family_probabilities": predictions["family_probabilities"],
            "family_target": data.family_targets[ids],
            "direction_probabilities": predictions["direction_probabilities"],
            "direction_target": data.direction_targets[ids],
            "intent_probabilities": predictions["intent_probabilities"],
            "intent_target": data.intent_targets[ids],
        }
        if "transition_probabilities" in predictions:
            prediction_payload.update(
                transition_probabilities=predictions["transition_probabilities"],
                transition_target=data.transition_targets[ids],
                current_target_skill=data.current_target_skills[ids],
            )
        np.savez_compressed(
            run / f"predictions_{split}.npz",
            **prediction_payload,
        )
    results = {
        "motion": pd.concat(motion_rows, ignore_index=True),
        "skill": pd.concat(skill_rows, ignore_index=True),
        "per_class": pd.concat(per_class_rows, ignore_index=True),
    }
    results["motion"].to_csv(run / "final_motion_metrics.csv", index=False)
    results["skill"].to_csv(run / "final_skill_metrics.csv", index=False)
    results["per_class"].to_csv(run / "final_skill_per_class.csv", index=False)
    if transition_rows:
        results["transition"] = pd.concat(transition_rows, ignore_index=True)
        results["transition"].to_csv(run / "final_transition_metrics.csv", index=False)
        results["conditioned_skill"] = pd.concat(conditioned_rows, ignore_index=True)
        results["conditioned_skill"].to_csv(
            run / "final_skill_by_transition_metrics.csv", index=False
        )
    write_json(
        run / "selection.json",
        {
            "best_epoch": int(checkpoint["best_epoch"]),
            "best_test_selection_score": float(checkpoint["best_score"]),
            **checkpoint["best_components"],
            "validation_accessed_after_selection": True,
        },
    )
    return results
