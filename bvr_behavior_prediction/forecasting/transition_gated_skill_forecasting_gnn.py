"""Horizon-conditioned transition-gated skill forecasting.

The model deliberately has no trainable persistent-skill expert.  Its
no-transition branch copies a learned distribution over the target's current
skill.  A horizon-conditioned destination expert is used only for the
transition branch, and a horizon-conditioned gate mixes the two distributions.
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

from . import skill_only_forecasting_gnn as baseline
from .absolute_bearing_transition_forecasting import (
    DATA_CONTRACT,
    AbsoluteBearingTransitionForecastData,
)
from .joint_forecasting import HORIZONS, read_json, sha256, write_json
from .joint_forecasting_gnn import (
    ABSOLUTE_BEARING_LOG_RANGE_EDGE_FEATURES,
    JointForecastHGTAbsoluteBearingLogRangeTransitionSeparateHorizonTCN,
    _atomic_checkpoint,
    _autocast,
    _handedness_weight_tensor,
    _history_tcn,
    _prediction_head,
    _transition_weight_tensor,
    _warmup_cosine,
    effective_precision,
    fit_handedness_weighting,
    fit_transition_weighting,
    handedness_weight_table,
    hierarchical_loss_settings,
    hierarchy_mapping_tensors,
    transition_weight_table,
)

MODEL_CONTRACT = (
    "skill-only-transition-gated-moe-hgt-v2-absolute-bearing-log-range-speed-altitude-v1"
)
ARCHITECTURE = "hgt_v2_absolute_bearing_skill_transition_gated_horizon_conditioned_moe"
GATE_ADAPTER_MODEL_CONTRACT = (
    "skill-only-transition-gated-moe-gate-adapter-hgt-v2-absolute-bearing-"
    "log-range-speed-altitude-v1"
)
GATE_ADAPTER_ARCHITECTURE = (
    "hgt_v2_absolute_bearing_skill_transition_gated_horizon_conditioned_moe_gate_adapter"
)
_MODEL_CONTRACTS = {
    ARCHITECTURE: MODEL_CONTRACT,
    GATE_ADAPTER_ARCHITECTURE: GATE_ADAPTER_MODEL_CONTRACT,
}


def default_training_config():
    """Return notebook-45 defaults, retaining notebook-44's regularisation."""
    config = baseline.default_training_config()
    config.update(
        {
            "architecture": ARCHITECTURE,
            "changed_skill_loss_weight": 1.5,
            "current_skill_loss_weight": 0.5,
            "destination_skill_loss_weight": 0.5,
            "transition_horizon_loss_weights": [1.0, 1.0, 1.0],
            "selection_overall_weight": 0.45,
            "selection_changed_weight": 0.30,
            "selection_rare_weight": 0.25,
        }
    )
    return config


def gate_adapter_training_config():
    """Return notebook-51 defaults for the controlled gate-adapter ablation."""
    config = default_training_config()
    config.update(
        {
            "architecture": GATE_ADAPTER_ARCHITECTURE,
            "gate_adapter_width": 64,
            "gate_adapter_dilation": 8,
        }
    )
    return config


def model_configuration(config):
    """Return architecture fields required to reconstruct a checkpoint."""
    result = baseline.model_configuration(config)
    if config.get("architecture") == GATE_ADAPTER_ARCHITECTURE:
        result.update(
            {
                "gate_adapter_width": config["gate_adapter_width"],
                "gate_adapter_dilation": config["gate_adapter_dilation"],
            }
        )
    return result


def _model_contract(config):
    try:
        return _MODEL_CONTRACTS[config["architecture"]]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Unknown transition-gated architecture: {config.get('architecture')}") from error


def transition_gated_skill_log_probs(
    current_skill_log_probs,
    changed_skill_log_probs,
    transition_logits,
):
    """Mix copy and changed-destination distributions with a stable sigmoid gate."""
    if current_skill_log_probs.ndim != 2 or changed_skill_log_probs.ndim != 3:
        raise ValueError("Expected current (batch, skill) and changed (batch, horizon, skill)")
    if changed_skill_log_probs.shape[0] != current_skill_log_probs.shape[0]:
        raise ValueError("Current and changed skill distributions must share a batch")
    if changed_skill_log_probs.shape[2] != current_skill_log_probs.shape[1]:
        raise ValueError("Current and changed skill distributions must share a catalogue")
    if transition_logits.shape != changed_skill_log_probs.shape[:2]:
        raise ValueError("Transition gates must have one value per batch and horizon")
    persistent = nn.functional.logsigmoid(-transition_logits).unsqueeze(-1)
    changed = nn.functional.logsigmoid(transition_logits).unsqueeze(-1)
    return torch.logaddexp(
        persistent + current_skill_log_probs[:, None, :],
        changed + changed_skill_log_probs,
    )


class HorizonConditionedTransitionGatedSkillMoE(
    JointForecastHGTAbsoluteBearingLogRangeTransitionSeparateHorizonTCN
):
    """Shared graph/TCN encoder with a copy branch, gate, and destination expert.

    "MoE" describes the probabilistic mixture.  There is no learned persistent
    expert: persistence is the identity operation on the estimated current-skill
    distribution.  This removes an unnecessary source of drift on no-transition
    examples while retaining a differentiable no-transition branch.
    """

    def __init__(
        self,
        *,
        num_classes,
        skill_hierarchy,
        num_intents=3,
        width=128,
        tcn_kernel_size=3,
        tcn_dilations=(1, 2, 4, 8),
        graph_dropout=0.25,
        skill_dropout=0.35,
        **graph_options,
    ):
        super().__init__(
            num_classes=num_classes,
            skill_hierarchy=skill_hierarchy,
            num_intents=num_intents,
            width=width,
            tcn_kernel_size=tcn_kernel_size,
            tcn_dilations=tcn_dilations,
            dropout=graph_dropout,
            **graph_options,
        )
        del self.motion_sections
        del self.skill_sections

        num_families = len(skill_hierarchy["families"])
        num_pairs = len(skill_hierarchy["paired_families"])
        self.shared_temporal = _history_tcn(
            width, tcn_kernel_size, tcn_dilations, skill_dropout
        )
        self.shared_norm = nn.LayerNorm(width)
        self.horizon_embedding = nn.Embedding(len(HORIZONS), width)
        self.horizon_fusion = nn.Sequential(
            nn.Linear(2 * width, width),
            nn.GELU(),
            nn.Dropout(skill_dropout),
            nn.LayerNorm(width),
        )

        # Current-skill estimator: this is the distribution copied when the gate
        # predicts no transition; it is not a horizon-specific persistence expert.
        self.current_family_head = _prediction_head(width, num_families, skill_dropout)
        self.current_direction_head = _prediction_head(width, num_pairs * 2, skill_dropout)

        # One shared destination expert and gate, both conditioned by the learned
        # horizon embedding.  Parameter sharing lets rare horizons reinforce each other.
        self.destination_family_head = _prediction_head(width, num_families, skill_dropout)
        self.destination_direction_head = _prediction_head(
            width, num_pairs * 2, skill_dropout
        )
        self.transition_gate = _prediction_head(width, 1, skill_dropout)
        self.intent_head = _prediction_head(width, num_intents, skill_dropout)
        self.num_families = num_families
        self.num_pairs = num_pairs
        self.num_classes = num_classes
        self.graph_dropout = float(graph_dropout)
        self.skill_dropout = float(skill_dropout)
        self.trainable_persistent_expert = False

        pair_leaf_indices = torch.empty((num_pairs, 2), dtype=torch.long)
        pair_leaf_indices.fill_(-1)
        for skill, (pair, direction) in enumerate(
            zip(skill_hierarchy["skill_to_pair"], skill_hierarchy["skill_to_direction"])
        ):
            if pair >= 0:
                pair_leaf_indices[pair, direction] = skill
        if num_pairs and (pair_leaf_indices < 0).any():
            raise ValueError("Every paired family must contain both directions")
        self.register_buffer("pair_leaf_indices", pair_leaf_indices)

    def _leaf_to_hierarchy(self, skill_log_probs):
        """Recover family and conditional-direction log probabilities from leaves."""
        probabilities = skill_log_probs.float().exp()
        family_probabilities = probabilities.new_zeros(
            (*probabilities.shape[:-1], self.num_families)
        )
        index_shape = (1,) * (probabilities.ndim - 1) + (self.num_classes,)
        family_indices = self.skill_to_family.reshape(index_shape).expand_as(probabilities)
        family_probabilities.scatter_add_(-1, family_indices, probabilities)
        tiny = torch.finfo(family_probabilities.dtype).tiny
        family_log_probs = family_probabilities.clamp_min(tiny).log()
        if self.num_pairs:
            pair_log_probs = skill_log_probs.index_select(
                -1, self.pair_leaf_indices.flatten()
            ).reshape(*skill_log_probs.shape[:-1], self.num_pairs, 2)
            direction_log_probs = pair_log_probs - pair_log_probs.logsumexp(-1, keepdim=True)
        else:
            direction_log_probs = skill_log_probs.new_empty(
                (*skill_log_probs.shape[:-1], 0, 2)
            )
        return family_log_probs, direction_log_probs

    def forward(self, windows):
        frames = self.encode_frames(windows)
        shared = self.shared_norm(self.shared_temporal(frames)[:, -1])

        current_family_logits = self.current_family_head(shared)
        current_direction_logits = self.current_direction_head(shared).reshape(
            -1, self.num_pairs, 2
        )
        current_skill_log_probs = self.compose_skill_log_probabilities(
            current_family_logits[:, None], current_direction_logits[:, None]
        ).squeeze(1)

        batch_size = shared.shape[0]
        horizon = self.horizon_embedding.weight[None].expand(batch_size, -1, -1)
        repeated = shared[:, None, :].expand(-1, len(HORIZONS), -1)
        conditioned = self.horizon_fusion(torch.cat((repeated, horizon), -1))
        destination_family_logits = self.destination_family_head(conditioned)
        destination_direction_logits = self.destination_direction_head(conditioned).reshape(
            batch_size, len(HORIZONS), self.num_pairs, 2
        )
        raw_destination_log_probs = self.compose_skill_log_probabilities(
            destination_family_logits, destination_direction_logits
        )

        # A soft exclusion discourages the change expert from returning the
        # estimated current skill without introducing a non-differentiable argmax mask.
        # Detaching the exclusion mask prevents the destination-only loss from
        # improving itself by corrupting the current-skill estimator.
        current_probability = current_skill_log_probs.detach().exp()[:, None]
        exclusion = (1 - current_probability).clamp_min(1e-6).log()
        destination_skill_log_probs = raw_destination_log_probs + exclusion
        destination_skill_log_probs = destination_skill_log_probs - (
            destination_skill_log_probs.logsumexp(-1, keepdim=True)
        )
        transition_logits = self.transition_gate(conditioned).squeeze(-1)
        skill_log_probs = transition_gated_skill_log_probs(
            current_skill_log_probs,
            destination_skill_log_probs,
            transition_logits,
        )

        family_logits, direction_logits = self._leaf_to_hierarchy(skill_log_probs)
        destination_family_logits, destination_direction_logits = self._leaf_to_hierarchy(
            destination_skill_log_probs
        )
        return {
            "skill_log_probs": skill_log_probs,
            "family_logits": family_logits,
            "direction_logits": direction_logits,
            "intent_logits": self.intent_head(conditioned),
            "transition_logits": transition_logits,
            "current_skill_log_probs": current_skill_log_probs,
            "current_family_logits": current_family_logits,
            "current_direction_logits": current_direction_logits,
            "destination_skill_log_probs": destination_skill_log_probs,
            "destination_family_logits": destination_family_logits,
            "destination_direction_logits": destination_direction_logits,
        }


class GateAdapterHorizonConditionedTransitionGatedSkillMoE(
    HorizonConditionedTransitionGatedSkillMoE
):
    """Notebook-50 model plus a small gate-only causal temporal adapter.

    The graph encoder and 128-channel four-block TCN remain shared.  Only the
    transition gate receives the adapter output; current-skill, destination and
    intent predictions retain the notebook-50 path exactly.
    """

    def __init__(
        self,
        *,
        gate_adapter_width=64,
        gate_adapter_dilation=8,
        width=128,
        tcn_kernel_size=3,
        skill_dropout=0.35,
        **options,
    ):
        if (
            isinstance(gate_adapter_width, bool)
            or not isinstance(gate_adapter_width, int)
            or gate_adapter_width < 1
        ):
            raise ValueError("gate_adapter_width must be a positive integer")
        if (
            isinstance(gate_adapter_dilation, bool)
            or not isinstance(gate_adapter_dilation, int)
            or gate_adapter_dilation < 1
        ):
            raise ValueError("gate_adapter_dilation must be a positive integer")
        super().__init__(
            width=width,
            tcn_kernel_size=tcn_kernel_size,
            skill_dropout=skill_dropout,
            **options,
        )
        self.gate_adapter_input = nn.Sequential(
            nn.Linear(width, gate_adapter_width), nn.GELU()
        )
        self.gate_adapter_temporal = _history_tcn(
            gate_adapter_width,
            tcn_kernel_size,
            (gate_adapter_dilation,),
            skill_dropout,
        )
        self.gate_adapter_output = nn.Linear(gate_adapter_width, width)
        self.gate_adapter_norm = nn.LayerNorm(width)
        self.gate_horizon_fusion = nn.Sequential(
            nn.Linear(2 * width, width),
            nn.GELU(),
            nn.Dropout(skill_dropout),
            nn.LayerNorm(width),
        )
        self.gate_adapter_width = gate_adapter_width
        self.gate_adapter_dilation = gate_adapter_dilation

    def forward(self, windows):
        frames = self.encode_frames(windows)
        shared_frames = self.shared_temporal(frames)
        shared = self.shared_norm(shared_frames[:, -1])

        current_family_logits = self.current_family_head(shared)
        current_direction_logits = self.current_direction_head(shared).reshape(
            -1, self.num_pairs, 2
        )
        current_skill_log_probs = self.compose_skill_log_probabilities(
            current_family_logits[:, None], current_direction_logits[:, None]
        ).squeeze(1)

        batch_size = shared.shape[0]
        horizon = self.horizon_embedding.weight[None].expand(batch_size, -1, -1)
        repeated = shared[:, None, :].expand(-1, len(HORIZONS), -1)
        conditioned = self.horizon_fusion(torch.cat((repeated, horizon), -1))
        destination_family_logits = self.destination_family_head(conditioned)
        destination_direction_logits = self.destination_direction_head(conditioned).reshape(
            batch_size, len(HORIZONS), self.num_pairs, 2
        )
        raw_destination_log_probs = self.compose_skill_log_probabilities(
            destination_family_logits, destination_direction_logits
        )

        current_probability = current_skill_log_probs.detach().exp()[:, None]
        exclusion = (1 - current_probability).clamp_min(1e-6).log()
        destination_skill_log_probs = raw_destination_log_probs + exclusion
        destination_skill_log_probs = destination_skill_log_probs - (
            destination_skill_log_probs.logsumexp(-1, keepdim=True)
        )

        gate_features = self.gate_adapter_input(shared_frames)
        gate_delta = self.gate_adapter_output(
            self.gate_adapter_temporal(gate_features)[:, -1]
        )
        gate_shared = self.gate_adapter_norm(shared + gate_delta)
        gate_repeated = gate_shared[:, None, :].expand(-1, len(HORIZONS), -1)
        gate_conditioned = self.gate_horizon_fusion(
            torch.cat((gate_repeated, horizon), -1)
        )
        transition_logits = self.transition_gate(gate_conditioned).squeeze(-1)
        skill_log_probs = transition_gated_skill_log_probs(
            current_skill_log_probs,
            destination_skill_log_probs,
            transition_logits,
        )

        family_logits, direction_logits = self._leaf_to_hierarchy(skill_log_probs)
        destination_family_logits, destination_direction_logits = self._leaf_to_hierarchy(
            destination_skill_log_probs
        )
        return {
            "skill_log_probs": skill_log_probs,
            "family_logits": family_logits,
            "direction_logits": direction_logits,
            "intent_logits": self.intent_head(conditioned),
            "transition_logits": transition_logits,
            "current_skill_log_probs": current_skill_log_probs,
            "current_family_logits": current_family_logits,
            "current_direction_logits": current_direction_logits,
            "destination_skill_log_probs": destination_skill_log_probs,
            "destination_family_logits": destination_family_logits,
            "destination_direction_logits": destination_direction_logits,
        }


def make_model(config, data):
    architecture = config.get("architecture")
    if architecture not in _MODEL_CONTRACTS:
        raise ValueError(f"Unknown transition-gated architecture: {architecture}")
    if not isinstance(data, AbsoluteBearingTransitionForecastData):
        raise TypeError("Transition-gated architecture requires notebook-41 prepared data")
    if data.manifest.get("data_contract") != DATA_CONTRACT:
        raise ValueError("Transition-gated architecture requires notebook-41 prepared data")
    model_class = (
        GateAdapterHorizonConditionedTransitionGatedSkillMoE
        if architecture == GATE_ADAPTER_ARCHITECTURE
        else HorizonConditionedTransitionGatedSkillMoE
    )
    return model_class(
        **model_configuration(config),
        num_classes=len(data.classes),
        num_intents=len(data.intent_classes),
        skill_hierarchy=data.manifest["skill_hierarchy"],
        policy_features=data.features.shape[1],
        mean=data.mean,
        std=data.std,
    )


def skill_batch(data, ids, device="cpu"):
    batch = baseline.skill_batch(data, ids, device)
    ids = np.asarray(ids, dtype=np.int64)
    # The prepared array is compactly stored as int16. Hierarchy mapping tensors
    # require int64 indices, so make the index dtype explicit at materialisation.
    batch["current_skill_targets"] = torch.from_numpy(
        np.asarray(data.current_target_skills[ids], dtype=np.int64)
    ).to(device)
    return batch


def _weighted_horizon_mean(values, valid, horizon_weights):
    """Average examples within horizons, then apply normalised horizon weights."""
    if values.shape != valid.shape or values.ndim != 2:
        raise ValueError("Expected matching (batch, horizon) values and validity mask")
    weights = values.new_tensor(horizon_weights)
    if weights.shape != (values.shape[1],):
        raise ValueError("Expected one horizon loss weight per forecast horizon")
    counts = valid.sum(0)
    active_weights = weights * (counts > 0)
    per_horizon = (values * valid).sum(0) / counts.clamp_min(1)
    return (per_horizon * active_weights).sum() / active_weights.sum().clamp_min(1)


def skill_data_loss(
    outputs,
    batch,
    config,
    mapping,
    class_weights,
    handedness_weights=None,
    transition_positive_weights=None,
):
    """Joint mixture, current-state, destination, intent, and gate objective."""
    settings = hierarchical_loss_settings(config)
    skill_values = baseline._smoothed_hierarchical_example_losses(
        outputs["family_logits"],
        outputs["direction_logits"],
        batch["skill_targets"],
        mapping,
        class_weights,
        handedness_weights,
        config["label_smoothing"],
        **settings,
    )
    skill_losses = baseline.transition_conditioned_skill_losses(
        skill_values,
        batch["skill_targets"],
        batch["transition_targets"],
        config["changed_skill_loss_weight"],
    )

    # Repeat current-state supervision across the three weighting rows. This is
    # equivalent to averaging the horizon-specific class weights, and it also
    # preserves the (horizons, pairs, directions) contract when optional
    # handedness weighting is enabled.
    current_targets = batch["current_skill_targets"][:, None].expand(-1, len(HORIZONS))
    current_values = baseline._smoothed_hierarchical_example_losses(
        outputs["current_family_logits"][:, None].expand(-1, len(HORIZONS), -1),
        outputs["current_direction_logits"][:, None].expand(-1, len(HORIZONS), -1, -1),
        current_targets,
        mapping,
        class_weights,
        handedness_weights,
        config["label_smoothing"],
        **settings,
    )
    current_skill = baseline._equal_horizon_mean(current_values, current_targets >= 0)

    destination_values = baseline._smoothed_hierarchical_example_losses(
        outputs["destination_family_logits"],
        outputs["destination_direction_logits"],
        batch["skill_targets"],
        mapping,
        class_weights,
        handedness_weights,
        config["label_smoothing"],
        **settings,
    )
    changed = (batch["skill_targets"] >= 0) & (batch["transition_targets"] == 1)
    destination_skill = baseline._equal_horizon_mean(destination_values, changed)

    intent_values = nn.functional.cross_entropy(
        outputs["intent_logits"].float().transpose(1, 2),
        batch["intent_targets"],
        ignore_index=-1,
        reduction="none",
        label_smoothing=config["label_smoothing"],
    )
    intent = baseline._equal_horizon_mean(intent_values, batch["intent_targets"] >= 0)
    transition_valid = batch["transition_targets"] >= 0
    transition_safe = batch["transition_targets"].clamp_min(0).float()
    transition_values = nn.functional.binary_cross_entropy_with_logits(
        outputs["transition_logits"].float(), transition_safe, reduction="none"
    )
    if transition_positive_weights is not None:
        transition_values = transition_values * torch.where(
            transition_safe > 0, transition_positive_weights[None], 1
        )
    transition = _weighted_horizon_mean(
        transition_values,
        transition_valid,
        config["transition_horizon_loss_weights"],
    )
    total = (
        skill_losses["skill"]
        + config["current_skill_loss_weight"] * current_skill
        + config["destination_skill_loss_weight"] * destination_skill
        + config["intent_loss_weight"] * intent
        + config["transition_loss_weight"] * transition
    )
    return {
        "total": total,
        **skill_losses,
        "current_skill": current_skill,
        "destination_skill": destination_skill,
        "intent": intent,
        "transition": transition,
    }


def _validate_config(config):
    if config.get("architecture") not in _MODEL_CONTRACTS:
        raise ValueError(f"Unknown transition-gated architecture: {config.get('architecture')}")
    check = dict(config)
    check["architecture"] = baseline.ARCHITECTURE
    baseline._validate_config(check)
    if config["architecture"] == GATE_ADAPTER_ARCHITECTURE:
        for name in ("gate_adapter_width", "gate_adapter_dilation"):
            value = config[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
    for name in (
        "current_skill_loss_weight",
        "destination_skill_loss_weight",
        "selection_overall_weight",
        "selection_changed_weight",
        "selection_rare_weight",
    ):
        value = config[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be finite and nonnegative")
    horizon_weights = config["transition_horizon_loss_weights"]
    if (
        not isinstance(horizon_weights, (list, tuple))
        or len(horizon_weights) != len(HORIZONS)
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in horizon_weights
        )
        or sum(horizon_weights) <= 0
    ):
        raise ValueError(
            "transition_horizon_loss_weights must contain one nonnegative finite weight "
            "per horizon and have a positive sum"
        )
    selection_total = sum(
        config[name]
        for name in (
            "selection_overall_weight",
            "selection_changed_weight",
            "selection_rare_weight",
        )
    )
    if not math.isclose(selection_total, 1.0, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Selection weights must sum to one")


def _checkpoint_payload(
    model,
    optimizer,
    scheduler,
    epoch,
    history,
    best_score,
    best_nll,
    best_epoch,
    stale_epochs,
    rng,
    config,
    data,
    run,
    class_weight_state,
    handedness_weight_state,
    transition_weight_state,
):
    return {
        "model_contract": _model_contract(config),
        "model_state": model.state_dict(),
        "model_config": model_configuration(config),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "epoch": epoch,
        "history": history,
        "best_score": best_score,
        "best_nll": best_nll,
        "best_epoch": best_epoch,
        "stale_epochs": stale_epochs,
        "numpy_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else None,
        "training": config,
        "data_manifest_sha256": run["data_manifest_sha256"],
        "feature_names": data.manifest["features"],
        "skill_hierarchy": data.manifest["skill_hierarchy"],
        "intent_supervision": data.manifest["intent_supervision"],
        "transition_target_contract": data.manifest["transition_target_contract"],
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
    """Fit the gated model and select a balanced validation checkpoint."""
    if not isinstance(data, AbsoluteBearingTransitionForecastData):
        raise TypeError("Transition-gated training requires notebook-41 prepared data")
    supplied = config or {}
    defaults = (
        gate_adapter_training_config()
        if supplied.get("architecture") == GATE_ADAPTER_ARCHITECTURE
        else default_training_config()
    )
    config = {**defaults, **supplied}
    config["tcn_dilations"] = list(config["tcn_dilations"])
    _validate_config(config)
    output = Path(output).expanduser().resolve()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    precision = effective_precision(device, config["precision"])

    class_weight_state = baseline.fit_effective_number_weighting(data, config)
    handedness_weight_state = fit_handedness_weighting(data, config)
    transition_weight_state = fit_transition_weighting(data, config)
    model = make_model(config, data).to(device)
    mapping = hierarchy_mapping_tensors(data.manifest["skill_hierarchy"], device)
    class_weights = baseline._class_weight_tensor(class_weight_state, device)
    handedness_weights = _handedness_weight_tensor(handedness_weight_state, device)
    transition_weights = _transition_weight_tensor(transition_weight_state, device)
    optimizer = baseline._optimizer(model, config, device)
    draws = len(data.indices["train"]) + baseline.priority_draw_count(data, config)
    steps_per_epoch = math.ceil(draws / config["batch_size"])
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
    baseline_source = source_path.with_name("skill_only_forecasting_gnn.py")
    joint_source = source_path.with_name("joint_forecasting_gnn.py")
    run = {
        "model_contract": _model_contract(config),
        "architecture": config["architecture"],
        "model": model_configuration(config),
        "edge_geometry": {
            "coordinate_system": model.EDGE_COORDINATE_SYSTEM,
            "features": list(ABSOLUTE_BEARING_LOG_RANGE_EDGE_FEATURES),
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
        "skill_target_contract": data.manifest["skill_target_contract"],
        "transition_target_contract": data.manifest["transition_target_contract"],
        "skill_hierarchy": data.manifest["skill_hierarchy"],
        "intent_supervision": data.manifest["intent_supervision"],
        "horizons_s": data.manifest["horizons_s"],
        "history_steps": data.manifest["history_steps"],
        "source_sha256": sha256(source_path),
        "baseline_source_sha256": sha256(baseline_source),
        "joint_source_sha256": sha256(joint_source),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "device": str(device),
        "effective_precision": precision,
        "effective_evaluation_precision": effective_precision(
            device, config["evaluation_precision"]
        ),
        "class_weighting": class_weight_state,
        "handedness_weighting": handedness_weight_state,
        "transition_weighting": transition_weight_state,
        "sampling": {
            "natural_draw_weight": config["natural_draw_weight"],
            "priority_draw_weight": config["priority_draw_weight"],
            "natural_draws": len(data.indices["train"]),
            "supplemental_priority_draws": baseline.priority_draw_count(data, config),
            "priority_repeat_cap": config["priority_repeat_cap"],
            "priority_without_replacement_per_pass": True,
            "engagement_balanced": config["priority_group_balance"],
            "held_out_distribution": "natural and never resampled",
        },
        "mixture": {
            "persistent_branch": (
                "identity copy of the learned current-target-skill distribution; "
                "no trainable persistent expert"
            ),
            "changed_branch": "horizon-conditioned changed-skill destination expert",
            "gate": "horizon-conditioned sigmoid transition probability",
            "composition": "(1-q_h) * p_current + q_h * p_destination_h",
            "gate_temporal_adapter": (
                {
                    "width": config["gate_adapter_width"],
                    "dilation": config["gate_adapter_dilation"],
                    "residual_source": "last shared-TCN state",
                    "horizon_fusion": "gate-specific",
                }
                if config["architecture"] == GATE_ADAPTER_ARCHITECTURE
                else None
            ),
        },
        "training_objective": (
            "transition-weighted final-mixture hierarchical skill loss + "
            "current_skill_loss_weight * current-skill hierarchical loss + "
            "destination_skill_loss_weight * changed-only destination hierarchical loss + "
            "intent_loss_weight * smoothed intent CE + transition_loss_weight * "
            "normalised horizon-weighted gate BCE"
        ),
        "selection": (
            "Weighted validation score combining overall macro-F1, transition-conditioned "
            "macro-F1, and rare-skill macro-F1; exact skill NLL breaks ties; test remains "
            "unopened until final evaluation"
        ),
    }

    rng = np.random.default_rng(config["seed"])
    history = []
    best_score, best_nll, best_epoch, stale_epochs = -float("inf"), float("inf"), 0, 0
    first_epoch = 1
    if resume:
        saved_run = read_json(output / "run.json")
        compared = (
            "model_contract",
            "model",
            "training",
            "data_manifest_sha256",
            "source_sha256",
            "baseline_source_sha256",
            "joint_source_sha256",
            "class_weighting",
            "handedness_weighting",
            "transition_weighting",
        )
        if any(saved_run.get(key) != run.get(key) for key in compared):
            raise ValueError("Resume requires identical model, data, configuration, and source")
        saved = torch.load(output / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        history = saved["history"]
        best_score, best_nll, best_epoch = (
            saved["best_score"],
            saved["best_nll"],
            saved["best_epoch"],
        )
        stale_epochs = saved["stale_epochs"]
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
        baseline.class_weight_table(class_weight_state).to_csv(
            output / "class_weights.csv", index=False
        )
        handedness_weight_table(handedness_weight_state).to_csv(
            output / "handedness_weights.csv", index=False
        )
        transition_weight_table(transition_weight_state).to_csv(
            output / "transition_weights.csv", index=False
        )
        shutil.copy2(source_path, output / "training_source.py")
        shutil.copy2(baseline_source, output / "baseline_training_source.py")
        shutil.copy2(joint_source, output / "joint_model_source.py")

    for epoch in range(first_epoch, config["epochs"] + 1):
        started = time.perf_counter()
        model.train()
        names = (
            "total",
            "skill",
            "persistent_skill",
            "changed_skill",
            "current_skill",
            "destination_skill",
            "intent",
            "transition",
        )
        sums = {name: torch.zeros((), device=device) for name in names}
        batches = 0
        for batch_ids in baseline.diverse_skill_minibatches(data, config, rng):
            batch = skill_batch(data, batch_ids, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, precision):
                outputs = model(batch["inputs"])
                losses = skill_data_loss(
                    outputs,
                    batch,
                    config,
                    mapping,
                    class_weights,
                    handedness_weights,
                    transition_weights,
                )
            if not torch.isfinite(losses["total"]):
                raise ValueError("Nonfinite transition-gated training loss")
            losses["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            optimizer.step()
            scheduler.step()
            for name in names:
                sums[name].add_(losses[name].detach().float())
            batches += 1
        if not batches:
            raise ValueError("No training minibatches were produced")
        means = {name: float(value.div(batches).cpu()) for name, value in sums.items()}
        evaluated = epoch % config["evaluation_interval"] == 0 or epoch == config["epochs"]
        validation = train_result = None
        rare_f1 = macro_f1 = validation_nll = transition_f1 = float("nan")
        persistent_skill_f1 = changed_skill_f1 = selection_score = float("nan")
        improved = stopped = False
        if evaluated:
            if config["evaluate_train_split"]:
                train_result = baseline.evaluate_skill(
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
            validation = baseline.evaluate_skill(
                model,
                data,
                "validation",
                device,
                config["evaluation_batch_size"],
                config,
                class_weight_state,
                handedness_weight_state,
                transition_weight_state,
            )
            rare_f1 = validation["rare_macro_f1"]
            macro_f1 = float(validation["skill_metrics"].macro_f1.mean())
            validation_nll = float(validation["skill_metrics"].nll.mean())
            transition_f1 = float(validation["transition_metrics"].f1.mean())
            conditioned = validation["conditioned_skill_metrics"]
            persistent_values = conditioned.loc[
                conditioned.condition.eq("persistent"), "exact_skill_macro_f1"
            ].dropna()
            changed_values = conditioned.loc[
                conditioned.condition.eq("transition"), "exact_skill_macro_f1"
            ].dropna()
            persistent_skill_f1 = (
                float(persistent_values.mean()) if len(persistent_values) else float("nan")
            )
            changed_skill_f1 = (
                float(changed_values.mean()) if len(changed_values) else float("nan")
            )
            selection_score = (
                config["selection_overall_weight"] * macro_f1
                + config["selection_changed_weight"] * changed_skill_f1
                + config["selection_rare_weight"] * rare_f1
            )
            delta = config["selection_min_delta"]
            improved = selection_score > best_score + delta or (
                abs(selection_score - best_score) <= delta and validation_nll < best_nll
            )
            if improved:
                best_score, best_nll, best_epoch, stale_epochs = (
                    selection_score,
                    validation_nll,
                    epoch,
                    0,
                )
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
            "train_total_loss": means["total"],
            "train_skill_loss": means["skill"],
            "train_persistent_skill_loss": means["persistent_skill"],
            "train_changed_skill_loss": means["changed_skill"],
            "train_current_skill_loss": means["current_skill"],
            "train_destination_skill_loss": means["destination_skill"],
            "train_intent_nll": means["intent"],
            "train_transition_bce": means["transition"],
            "validation_primary_total_loss": (
                validation["losses"]["total"] if evaluated else float("nan")
            ),
            "validation_mean_exact_skill_nll": validation_nll,
            "validation_mean_macro_f1": macro_f1,
            "validation_rare_macro_f1": rare_f1,
            "validation_mean_transition_f1": transition_f1,
            "validation_persistent_skill_macro_f1": persistent_skill_f1,
            "validation_changed_skill_macro_f1": changed_skill_f1,
            "validation_selection_score": selection_score,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "improved": improved,
            "best_epoch": best_epoch,
            "best_validation_selection_score": best_score,
            "stale_evaluations": stale_epochs,
            "early_stopped": stopped,
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        if evaluated:
            validation["skill_metrics"].to_csv(
                output / "epochs" / f"epoch_{epoch:03d}_validation_skill.csv", index=False
            )
            validation["skill_per_class"].to_csv(
                output / "epochs" / f"epoch_{epoch:03d}_validation_per_class.csv", index=False
            )
            validation["transition_metrics"].to_csv(
                output / "epochs" / f"epoch_{epoch:03d}_validation_transition.csv", index=False
            )
            validation["conditioned_skill_metrics"].to_csv(
                output / "epochs" / f"epoch_{epoch:03d}_validation_skill_by_transition.csv",
                index=False,
            )
            if train_result is not None:
                train_result["skill_metrics"].to_csv(
                    output / "epochs" / f"epoch_{epoch:03d}_train_skill.csv", index=False
                )
                train_result["conditioned_skill_metrics"].to_csv(
                    output / "epochs" / f"epoch_{epoch:03d}_train_skill_by_transition.csv",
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
            best_nll,
            best_epoch,
            stale_epochs,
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
                "best_validation_selection_score": (
                    best_score if math.isfinite(best_score) else None
                ),
                "best_validation_mean_exact_skill_nll": (
                    best_nll if math.isfinite(best_nll) else None
                ),
                "test_accessed": False,
            },
        )
        if progress_callback:
            progress_callback(row)
        if callback and evaluated:
            callback(row, validation["skill_metrics"], validation["skill_per_class"])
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
            "best_validation_selection_score": best_score,
            "best_validation_mean_exact_skill_nll": best_nll,
            "test_accessed": False,
        },
    )
    return pd.DataFrame(history)


def load_selected_model(data, run, device="cpu"):
    run = Path(run).expanduser().resolve()
    device = torch.device(device)
    metadata = read_json(run / "run.json")
    architecture = metadata.get("architecture")
    expected_contract = _MODEL_CONTRACTS.get(architecture)
    if (
        expected_contract is None
        or metadata.get("model_contract") != expected_contract
        or metadata.get("data_manifest_sha256") != sha256(data.directory / "manifest.json")
    ):
        raise ValueError("Run contract or prepared dataset differs")
    checkpoint = torch.load(run / "best.pt", map_location=device, weights_only=False)
    if (
        checkpoint.get("model_contract") != expected_contract
        or checkpoint.get("feature_names") != data.manifest["features"]
        or checkpoint.get("skill_hierarchy") != data.manifest["skill_hierarchy"]
        or checkpoint.get("intent_supervision") != data.manifest["intent_supervision"]
    ):
        raise ValueError("Checkpoint contract, features, or taxonomy differs")
    config = {**checkpoint["training"], **checkpoint["model_config"]}
    model = make_model(config, data).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), checkpoint


def final_evaluation(data, run, device="cpu", batch_size=256, overwrite=False):
    """Evaluate the selected checkpoint; access the test split only here."""
    run = Path(run).expanduser().resolve()
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    metadata = read_json(run / "run.json")
    architecture = metadata.get("architecture")
    expected_contract = _MODEL_CONTRACTS.get(architecture)
    if (
        expected_contract is None
        or metadata.get("model_contract") != expected_contract
        or metadata.get("data_manifest_sha256") != sha256(data.directory / "manifest.json")
    ):
        raise ValueError("Run contract or prepared dataset differs")
    required = [
        run / "final_skill_metrics.csv",
        run / "final_skill_per_class.csv",
        run / "final_transition_metrics.csv",
        run / "final_skill_by_transition_metrics.csv",
        run / "selection.json",
        *[run / f"predictions_{split}.npz" for split in ("train", "validation", "test")],
    ]
    if not overwrite and all(path.exists() for path in required):
        return {
            "skill": pd.read_csv(run / "final_skill_metrics.csv"),
            "per_class": pd.read_csv(run / "final_skill_per_class.csv"),
            "transition": pd.read_csv(run / "final_transition_metrics.csv"),
            "conditioned_skill": pd.read_csv(run / "final_skill_by_transition_metrics.csv"),
        }
    model, checkpoint = load_selected_model(data, run, device)
    config = checkpoint["training"]
    rows = {name: [] for name in ("skill", "per_class", "transition", "conditioned_skill")}
    split_results = {}
    for split in ("train", "validation", "test"):
        result = baseline.evaluate_skill(
            model,
            data,
            split,
            torch.device(device),
            batch_size,
            config,
            checkpoint["class_weighting"],
            checkpoint["handedness_weighting"],
            checkpoint["transition_weighting"],
            collect=True,
        )
        split_results[split] = result
        rows["skill"].append(result["skill_metrics"])
        rows["per_class"].append(result["skill_per_class"])
        rows["transition"].append(result["transition_metrics"])
        rows["conditioned_skill"].append(result["conditioned_skill_metrics"])
        ids = result["ids"]
        predictions = result["predictions"]
        np.savez_compressed(
            run / f"predictions_{split}.npz",
            sample_ids=ids,
            skill_probabilities=predictions["skill"],
            skill_target=data.skill_targets[ids],
            family_probabilities=predictions["family"],
            family_target=data.family_targets[ids],
            direction_probabilities=predictions["direction"],
            direction_target=data.direction_targets[ids],
            intent_probabilities=predictions["intent"],
            intent_target=data.intent_targets[ids],
            transition_probabilities=predictions["transition"],
            transition_target=data.transition_targets[ids],
            current_target_skill=data.current_target_skills[ids],
        )
    results = {name: pd.concat(values, ignore_index=True) for name, values in rows.items()}
    results["skill"].to_csv(run / "final_skill_metrics.csv", index=False)
    results["per_class"].to_csv(run / "final_skill_per_class.csv", index=False)
    results["transition"].to_csv(run / "final_transition_metrics.csv", index=False)
    results["conditioned_skill"].to_csv(
        run / "final_skill_by_transition_metrics.csv", index=False
    )
    test = split_results["test"]
    write_json(
        run / "selection.json",
        {
            "best_epoch": int(checkpoint["best_epoch"]),
            "best_validation_selection_score": float(checkpoint["best_score"]),
            "best_validation_mean_exact_skill_nll": float(checkpoint["best_nll"]),
            "test_rare_macro_f1": float(test["rare_macro_f1"]),
            "test_mean_macro_f1": float(test["skill_metrics"].macro_f1.mean()),
            "test_mean_exact_skill_nll": float(test["skill_metrics"].nll.mean()),
            "test_accessed_after_selection": True,
        },
    )
    status = read_json(run / "training_status.json")
    status["test_accessed"] = True
    write_json(run / "training_status.json", status)
    return results
