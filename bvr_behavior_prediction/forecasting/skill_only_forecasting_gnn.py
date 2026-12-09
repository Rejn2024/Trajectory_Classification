"""Skill-only absolute-bearing HGT/TCN forecasting.

This module deliberately omits motion targets and trajectory heads.  A shared
absolute-bearing graph encoder feeds one causal TCN per forecast horizon; every
TCN predicts the hierarchical skill label, auxiliary intent, and whether the
target changes skill before that horizon.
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
    _macro_f1,
    _SkillTemporalSection,
    _transition_weight_tensor,
    _warmup_cosine,
    effective_precision,
    fit_handedness_weighting,
    fit_transition_weighting,
    handedness_weight_table,
    hierarchical_example_loss,
    hierarchical_loss_settings,
    hierarchy_mapping_tensors,
    target_handedness_weights,
    transition_weight_table,
)

MODEL_CONTRACT = (
    "skill-only-transition-hgt-v2-absolute-bearing-log-range-speed-altitude-three-tcn-v1"
)
ARCHITECTURE = "hgt_v2_absolute_bearing_log_range_skill_only_transition_three_tcn"


def default_training_config():
    """Return the regularised, rare-skill-oriented notebook-43 defaults."""
    return {
        "architecture": ARCHITECTURE,
        "seed": 42,
        "width": 128,
        "graph_width": 72,
        "graph_layers": 2,
        "graph_heads": 4,
        "graph_dropout": 0.25,
        "skill_dropout": 0.35,
        "threat_cpa_horizon_s": 30.0,
        "threat_time_scale_s": 5.0,
        "threat_prior_strength": 1.0,
        "missile_distance_floor_m": 1000.0,
        "missile_distance_power": 1.0,
        "tcn_kernel_size": 3,
        "tcn_dilations": [1, 2, 4, 8],
        "epochs": 100,
        "batch_size": 360,
        "evaluation_batch_size": 1800,
        "evaluation_interval": 2,
        "evaluate_train_split": False,
        "evaluation_precision": "bf16",
        "fused_adamw": True,
        "learning_rate": 3e-4,
        "weight_decay": 0.03,
        "gradient_clip": 1.0,
        "label_smoothing": 0.05,
        "changed_skill_loss_weight": 1.0,
        "intent_loss_weight": 0.25,
        "transition_loss_weight": 0.75,
        "transition_positive_weighting": "none",
        "max_transition_positive_weight": 20.0,
        "natural_draw_weight": 4.0,
        "priority_draw_weight": 1.0,
        "priority_repeat_cap": 1,
        "priority_group_balance": True,
        "class_weighting": "effective_number",
        "class_weight_beta": 0.9999,
        "max_class_weight_ratio": 3.0,
        "handedness_weighting": "none",
        "max_handedness_weight_ratio": 20.0,
        "hierarchical_loss": "partial_credit",
        "family_reward": 1.0,
        "handedness_reward": 1.0,
        "rare_class_quantile": 0.25,
        "selection_min_delta": 1e-4,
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


def model_configuration(config):
    keys = (
        "width",
        "graph_width",
        "graph_layers",
        "graph_heads",
        "graph_dropout",
        "skill_dropout",
        "threat_cpa_horizon_s",
        "threat_time_scale_s",
        "threat_prior_strength",
        "missile_distance_floor_m",
        "missile_distance_power",
        "tcn_kernel_size",
        "tcn_dilations",
    )
    return {key: config[key] for key in keys}


class SkillOnlyHGTAbsoluteBearingLogRangeThreeTCN(
    JointForecastHGTAbsoluteBearingLogRangeTransitionSeparateHorizonTCN
):
    """Absolute-bearing graph encoder with three skill TCNs and no motion heads."""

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
        num_families = len(skill_hierarchy["families"])
        num_pairs = len(skill_hierarchy["paired_families"])
        self.skill_sections = nn.ModuleList(
            [
                _SkillTemporalSection(
                    width,
                    tcn_kernel_size,
                    tcn_dilations,
                    skill_dropout,
                    num_families,
                    num_pairs,
                    num_intents,
                    predict_transition=True,
                )
                for _ in HORIZONS
            ]
        )
        self.graph_dropout = float(graph_dropout)
        self.skill_dropout = float(skill_dropout)

    def forward(self, windows):
        frames = self.encode_frames(windows)
        sections = [section(frames) for section in self.skill_sections]
        result = {
            key: torch.stack([section[key] for section in sections], dim=1)
            for key in (
                "family_logits",
                "direction_logits",
                "intent_logits",
                "transition_logits",
            )
        }
        result["skill_log_probs"] = self.compose_skill_log_probabilities(
            result["family_logits"], result["direction_logits"]
        )
        return result


def make_model(config, data):
    if not isinstance(data, AbsoluteBearingTransitionForecastData):
        raise TypeError("Skill-only architecture requires notebook-41 prepared data")
    if data.manifest.get("data_contract") != DATA_CONTRACT:
        raise ValueError("Skill-only architecture requires notebook-41 prepared data")
    options = model_configuration(config)
    return SkillOnlyHGTAbsoluteBearingLogRangeThreeTCN(
        **options,
        num_classes=len(data.classes),
        num_intents=len(data.intent_classes),
        skill_hierarchy=data.manifest["skill_hierarchy"],
        policy_features=data.features.shape[1],
        mean=data.mean,
        std=data.std,
    )


def skill_batch(data, ids, device="cpu"):
    """Materialise only causal inputs and categorical supervision for a batch."""
    ids = np.asarray(ids, dtype=np.int64)
    return {
        "inputs": torch.from_numpy(data.history(ids).astype(np.float32)).to(device),
        "skill_targets": torch.from_numpy(data.skill_targets[ids]).to(device),
        "intent_targets": torch.from_numpy(data.intent_targets[ids]).to(device),
        "transition_targets": torch.from_numpy(data.transition_targets[ids]).to(device),
    }


def fit_effective_number_weighting(data, config):
    """Fit capped effective-number leaf weights and freeze the rare-skill set."""
    mode = config["class_weighting"]
    if mode not in ("none", "effective_number"):
        raise ValueError("class_weighting must be none or effective_number")
    beta = float(config["class_weight_beta"])
    cap = float(config["max_class_weight_ratio"])
    quantile = float(config["rare_class_quantile"])
    if not 0 <= beta < 1:
        raise ValueError("class_weight_beta must be in [0, 1)")
    if not math.isfinite(cap) or cap < 1:
        raise ValueError("max_class_weight_ratio must be finite and at least one")
    if not 0 < quantile <= 0.5:
        raise ValueError("rare_class_quantile must be in (0, 0.5]")

    targets = np.asarray(data.skill_targets[data.indices["train"]])
    counts = []
    weights = []
    for horizon in range(len(HORIZONS)):
        labels = targets[:, horizon]
        count = np.bincount(labels[labels >= 0], minlength=len(data.classes)).astype(np.int64)
        present = count > 0
        if not present.any():
            raise ValueError(f"No retained training labels at +{HORIZONS[horizon]:g}s")
        weight = np.zeros(len(data.classes), dtype=np.float64)
        if mode == "none":
            weight[present] = 1
        else:
            if beta == 0:
                raw = np.ones(int(present.sum()), dtype=np.float64)
            else:
                raw = (1 - beta) / (1 - np.power(beta, count[present]))
            raw = np.minimum(raw, raw.min() * cap)
            weight[present] = raw
            weight /= np.dot(count, weight) / count.sum()
        counts.append(count.tolist())
        weights.append(weight.tolist())

    total_support = np.asarray(counts, dtype=np.int64).sum(0)
    present_support = total_support[total_support > 0]
    cutoff = float(np.quantile(present_support, quantile, method="higher"))
    rare = np.flatnonzero((total_support > 0) & (total_support <= cutoff))
    if not len(rare):
        rare = np.asarray([int(np.flatnonzero(total_support > 0)[np.argmin(present_support)])])
    return {
        "mode": mode,
        "beta": beta,
        "max_class_weight_ratio": cap,
        "classes": list(data.classes),
        "horizons_s": HORIZONS.tolist(),
        "counts": counts,
        "weights": weights,
        "rare_class_quantile": quantile,
        "rare_support_cutoff": cutoff,
        "rare_class_indices": rare.tolist(),
        "rare_classes": [data.classes[index] for index in rare],
        "fitted_on": "retained training skill labels only; held-out labels are never counted",
        "normalisation": (
            "sample-frequency weighted mean one per horizon after capping the maximum-to-minimum "
            "present-class weight ratio"
        ),
    }


def class_weight_table(state):
    rows = []
    rare = set(state["rare_class_indices"])
    for horizon, seconds in enumerate(state["horizons_s"]):
        total = sum(state["counts"][horizon])
        for index, skill in enumerate(state["classes"]):
            support = state["counts"][horizon][index]
            rows.append(
                {
                    "horizon_s": seconds,
                    "skill": skill,
                    "training_support": support,
                    "training_frequency": support / total if total else 0,
                    "weight": state["weights"][horizon][index],
                    "rare_selection_class": index in rare,
                }
            )
    return pd.DataFrame(rows)


def _class_weight_tensor(state, device):
    return torch.tensor(state["weights"], dtype=torch.float32, device=device)


def _group_balanced_priority_weights(data, priority):
    scores = np.asarray(data.priority_sampling_scores[priority], dtype=np.float64)
    if (scores <= 0).any() or not np.isfinite(scores).all():
        raise ValueError("Priority candidates must have finite positive scores")
    if not {"episode_id", "target_id"}.issubset(data.samples.columns):
        return scores / scores.sum()
    keys = list(
        zip(
            data.samples.iloc[priority].episode_id.astype(str),
            data.samples.iloc[priority].target_id.astype(str),
        )
    )
    totals = {}
    for key, score in zip(keys, scores):
        totals[key] = totals.get(key, 0.0) + score
    balanced = np.asarray([score / totals[key] for key, score in zip(keys, scores)])
    return balanced / balanced.sum()


def priority_draw_count(data, config):
    natural = float(config["natural_draw_weight"])
    priority = float(config["priority_draw_weight"])
    requested = round(len(data.indices["train"]) * priority / natural)
    pool = int((data.priority_sampling_scores[data.indices["train"]] > 0).sum())
    return min(requested, pool * int(config["priority_repeat_cap"]))


def diverse_skill_minibatches(data, config, rng):
    """Visit all natural samples once, then add capped, diverse priority draws.

    A 4:1 natural:priority ratio means one supplemental priority example for
    every four natural examples.  Priority sampling is without replacement in
    each pass.  With the default repeat cap of one, a window appears at most
    twice in an epoch: once naturally and once as a priority supplement.
    """
    training = np.asarray(data.indices["train"], dtype=np.int64)
    priority = training[data.priority_sampling_scores[training] > 0]
    count = priority_draw_count(data, config)
    selected = []
    remaining = count
    probabilities = (
        _group_balanced_priority_weights(data, priority)
        if config["priority_group_balance"]
        else np.asarray(data.priority_sampling_scores[priority], dtype=np.float64)
    )
    probabilities /= probabilities.sum()
    for _ in range(config["priority_repeat_cap"]):
        if remaining <= 0:
            break
        take = min(remaining, len(priority))
        selected.append(rng.choice(priority, size=take, replace=False, p=probabilities))
        remaining -= take
    supplements = np.concatenate(selected) if selected else np.empty(0, dtype=np.int64)
    order = np.concatenate((rng.permutation(training), supplements))
    order = order[rng.permutation(len(order))]
    size = config["batch_size"]
    return [order[start : start + size] for start in range(0, len(order), size)]


def _smoothed_hierarchical_example_losses(
    family_logits,
    direction_logits,
    targets,
    mapping,
    class_weights,
    handedness_weights,
    label_smoothing,
    **settings,
):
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
        label_smoothing=label_smoothing,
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
            label_smoothing=label_smoothing,
        )
    else:
        direction_ce = torch.zeros_like(family_ce)
    hand_weight = target_handedness_weights(targets, mapping, handedness_weights)
    combined = hierarchical_example_loss(
        family_ce,
        direction_ce,
        direction_targets >= 0,
        handedness_weight=hand_weight,
        **settings,
    )
    combined = combined * class_weights.gather(1, safe.T).T
    return combined


def _equal_horizon_mean(values, valid):
    counts = valid.sum(0)
    active = counts > 0
    per_horizon = (values * valid).sum(0) / counts.clamp_min(1)
    return (per_horizon * active).sum() / active.sum().clamp_min(1)


def transition_conditioned_skill_losses(
    values,
    skill_targets,
    transition_targets,
    changed_skill_loss_weight,
):
    """Return the weighted skill objective and its two unweighted strata.

    The weighted objective multiplies changed-skill examples before normalising
    by the sum of weights independently at each horizon.  Consequently a weight
    of one exactly reproduces the notebook-43 skill objective, while larger
    values increase the gradient contribution of transition destinations without
    changing the overall loss scale solely because weights were introduced.
    """
    if values.shape != skill_targets.shape or transition_targets.shape != skill_targets.shape:
        raise ValueError("Skill losses, skill targets, and transition targets must align")
    valid = (skill_targets >= 0) & (transition_targets >= 0)
    changed = valid & (transition_targets == 1)
    persistent = valid & (transition_targets == 0)
    weights = torch.where(
        changed,
        values.new_tensor(changed_skill_loss_weight),
        values.new_ones(()),
    )
    weighted_counts = (weights * valid).sum(0)
    active = weighted_counts > 0
    per_horizon = (values * weights * valid).sum(0) / weighted_counts.clamp_min(1)
    weighted = (per_horizon * active).sum() / active.sum().clamp_min(1)
    return {
        "skill": weighted,
        "persistent_skill": _equal_horizon_mean(values, persistent),
        "changed_skill": _equal_horizon_mean(values, changed),
    }


def skill_data_loss(
    outputs,
    batch,
    config,
    mapping,
    class_weights,
    handedness_weights=None,
    transition_positive_weights=None,
):
    settings = hierarchical_loss_settings(config)
    skill_values = _smoothed_hierarchical_example_losses(
        outputs["family_logits"],
        outputs["direction_logits"],
        batch["skill_targets"],
        mapping,
        class_weights,
        handedness_weights,
        config["label_smoothing"],
        **settings,
    )
    skill_losses = transition_conditioned_skill_losses(
        skill_values,
        batch["skill_targets"],
        batch["transition_targets"],
        config.get("changed_skill_loss_weight", 1.0),
    )
    intent_values = nn.functional.cross_entropy(
        outputs["intent_logits"].float().transpose(1, 2),
        batch["intent_targets"],
        ignore_index=-1,
        reduction="none",
        label_smoothing=config["label_smoothing"],
    )
    intent = _equal_horizon_mean(intent_values, batch["intent_targets"] >= 0)
    transition_valid = batch["transition_targets"] >= 0
    transition_safe = batch["transition_targets"].clamp_min(0).float()
    transition_values = nn.functional.binary_cross_entropy_with_logits(
        outputs["transition_logits"].float(), transition_safe, reduction="none"
    )
    if transition_positive_weights is not None:
        transition_values = transition_values * torch.where(
            transition_safe > 0, transition_positive_weights[None], 1
        )
    transition = _equal_horizon_mean(transition_values, transition_valid)
    total = (
        skill_losses["skill"]
        + config["intent_loss_weight"] * intent
        + config["transition_loss_weight"] * transition
    )
    return {
        "total": total,
        **skill_losses,
        "intent": intent,
        "transition": transition,
    }


def _skill_accumulators(num_classes):
    return [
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


def evaluate_skill(
    model,
    data,
    split,
    device,
    batch_size,
    config,
    class_weight_state,
    handedness_weight_state=None,
    transition_weight_state=None,
    collect=False,
):
    model.eval()
    device = torch.device(device)
    precision = effective_precision(device, config["evaluation_precision"])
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
    rare_indices = set(class_weight_state["rare_class_indices"])
    family_reward = settings["family_reward"]
    handedness_reward = settings["handedness_reward"]
    credit_denominator = family_reward + handedness_reward
    skill_acc = _skill_accumulators(len(data.classes))
    transition_acc = [
        {"count": 0, "positive": 0, "correct": 0, "tp": 0, "fp": 0, "fn": 0, "nll": 0.0}
        for _ in HORIZONS
    ]
    conditioned = [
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
    loss_sums = {
        name: np.zeros(len(HORIZONS), dtype=np.float64)
        for name in ("skill", "persistent_skill", "changed_skill", "intent", "transition")
    }
    loss_counts = {name: np.zeros(len(HORIZONS), dtype=np.float64) for name in loss_sums}
    collected = {name: [] for name in ("skill", "family", "direction", "intent", "transition")}

    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start : start + batch_size]
            batch = skill_batch(data, batch_ids, device)
            with _autocast(device, precision):
                outputs = model(batch["inputs"])
            skill_values = _smoothed_hierarchical_example_losses(
                outputs["family_logits"].float(),
                outputs["direction_logits"].float(),
                batch["skill_targets"],
                mapping,
                class_weights,
                handedness_weights,
                config["label_smoothing"],
                **settings,
            )
            intent_values = nn.functional.cross_entropy(
                outputs["intent_logits"].float().transpose(1, 2),
                batch["intent_targets"],
                ignore_index=-1,
                reduction="none",
                label_smoothing=config["label_smoothing"],
            )
            transition_safe = batch["transition_targets"].clamp_min(0).float()
            transition_values = nn.functional.binary_cross_entropy_with_logits(
                outputs["transition_logits"].float(), transition_safe, reduction="none"
            )
            if transition_positive_weights is not None:
                transition_values = transition_values * torch.where(
                    transition_safe > 0, transition_positive_weights[None], 1
                )
            skill_valid = (batch["skill_targets"] >= 0) & (batch["transition_targets"] >= 0)
            changed_skill = skill_valid & (batch["transition_targets"] == 1)
            persistent_skill = skill_valid & (batch["transition_targets"] == 0)
            skill_weights = torch.where(
                changed_skill,
                skill_values.new_tensor(config.get("changed_skill_loss_weight", 1.0)),
                skill_values.new_ones(()),
            )
            masks = {
                "persistent_skill": persistent_skill,
                "changed_skill": changed_skill,
                "intent": batch["intent_targets"] >= 0,
                "transition": batch["transition_targets"] >= 0,
            }
            loss_sums["skill"] += (skill_values * skill_weights * skill_valid).sum(0).cpu().numpy()
            loss_counts["skill"] += (skill_weights * skill_valid).sum(0).cpu().numpy()
            for name, values in (
                ("persistent_skill", skill_values),
                ("changed_skill", skill_values),
                ("intent", intent_values),
                ("transition", transition_values),
            ):
                loss_sums[name] += (values * masks[name]).sum(0).cpu().numpy()
                loss_counts[name] += masks[name].sum(0).cpu().numpy()

            skill_log = outputs["skill_log_probs"].float().cpu().numpy()
            skill_prediction = skill_log.argmax(-1)
            family_prediction = outputs["family_logits"].float().argmax(-1).cpu().numpy()
            direction_prediction = outputs["direction_logits"].float().argmax(-1).cpu().numpy()
            intent_prediction = outputs["intent_logits"].float().argmax(-1).cpu().numpy()
            transition_probability = outputs["transition_logits"].float().sigmoid().cpu().numpy()
            skill_truth = data.skill_targets[batch_ids]
            transition_truth = data.transition_targets[batch_ids]
            transition_prediction = transition_probability >= 0.5

            for horizon in range(len(HORIZONS)):
                transition_valid = transition_truth[:, horizon] >= 0
                truth_transition = transition_truth[transition_valid, horizon]
                predicted_transition = transition_prediction[transition_valid, horizon]
                probability = np.clip(
                    transition_probability[transition_valid, horizon], 1e-7, 1 - 1e-7
                )
                accumulator = transition_acc[horizon]
                accumulator["count"] += len(truth_transition)
                accumulator["positive"] += int(truth_transition.sum())
                accumulator["correct"] += int((predicted_transition == truth_transition).sum())
                accumulator["tp"] += int((predicted_transition & (truth_transition == 1)).sum())
                accumulator["fp"] += int((predicted_transition & (truth_transition == 0)).sum())
                accumulator["fn"] += int((~predicted_transition & (truth_transition == 1)).sum())
                accumulator["nll"] += float(
                    -(
                        truth_transition * np.log(probability)
                        + (1 - truth_transition) * np.log(1 - probability)
                    ).sum()
                )

                valid = skill_truth[:, horizon] >= 0
                if not valid.any():
                    continue
                truth = skill_truth[valid, horizon]
                predicted = skill_prediction[valid, horizon]
                true_family = skill_family[truth]
                pair = skill_pair[truth]
                true_direction = skill_direction[truth]
                nll = -skill_log[valid, horizon, truth]
                values = skill_acc[horizon]
                values["count"] += len(truth)
                values["nll"] += float(nll.sum())
                values["correct"] += int((predicted == truth).sum())
                family_correct = family_prediction[valid, horizon] == true_family
                values["family_correct"] += int(family_correct.sum())
                values["intent_correct"] += int(
                    (intent_prediction[valid, horizon] == intent_map[truth]).sum()
                )
                directional = pair >= 0
                direction_correct = np.empty(0, dtype=bool)
                if directional.any():
                    predicted_direction = direction_prediction[
                        np.flatnonzero(valid)[directional], horizon, pair[directional]
                    ]
                    direction_correct = predicted_direction == true_direction[directional]
                    values["direction_count"] += int(directional.sum())
                    values["direction_correct"] += int(direction_correct.sum())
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
                state = transition_truth[valid, horizon]
                for transition_state in (0, 1):
                    state_mask = state == transition_state
                    condition = conditioned[horizon][transition_state]
                    condition["count"] += int(state_mask.sum())
                    condition["nll"] += float(nll[state_mask].sum())
                    np.add.at(
                        condition["confusion"],
                        (truth[state_mask], predicted[state_mask]),
                        1,
                    )

            if collect:
                collected["skill"].append(np.exp(skill_log).astype(np.float32))
                collected["family"].append(
                    outputs["family_logits"].float().softmax(-1).cpu().numpy().astype(np.float32)
                )
                collected["direction"].append(
                    outputs["direction_logits"].float().softmax(-1).cpu().numpy().astype(np.float32)
                )
                collected["intent"].append(
                    outputs["intent_logits"].float().softmax(-1).cpu().numpy().astype(np.float32)
                )
                collected["transition"].append(transition_probability.astype(np.float32))

    skill_rows = []
    per_class_rows = []
    transition_rows = []
    conditioned_rows = []
    for horizon, seconds in enumerate(HORIZONS):
        values = skill_acc[horizon]
        count = values["count"]
        if not count:
            raise ValueError(f"No valid {split} skill targets at +{seconds:g}s")
        skill_rows.append(
            {
                "split": split,
                "horizon_s": float(seconds),
                "samples": count,
                "nll": values["nll"] / count,
                "accuracy": values["correct"] / count,
                "macro_f1": _macro_f1(values["confusion"]),
                "family_accuracy": values["family_correct"] / count,
                "direction_accuracy": (
                    values["direction_correct"] / values["direction_count"]
                    if values["direction_count"]
                    else float("nan")
                ),
                "intent_accuracy": values["intent_correct"] / count,
                "hierarchical_credit": values["credit"] / count,
            }
        )
        confusion = values["confusion"]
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
                    "is_rare": class_index in rare_indices,
                    "support": int(true_count[class_index]),
                    "nll": (
                        values["class_nll"][class_index] / true_count[class_index]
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

        transition_values = transition_acc[horizon]
        transition_count = transition_values["count"]
        precision = (
            transition_values["tp"] / (transition_values["tp"] + transition_values["fp"])
            if transition_values["tp"] + transition_values["fp"]
            else 0.0
        )
        recall = (
            transition_values["tp"] / (transition_values["tp"] + transition_values["fn"])
            if transition_values["tp"] + transition_values["fn"]
            else 0.0
        )
        transition_rows.append(
            {
                "split": split,
                "horizon_s": float(seconds),
                "samples": transition_count,
                "transitions": transition_values["positive"],
                "transition_rate": transition_values["positive"] / transition_count,
                "nll": transition_values["nll"] / transition_count,
                "accuracy": transition_values["correct"] / transition_count,
                "precision": precision,
                "recall": recall,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            }
        )
        for state, name in enumerate(("persistent", "transition")):
            condition = conditioned[horizon][state]
            conditioned_rows.append(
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

    losses = {}
    for name in loss_sums:
        active = loss_counts[name] > 0
        losses[name] = (
            float(np.mean(loss_sums[name][active] / loss_counts[name][active]))
            if active.any()
            else float("nan")
        )
    losses["total"] = (
        losses["skill"]
        + config["intent_loss_weight"] * losses["intent"]
        + config["transition_loss_weight"] * losses["transition"]
    )
    per_class = pd.DataFrame(per_class_rows)
    rare_rows = per_class.loc[per_class.is_rare & per_class.support.gt(0)]
    return {
        "losses": losses,
        "skill_metrics": pd.DataFrame(skill_rows),
        "skill_per_class": per_class,
        "transition_metrics": pd.DataFrame(transition_rows),
        "conditioned_skill_metrics": pd.DataFrame(conditioned_rows),
        "rare_macro_f1": float(rare_rows.f1.mean()),
        "predictions": (
            {name: np.concatenate(values) for name, values in collected.items()}
            if collect
            else None
        ),
        "ids": ids,
    }


def _validate_config(config):
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Expected architecture {ARCHITECTURE}")
    for name in (
        "seed",
        "epochs",
        "batch_size",
        "evaluation_batch_size",
        "evaluation_interval",
        "cpu_threads",
        "priority_repeat_cap",
        "early_stopping_min_epochs",
        "early_stopping_patience",
    ):
        value = config[name]
        minimum = 0 if name == "seed" else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer at least {minimum}")
    for name in (
        "learning_rate",
        "gradient_clip",
        "natural_draw_weight",
        "priority_draw_weight",
        "changed_skill_loss_weight",
    ):
        value = config[name]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be finite and positive")
    for name in (
        "weight_decay",
        "intent_loss_weight",
        "transition_loss_weight",
        "selection_min_delta",
    ):
        value = config[name]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be finite and nonnegative")
    if (
        isinstance(config["label_smoothing"], bool)
        or not isinstance(config["label_smoothing"], (int, float))
        or not math.isfinite(config["label_smoothing"])
        or not 0 <= config["label_smoothing"] < 1
    ):
        raise ValueError("label_smoothing must be in [0, 1)")
    if config["lr_schedule"] != "warmup_cosine":
        raise ValueError("Only warmup_cosine scheduling is supported")
    for name in ("early_stopping", "evaluate_train_split", "fused_adamw", "priority_group_balance"):
        if not isinstance(config[name], bool):
            raise TypeError(f"{name} must be boolean")
    effective_precision(torch.device("cpu"), config["precision"])
    effective_precision(torch.device("cpu"), config["evaluation_precision"])
    hierarchical_loss_settings(config)


def _optimizer(model, config, device):
    decay = []
    no_decay = []
    for parameter in model.parameters():
        (decay if parameter.ndim > 1 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config["learning_rate"],
        fused=bool(config["fused_adamw"] and device.type == "cuda"),
    )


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
        "model_contract": MODEL_CONTRACT,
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
    """Fit the skill-only network and select on validation rare-class macro-F1."""
    if not isinstance(data, AbsoluteBearingTransitionForecastData):
        raise TypeError("Skill-only training requires notebook-41 prepared data")
    config = {**default_training_config(), **(config or {})}
    config["tcn_dilations"] = list(config["tcn_dilations"])
    _validate_config(config)
    output = Path(output).expanduser().resolve()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    precision = effective_precision(device, config["precision"])

    class_weight_state = fit_effective_number_weighting(data, config)
    handedness_weight_state = fit_handedness_weighting(data, config)
    transition_weight_state = fit_transition_weighting(data, config)
    model = make_model(config, data).to(device)
    mapping = hierarchy_mapping_tensors(data.manifest["skill_hierarchy"], device)
    class_weights = _class_weight_tensor(class_weight_state, device)
    handedness_weights = _handedness_weight_tensor(handedness_weight_state, device)
    transition_weights = _transition_weight_tensor(transition_weight_state, device)
    optimizer = _optimizer(model, config, device)
    draws = len(data.indices["train"]) + priority_draw_count(data, config)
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
    joint_source = source_path.with_name("joint_forecasting_gnn.py")
    run = {
        "model_contract": MODEL_CONTRACT,
        "architecture": ARCHITECTURE,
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
            "supplemental_priority_draws": priority_draw_count(data, config),
            "priority_repeat_cap": config["priority_repeat_cap"],
            "priority_without_replacement_per_pass": True,
            "engagement_balanced": config["priority_group_balance"],
            "held_out_distribution": "natural and never resampled",
        },
        "training_objective": (
            "capped effective-number weighted hierarchical skill loss with label smoothing, "
            "with changed-skill examples multiplied by changed_skill_loss_weight and "
            "renormalised independently per horizon + intent_weight * smoothed intent CE + "
            "transition_weight * transition BCE; AdamW applies L2-style decay only to "
            "matrix/tensor weights"
        ),
        "selection": (
            "Highest validation macro-F1 across training-defined rare skills; exact skill NLL "
            "breaks ties; test remains unopened until final evaluation"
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
        class_weight_table(class_weight_state).to_csv(output / "class_weights.csv", index=False)
        handedness_weight_table(handedness_weight_state).to_csv(
            output / "handedness_weights.csv", index=False
        )
        transition_weight_table(transition_weight_state).to_csv(
            output / "transition_weights.csv", index=False
        )
        shutil.copy2(source_path, output / "training_source.py")
        shutil.copy2(joint_source, output / "joint_model_source.py")

    for epoch in range(first_epoch, config["epochs"] + 1):
        started = time.perf_counter()
        model.train()
        names = (
            "total",
            "skill",
            "persistent_skill",
            "changed_skill",
            "intent",
            "transition",
        )
        sums = {name: torch.zeros((), device=device) for name in names}
        batches = 0
        for batch_ids in diverse_skill_minibatches(data, config, rng):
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
                raise ValueError("Nonfinite skill-only training loss")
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
        persistent_skill_f1 = changed_skill_f1 = float("nan")
        improved = stopped = False
        if evaluated:
            if config["evaluate_train_split"]:
                train_result = evaluate_skill(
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
            validation = evaluate_skill(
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
            changed_skill_f1 = float(changed_values.mean()) if len(changed_values) else float("nan")
            delta = config["selection_min_delta"]
            improved = rare_f1 > best_score + delta or (
                abs(rare_f1 - best_score) <= delta and validation_nll < best_nll
            )
            if improved:
                best_score, best_nll, best_epoch, stale_epochs = (
                    rare_f1,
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
            "train_intent_nll": means["intent"],
            "train_transition_bce": means["transition"],
            "validation_total_loss": validation["losses"]["total"] if evaluated else float("nan"),
            "validation_mean_exact_skill_nll": validation_nll,
            "validation_mean_macro_f1": macro_f1,
            "validation_rare_macro_f1": rare_f1,
            "validation_mean_transition_f1": transition_f1,
            "validation_persistent_skill_macro_f1": persistent_skill_f1,
            "validation_changed_skill_macro_f1": changed_skill_f1,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "improved": improved,
            "best_epoch": best_epoch,
            "best_validation_rare_macro_f1": best_score,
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
                "best_validation_rare_macro_f1": (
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
            "best_validation_rare_macro_f1": best_score,
            "best_validation_mean_exact_skill_nll": best_nll,
            "test_accessed": False,
        },
    )
    return pd.DataFrame(history)


def load_selected_model(data, run, device="cpu"):
    run = Path(run).expanduser().resolve()
    device = torch.device(device)
    metadata = read_json(run / "run.json")
    if (
        metadata.get("model_contract") != MODEL_CONTRACT
        or metadata.get("architecture") != ARCHITECTURE
        or metadata.get("data_manifest_sha256") != sha256(data.directory / "manifest.json")
    ):
        raise ValueError("Run contract or prepared dataset differs")
    checkpoint = torch.load(run / "best.pt", map_location=device, weights_only=False)
    if (
        checkpoint.get("model_contract") != MODEL_CONTRACT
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
    """Evaluate the validation-selected checkpoint; access the test split only here."""
    run = Path(run).expanduser().resolve()
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    metadata = read_json(run / "run.json")
    if (
        metadata.get("model_contract") != MODEL_CONTRACT
        or metadata.get("architecture") != ARCHITECTURE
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
        result = evaluate_skill(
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
    results["conditioned_skill"].to_csv(run / "final_skill_by_transition_metrics.csv", index=False)
    test = split_results["test"]
    write_json(
        run / "selection.json",
        {
            "best_epoch": int(checkpoint["best_epoch"]),
            "best_validation_rare_macro_f1": float(checkpoint["best_score"]),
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
