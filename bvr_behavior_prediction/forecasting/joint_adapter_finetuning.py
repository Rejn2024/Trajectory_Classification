"""Conservative joint gate/destination-adapter fine-tuning for notebook 54."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import skill_only_forecasting_gnn as baseline
from . import transition_gated_skill_forecasting_gnn as gated
from .destination_transition_corpus import DestinationTransitionWindowData
from .joint_forecasting import HORIZONS, read_json, sha256, write_json
from .joint_forecasting_gnn import (
    _autocast,
    _handedness_weight_tensor,
    _history_tcn,
    effective_precision,
    hierarchical_loss_settings,
    hierarchy_mapping_tensors,
)

MODEL_CONTRACT = "joint-gate-destination-adapter-finetune-v1"
ARCHITECTURE = "notebook50_identity_gate_destination_temporal_adapters"


class JointGateDestinationAdapterMoE(gated.HorizonConditionedTransitionGatedSkillMoE):
    """Notebook-50 MoE with independent residual adapters for gate and destination."""

    def __init__(
        self,
        *,
        gate_adapter_width=64,
        gate_adapter_dilation=8,
        destination_adapter_width=64,
        destination_adapter_dilation=8,
        width=128,
        tcn_kernel_size=3,
        skill_dropout=0.35,
        **options,
    ):
        for name, value in (
            ("gate_adapter_width", gate_adapter_width),
            ("gate_adapter_dilation", gate_adapter_dilation),
            ("destination_adapter_width", destination_adapter_width),
            ("destination_adapter_dilation", destination_adapter_dilation),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        super().__init__(
            width=width,
            tcn_kernel_size=tcn_kernel_size,
            skill_dropout=skill_dropout,
            **options,
        )
        self.gate_adapter_input = nn.Sequential(nn.Linear(width, gate_adapter_width), nn.GELU())
        self.gate_adapter_temporal = _history_tcn(
            gate_adapter_width,
            tcn_kernel_size,
            (gate_adapter_dilation,),
            skill_dropout,
        )
        self.gate_adapter_output = nn.Linear(gate_adapter_width, width)
        self.gate_adapter_norm = nn.LayerNorm(width)
        self.gate_horizon_fusion = copy.deepcopy(self.horizon_fusion)

        self.destination_adapter_input = nn.Sequential(
            nn.Linear(width, destination_adapter_width), nn.GELU()
        )
        self.destination_adapter_temporal = _history_tcn(
            destination_adapter_width,
            tcn_kernel_size,
            (destination_adapter_dilation,),
            skill_dropout,
        )
        self.destination_adapter_output = nn.Linear(destination_adapter_width, width)
        self.destination_adapter_norm = nn.LayerNorm(width)
        self.destination_horizon_fusion = copy.deepcopy(self.horizon_fusion)
        self.register_buffer("gate_temperature", torch.ones(len(HORIZONS)))
        self.register_buffer("gate_bias", torch.zeros(len(HORIZONS)))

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

        destination_delta = self.destination_adapter_output(
            self.destination_adapter_temporal(self.destination_adapter_input(shared_frames))[:, -1]
        )
        destination_shared = shared + self.destination_adapter_norm(destination_delta)
        destination_conditioned = self.destination_horizon_fusion(
            torch.cat(
                (
                    destination_shared[:, None, :].expand(-1, len(HORIZONS), -1),
                    horizon,
                ),
                -1,
            )
        )
        destination_family_logits = self.destination_family_head(destination_conditioned)
        destination_direction_logits = self.destination_direction_head(
            destination_conditioned
        ).reshape(batch_size, len(HORIZONS), self.num_pairs, 2)
        raw_destination_log_probs = self.compose_skill_log_probabilities(
            destination_family_logits, destination_direction_logits
        )
        current_probability = current_skill_log_probs.detach().exp()[:, None]
        destination_skill_log_probs = (
            raw_destination_log_probs + (1 - current_probability).clamp_min(1e-6).log()
        )
        destination_skill_log_probs = destination_skill_log_probs - (
            destination_skill_log_probs.logsumexp(-1, keepdim=True)
        )

        gate_delta = self.gate_adapter_output(
            self.gate_adapter_temporal(self.gate_adapter_input(shared_frames))[:, -1]
        )
        gate_shared = shared + self.gate_adapter_norm(gate_delta)
        gate_conditioned = self.gate_horizon_fusion(
            torch.cat(
                (gate_shared[:, None, :].expand(-1, len(HORIZONS), -1), horizon),
                -1,
            )
        )
        raw_transition_logits = self.transition_gate(gate_conditioned).squeeze(-1)
        transition_logits = raw_transition_logits / self.gate_temperature.clamp_min(1e-4) + (
            self.gate_bias
        )
        skill_log_probs = gated.transition_gated_skill_log_probs(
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
            "raw_transition_logits": raw_transition_logits,
            "current_skill_log_probs": current_skill_log_probs,
            "current_family_logits": current_family_logits,
            "current_direction_logits": current_direction_logits,
            "destination_skill_log_probs": destination_skill_log_probs,
            "destination_family_logits": destination_family_logits,
            "destination_direction_logits": destination_direction_logits,
        }


def default_finetuning_config():
    """Defaults favour natural-distribution calibration over aggressive gate recall."""
    return {
        "seed": 42,
        "gate_adapter_width": 64,
        "gate_adapter_dilation": 8,
        "destination_adapter_width": 64,
        "destination_adapter_dilation": 8,
        "warmup_epochs": 6,
        "joint_epochs": 24,
        "batch_size": 360,
        "evaluation_batch_size": 1800,
        "evaluation_interval": 1,
        "learning_rate": 1e-4,
        "weight_decay": 0.02,
        "gradient_clip": 1.0,
        "natural_draw_weight": 2.0,
        "priority_draw_weight": 1.0,
        "targeted_draw_weight": 1.0,
        "destination_loss_weight": 1.0,
        "natural_gate_loss_weight": 0.75,
        "targeted_gate_loss_weight": 0.25,
        "mixture_loss_weight": 0.25,
        "l2_sp_weight": 1e-4,
        "destination_horizon_loss_weights": [1.0, 1.0, 1.0],
        # Mild rather than inverse-prevalence weighting.  Positive transition
        # endpoints at 1/2/5 seconds receive these BCE multipliers.
        "gate_positive_weights": [3.0, 2.5, 1.5],
        "selection_changed_weight": 0.75,
        "selection_rare_weight": 0.25,
        "persistent_f1_max_drop": 0.01,
        "overall_nll_max_increase": 0.02,
        "selection_min_delta": 1e-4,
        "early_stopping_patience": 8,
        "early_stopping_min_joint_epochs": 6,
        "precision": "bf16",
        "evaluation_precision": "bf16",
        "calibration_max_windows": 250_000,
        "calibration_max_iterations": 100,
        "cpu_threads": 4,
    }


def _validate_config(config):
    if config["warmup_epochs"] < 0 or config["joint_epochs"] < 1:
        raise ValueError("Use nonnegative warm-up and at least one joint epoch")
    if config["batch_size"] < 1 or config["evaluation_batch_size"] < 1:
        raise ValueError("Batch sizes must be positive")
    for name in (
        "natural_draw_weight",
        "priority_draw_weight",
        "targeted_draw_weight",
        "destination_loss_weight",
        "natural_gate_loss_weight",
        "targeted_gate_loss_weight",
        "mixture_loss_weight",
        "l2_sp_weight",
    ):
        if not math.isfinite(config[name]) or config[name] < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if config["natural_draw_weight"] <= 0 or config["targeted_draw_weight"] <= 0:
        raise ValueError("Natural and targeted draw weights must be positive")
    for name in ("destination_horizon_loss_weights", "gate_positive_weights"):
        values = np.asarray(config[name], dtype=float)
        if values.shape != (len(HORIZONS),) or not np.isfinite(values).all():
            raise ValueError(f"{name} must contain three finite values")
        if (values <= 0).any():
            raise ValueError(f"{name} values must be positive")
    if not math.isclose(
        config["selection_changed_weight"] + config["selection_rare_weight"],
        1.0,
        abs_tol=1e-8,
    ):
        raise ValueError("Validation selection weights must sum to one")


def _adapter_parameter_names(model):
    prefixes = (
        "gate_adapter_",
        "gate_horizon_fusion.",
        "transition_gate.",
        "destination_adapter_",
        "destination_horizon_fusion.",
        "destination_family_head.",
        "destination_direction_head.",
    )
    return [name for name, _ in model.named_parameters() if name.startswith(prefixes)]


def _destination_parameter_names(model):
    prefixes = (
        "destination_adapter_",
        "destination_horizon_fusion.",
        "destination_family_head.",
        "destination_direction_head.",
    )
    return [name for name, _ in model.named_parameters() if name.startswith(prefixes)]


def load_notebook50_with_identity_adapters(
    natural_data,
    base_run,
    *,
    device="cpu",
    gate_adapter_width=64,
    gate_adapter_dilation=8,
    destination_adapter_width=64,
    destination_adapter_dilation=8,
):
    """Load notebook 50 and add zero-output residual adapters without changing predictions."""
    base_model, checkpoint = gated.load_selected_model(natural_data, base_run, device)
    if checkpoint["training"].get("architecture") != gated.ARCHITECTURE:
        raise ValueError("Notebook 54 requires a notebook-50 base checkpoint")
    config = {**checkpoint["training"], **checkpoint["model_config"]}
    model = JointGateDestinationAdapterMoE(
        **gated.model_configuration(config),
        gate_adapter_width=gate_adapter_width,
        gate_adapter_dilation=gate_adapter_dilation,
        destination_adapter_width=destination_adapter_width,
        destination_adapter_dilation=destination_adapter_dilation,
        num_classes=len(natural_data.classes),
        num_intents=len(natural_data.intent_classes),
        skill_hierarchy=natural_data.manifest["skill_hierarchy"],
        policy_features=natural_data.features.shape[1],
        mean=natural_data.mean,
        std=natural_data.std,
    ).to(device)
    missing, unexpected = model.load_state_dict(base_model.state_dict(), strict=False)
    expected_missing = {
        name
        for name in model.state_dict()
        if name.startswith(
            (
                "gate_adapter_",
                "gate_horizon_fusion.",
                "destination_adapter_",
                "destination_horizon_fusion.",
                "gate_temperature",
                "gate_bias",
            )
        )
    }
    if set(missing) != expected_missing or unexpected:
        raise ValueError(f"Unexpected notebook-50 state mismatch: {missing}, {unexpected}")
    model.gate_horizon_fusion.load_state_dict(model.horizon_fusion.state_dict())
    model.destination_horizon_fusion.load_state_dict(model.horizon_fusion.state_dict())
    for projection in (model.gate_adapter_output, model.destination_adapter_output):
        nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)
    model.gate_temperature.fill_(1)
    model.gate_bias.zero_()
    del base_model
    return model, checkpoint


def _batch(data, ids, device):
    ids = np.asarray(ids, dtype=np.int64)
    return {
        "inputs": torch.from_numpy(data.history(ids).astype(np.float32)).to(device),
        # Notebook 52 stores categorical targets compactly as int16/int8.  PyTorch
        # advanced indexing requires int64, so promote labels at materialisation
        # rather than expanding the on-disk transition corpus.
        "skill_targets": torch.from_numpy(np.asarray(data.skill_targets[ids], dtype=np.int64)).to(
            device
        ),
        "transition_targets": torch.from_numpy(
            np.asarray(data.transition_targets[ids], dtype=np.int64)
        ).to(device),
    }


def validate_categorical_batch_dtypes(datasets):
    """Materialise one row from every training source and enforce index-safe dtypes."""
    result = {}
    for name, data in datasets.items():
        training_ids = np.asarray(data.indices["train"], dtype=np.int64)
        if not len(training_ids):
            raise ValueError(f"{name} has no training samples")
        batch = _batch(data, training_ids[:1], "cpu")
        result[name] = {
            target: str(batch[target].dtype) for target in ("skill_targets", "transition_targets")
        }
        if any(batch[target].dtype != torch.int64 for target in result[name]):
            raise TypeError(f"{name} categorical targets were not promoted to torch.int64")
    return result


def _equal_horizon(values, valid, horizon_weights):
    counts = valid.sum(0)
    weights = values.new_tensor(horizon_weights) * (counts > 0)
    per_horizon = (values * valid).sum(0) / counts.clamp_min(1)
    return (per_horizon * weights).sum() / weights.sum().clamp_min(1)


def _destination_loss(outputs, batch, config, mapping, class_weights, handedness_weights):
    values = baseline._smoothed_hierarchical_example_losses(
        outputs["destination_family_logits"],
        outputs["destination_direction_logits"],
        batch["skill_targets"],
        mapping,
        class_weights,
        handedness_weights,
        config["label_smoothing"],
        **hierarchical_loss_settings(config),
    )
    valid = (batch["skill_targets"] >= 0) & (batch["transition_targets"] == 1)
    return _equal_horizon(values, valid, config["destination_horizon_loss_weights"])


def _gate_loss(outputs, batch, config):
    valid = batch["transition_targets"] >= 0
    targets = batch["transition_targets"].clamp_min(0).float()
    values = nn.functional.binary_cross_entropy_with_logits(
        outputs["raw_transition_logits"].float(), targets, reduction="none"
    )
    positive_weights = values.new_tensor(config["gate_positive_weights"])
    values = values * torch.where(targets > 0, positive_weights[None], 1.0)
    return _equal_horizon(values, valid, [1.0] * len(HORIZONS))


def _mixture_loss(outputs, batch, config, mapping, class_weights, handedness_weights):
    values = baseline._smoothed_hierarchical_example_losses(
        outputs["family_logits"],
        outputs["direction_logits"],
        batch["skill_targets"],
        mapping,
        class_weights,
        handedness_weights,
        config["label_smoothing"],
        **hierarchical_loss_settings(config),
    )
    return _equal_horizon(values, batch["skill_targets"] >= 0, [1.0] * len(HORIZONS))


def _draw(ids, count, rng):
    ids = np.asarray(ids, dtype=np.int64)
    if not len(ids) or count <= 0:
        return np.empty(0, dtype=np.int64)
    return rng.choice(ids, size=count, replace=count > len(ids))


def _schedule(natural_ids, priority_ids, targeted_ids, config, rng, stage):
    if stage == "warmup":
        draws = [("targeted", rng.permutation(targeted_ids))]
    else:
        natural_count = len(natural_ids)
        natural_weight = config["natural_draw_weight"]
        draws = [
            ("natural", rng.permutation(natural_ids)),
            (
                "priority",
                _draw(
                    priority_ids,
                    round(natural_count * config["priority_draw_weight"] / natural_weight),
                    rng,
                ),
            ),
            (
                "targeted",
                _draw(
                    targeted_ids,
                    round(natural_count * config["targeted_draw_weight"] / natural_weight),
                    rng,
                ),
            ),
        ]
    tasks = []
    for source, ids in draws:
        tasks.extend(
            (source, ids[start : start + config["batch_size"]])
            for start in range(0, len(ids), config["batch_size"])
        )
    rng.shuffle(tasks)
    return tasks


def _selection(result, config, base_guards):
    conditioned = result["conditioned_skill_metrics"]
    transition = conditioned.loc[
        conditioned.condition.eq("transition"), "exact_skill_macro_f1"
    ].mean()
    persistent = conditioned.loc[
        conditioned.condition.eq("persistent"), "exact_skill_macro_f1"
    ].mean()
    rare = result["rare_macro_f1"]
    nll = result["skill_metrics"].nll.mean()
    score = config["selection_changed_weight"] * transition + (
        config["selection_rare_weight"] * rare
    )
    eligible = (
        persistent >= base_guards["persistent_f1"] - config["persistent_f1_max_drop"]
        and nll <= base_guards["overall_nll"] + config["overall_nll_max_increase"]
    )
    return {
        "score": float(score),
        "transition_f1": float(transition),
        "persistent_f1": float(persistent),
        "rare_f1": float(rare),
        "overall_nll": float(nll),
        "eligible": bool(eligible),
    }


def _average_precision(targets, probabilities):
    targets = np.asarray(targets, dtype=bool)
    if not targets.any():
        return float("nan")
    order = np.argsort(-np.asarray(probabilities), kind="stable")
    ranked = targets[order]
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float(precision[ranked].mean())


def _add_gate_auprc(result, data):
    probabilities = result["predictions"]["transition"]
    targets = data.transition_targets[result["ids"]]
    frame = result["transition_metrics"].copy()
    frame["auprc"] = [
        _average_precision(targets[targets[:, h] >= 0, h], probabilities[targets[:, h] >= 0, h])
        for h in range(len(HORIZONS))
    ]
    result["transition_metrics"] = frame
    return result


def fit_joint_adapters(
    natural_data,
    targeted_data,
    base_run,
    output,
    config=None,
    *,
    device=None,
    progress_callback=None,
):
    """Warm destination parameters, then jointly tune destination and transition adapters."""
    if not isinstance(targeted_data, DestinationTransitionWindowData):
        raise TypeError("Expected a destination-transition window corpus")
    config = {**default_finetuning_config(), **(config or {})}
    _validate_config(config)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)

    model, base_checkpoint = load_notebook50_with_identity_adapters(
        natural_data,
        base_run,
        device=device,
        **{
            name: config[name]
            for name in (
                "gate_adapter_width",
                "gate_adapter_dilation",
                "destination_adapter_width",
                "destination_adapter_dilation",
            )
        },
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable_names = set(_adapter_parameter_names(model))
    destination_names = set(_destination_parameter_names(model))
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in trainable_names)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    anchors = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        fused=device.type == "cuda",
    )
    mapping = hierarchy_mapping_tensors(natural_data.manifest["skill_hierarchy"], device)
    class_weights = baseline._class_weight_tensor(base_checkpoint["class_weighting"], device)
    handedness_weights = _handedness_weight_tensor(base_checkpoint["handedness_weighting"], device)
    precision = effective_precision(device, config["precision"])
    base_config = {
        **base_checkpoint["training"],
        "evaluation_precision": config["evaluation_precision"],
    }

    training = np.asarray(natural_data.indices["train"], dtype=np.int64)
    natural_ids = training
    if "source_corpus" in natural_data.samples.columns:
        natural_ids = training[
            natural_data.samples.iloc[training].source_corpus.eq("natural").to_numpy()
        ]
    priority_ids = training[(natural_data.transition_targets[training] == 1).any(axis=1)]
    targeted_ids = np.asarray(targeted_data.indices["train"], dtype=np.int64)
    if not len(natural_ids) or not len(priority_ids) or not len(targeted_ids):
        raise ValueError("Natural, transition-priority, and targeted pools must all be nonempty")

    def evaluate():
        result = baseline.evaluate_skill(
            model,
            natural_data,
            "validation",
            device,
            config["evaluation_batch_size"],
            base_config,
            base_checkpoint["class_weighting"],
            base_checkpoint["handedness_weighting"],
            base_checkpoint["transition_weighting"],
            collect=True,
        )
        return _add_gate_auprc(result, natural_data)

    initial = evaluate()
    base_guards = {
        "persistent_f1": float(
            initial["conditioned_skill_metrics"]
            .loc[lambda frame: frame.condition.eq("persistent"), "exact_skill_macro_f1"]
            .mean()
        ),
        "overall_nll": float(initial["skill_metrics"].nll.mean()),
    }
    initial_selection = _selection(initial, config, base_guards)
    best_score = initial_selection["score"]
    best_epoch = 0
    checkpoint = {
        "model_contract": MODEL_CONTRACT,
        "architecture": ARCHITECTURE,
        "model_state": model.state_dict(),
        "base_checkpoint": base_checkpoint,
        "training": config,
        "best_epoch": 0,
        "best_score": best_score,
    }
    torch.save(checkpoint, output / "best.pt")
    write_json(
        output / "run.json",
        {
            "model_contract": MODEL_CONTRACT,
            "architecture": ARCHITECTURE,
            "base_run": str(Path(base_run).expanduser().resolve()),
            "base_checkpoint_sha256": sha256(Path(base_run) / "best.pt"),
            "natural_data_manifest_sha256": sha256(natural_data.directory / "manifest.json"),
            "targeted_data_manifest_sha256": sha256(targeted_data.directory / "manifest.json"),
            "training": config,
            "base_training": base_config,
            "trainable_parameter_names": sorted(trainable_names),
            "trainable_parameters": sum(parameter.numel() for parameter in trainable),
            "frozen_parameters": sum(
                parameter.numel() for parameter in model.parameters() if not parameter.requires_grad
            ),
            "stream_ratio": "natural:priority:targeted = 2:1:1 by default",
            "test_policy": "sealed until final evaluation",
        },
    )
    history = [
        {
            "epoch": 0,
            "stage": "base",
            "train_destination_loss": np.nan,
            "train_gate_bce": np.nan,
            "train_mixture_loss": np.nan,
            "train_l2_sp": 0.0,
            "validation_selection_score": best_score,
            "validation_transition_macro_f1": initial_selection["transition_f1"],
            "validation_persistent_macro_f1": initial_selection["persistent_f1"],
            "validation_rare_macro_f1": initial_selection["rare_f1"],
            "validation_overall_nll": initial_selection["overall_nll"],
            "validation_gate_auprc": initial["transition_metrics"].auprc.mean(),
            "selection_eligible": True,
            "seconds": 0.0,
            "best_epoch": 0,
        }
    ]
    stale = 0
    total_epochs = config["warmup_epochs"] + config["joint_epochs"]
    for epoch in range(1, total_epochs + 1):
        started = time.perf_counter()
        stage = "warmup" if epoch <= config["warmup_epochs"] else "joint"
        active_names = destination_names if stage == "warmup" else trainable_names
        model.train()
        sums = {"destination": 0.0, "gate": 0.0, "mixture": 0.0, "l2_sp": 0.0}
        batches = 0
        for source, ids in _schedule(natural_ids, priority_ids, targeted_ids, config, rng, stage):
            data = targeted_data if source == "targeted" else natural_data
            batch = _batch(data, ids, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, precision):
                outputs = model(batch["inputs"])
                destination = _destination_loss(
                    outputs,
                    batch,
                    {**base_config, **config},
                    mapping,
                    class_weights,
                    handedness_weights,
                )
                gate = _gate_loss(outputs, batch, config)
                mixture = (
                    _mixture_loss(
                        outputs,
                        batch,
                        {**base_config, **config},
                        mapping,
                        class_weights,
                        handedness_weights,
                    )
                    if source != "targeted" and stage == "joint"
                    else destination.new_zeros(())
                )
                l2_sp = sum(
                    (parameter.float() - anchors[name].float()).square().sum()
                    for name, parameter in model.named_parameters()
                    if name in active_names
                ) / sum(
                    parameter.numel()
                    for name, parameter in model.named_parameters()
                    if name in active_names
                )
                gate_weight = (
                    config["targeted_gate_loss_weight"]
                    if source == "targeted"
                    else config["natural_gate_loss_weight"]
                )
                total = config["destination_loss_weight"] * destination
                if stage == "joint":
                    total = total + gate_weight * gate + config["mixture_loss_weight"] * mixture
                total = total + config["l2_sp_weight"] * l2_sp
            if not torch.isfinite(total):
                raise ValueError("Nonfinite joint-adapter fine-tuning loss")
            total.backward()
            nn.utils.clip_grad_norm_(trainable, config["gradient_clip"])
            optimizer.step()
            for name, value in (
                ("destination", destination),
                ("gate", gate),
                ("mixture", mixture),
                ("l2_sp", l2_sp),
            ):
                sums[name] += float(value.detach().cpu())
            batches += 1

        evaluated = epoch % config["evaluation_interval"] == 0 or epoch == total_epochs
        selection = {name: np.nan for name in initial_selection}
        gate_auprc = np.nan
        if evaluated:
            validation = evaluate()
            selection = _selection(validation, config, base_guards)
            gate_auprc = float(validation["transition_metrics"].auprc.mean())
            improved = (
                selection["eligible"]
                and selection["score"] > best_score + config["selection_min_delta"]
            )
            if improved:
                best_score, best_epoch, stale = selection["score"], epoch, 0
                torch.save(
                    {
                        **checkpoint,
                        "model_state": model.state_dict(),
                        "best_epoch": best_epoch,
                        "best_score": best_score,
                    },
                    output / "best.pt",
                )
            elif stage == "joint":
                stale += 1
        row = {
            "epoch": epoch,
            "stage": stage,
            "train_destination_loss": sums["destination"] / batches,
            "train_gate_bce": sums["gate"] / batches,
            "train_mixture_loss": sums["mixture"] / batches,
            "train_l2_sp": sums["l2_sp"] / batches,
            "validation_selection_score": selection["score"],
            "validation_transition_macro_f1": selection["transition_f1"],
            "validation_persistent_macro_f1": selection["persistent_f1"],
            "validation_rare_macro_f1": selection["rare_f1"],
            "validation_overall_nll": selection["overall_nll"],
            "validation_gate_auprc": gate_auprc,
            "selection_eligible": selection["eligible"],
            "seconds": time.perf_counter() - started,
            "best_epoch": best_epoch,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        if progress_callback:
            progress_callback(row)
        joint_epoch = epoch - config["warmup_epochs"]
        if (
            stage == "joint"
            and joint_epoch >= config["early_stopping_min_joint_epochs"]
            and stale >= config["early_stopping_patience"]
        ):
            break
    write_json(
        output / "training_status.json",
        {
            "status": "completed",
            "epoch": history[-1]["epoch"],
            "best_epoch": best_epoch,
            "best_validation_selection_score": best_score,
            "calibrated": False,
            "test_accessed": False,
        },
    )
    return pd.DataFrame(history)


def _build_model_from_run(natural_data, run, device):
    metadata = read_json(run / "run.json")
    if metadata.get("model_contract") != MODEL_CONTRACT:
        raise ValueError("Expected a notebook-54 joint-adapter run")
    if metadata.get("natural_data_manifest_sha256") != sha256(
        natural_data.directory / "manifest.json"
    ):
        raise ValueError("Natural dataset differs from the fine-tuning run")
    saved = torch.load(run / "best.pt", map_location=device, weights_only=False)
    config = saved["training"]
    model, _ = load_notebook50_with_identity_adapters(
        natural_data,
        metadata["base_run"],
        device=device,
        **{
            name: config[name]
            for name in (
                "gate_adapter_width",
                "gate_adapter_dilation",
                "destination_adapter_width",
                "destination_adapter_dilation",
            )
        },
    )
    model.load_state_dict(saved["model_state"])
    return model, saved


def calibrate_gate(natural_data, run, device="cpu"):
    """Fit one temperature and bias per horizon on validation only."""
    run = Path(run).expanduser().resolve()
    device = torch.device(device)
    model, saved = _build_model_from_run(natural_data, run, device)
    config = saved["training"]
    ids = np.asarray(natural_data.indices["validation"], dtype=np.int64)
    if len(ids) > config["calibration_max_windows"]:
        rng = np.random.default_rng(config["seed"] + 54)
        ids = np.sort(rng.choice(ids, config["calibration_max_windows"], replace=False))
    logits = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(ids), config["evaluation_batch_size"]):
            batch_ids = ids[start : start + config["evaluation_batch_size"]]
            inputs = torch.from_numpy(natural_data.history(batch_ids).astype(np.float32)).to(device)
            logits.append(model(inputs)["raw_transition_logits"].float().cpu())
    raw = torch.cat(logits).to(device)
    targets = torch.from_numpy(np.asarray(natural_data.transition_targets[ids], dtype=np.int64)).to(
        device
    )
    log_temperature = torch.zeros(len(HORIZONS), device=device, requires_grad=True)
    bias = torch.zeros(len(HORIZONS), device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        (log_temperature, bias),
        max_iter=config["calibration_max_iterations"],
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        calibrated = raw / log_temperature.exp()[None] + bias[None]
        valid = targets >= 0
        loss = nn.functional.binary_cross_entropy_with_logits(
            calibrated[valid], targets[valid].float()
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    model.gate_temperature.copy_(log_temperature.detach().exp())
    model.gate_bias.copy_(bias.detach())
    calibrated = {**saved, "model_state": model.state_dict()}
    torch.save(calibrated, run / "calibrated.pt")
    calibration = {
        "split": "validation",
        "windows": len(ids),
        "temperature": model.gate_temperature.detach().cpu().tolist(),
        "bias": model.gate_bias.detach().cpu().tolist(),
    }
    write_json(run / "gate_calibration.json", calibration)
    status = read_json(run / "training_status.json")
    status["calibrated"] = True
    write_json(run / "training_status.json", status)
    return calibration


def load_finetuned_model(natural_data, run, device="cpu", require_calibrated=True):
    run = Path(run).expanduser().resolve()
    model, saved = _build_model_from_run(natural_data, run, torch.device(device))
    calibrated_path = run / "calibrated.pt"
    if require_calibrated and not calibrated_path.is_file():
        raise ValueError("Calibrate the selected gate on validation before final evaluation")
    if calibrated_path.is_file():
        saved = torch.load(calibrated_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model_state"])
    return model.eval(), saved


def evaluate_joint_adapters(natural_data, run, device="cpu", overwrite=False):
    """Evaluate the calibrated selected checkpoint, opening test only at this stage."""
    run = Path(run).expanduser().resolve()
    names = ("skill_metrics", "transition_metrics", "conditioned_skill", "per_class")
    paths = {name: run / f"final_{name}.csv" for name in names}
    if not overwrite and all(path.is_file() for path in paths.values()):
        return {name: pd.read_csv(path) for name, path in paths.items()}
    model, saved = load_finetuned_model(natural_data, run, device, require_calibrated=True)
    base_checkpoint = saved["base_checkpoint"]
    config = {
        **base_checkpoint["training"],
        "evaluation_precision": saved["training"]["evaluation_precision"],
    }
    rows = {name: [] for name in names}
    for split in ("validation", "test"):
        result = baseline.evaluate_skill(
            model,
            natural_data,
            split,
            torch.device(device),
            saved["training"]["evaluation_batch_size"],
            config,
            base_checkpoint["class_weighting"],
            base_checkpoint["handedness_weighting"],
            base_checkpoint["transition_weighting"],
            collect=True,
        )
        result = _add_gate_auprc(result, natural_data)
        for key, source in (
            ("skill_metrics", "skill_metrics"),
            ("transition_metrics", "transition_metrics"),
            ("conditioned_skill", "conditioned_skill_metrics"),
            ("per_class", "skill_per_class"),
        ):
            rows[key].append(result[source].copy())
    results = {key: pd.concat(frames, ignore_index=True) for key, frames in rows.items()}
    for key, frame in results.items():
        frame.to_csv(paths[key], index=False)
    status = read_json(run / "training_status.json")
    status["test_accessed"] = True
    write_json(run / "training_status.json", status)
    return results
