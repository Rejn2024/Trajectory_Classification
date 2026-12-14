"""Destination-specific temporal adapter and conservative fine-tuning pipeline."""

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

MODEL_CONTRACT = "gate-and-destination-adapter-transition-gated-skill-moe-v1"
ARCHITECTURE = "notebook51_gate_adapter_plus_destination_temporal_adapter"


class DestinationAdapterTransitionGatedSkillMoE(
    gated.GateAdapterHorizonConditionedTransitionGatedSkillMoE
):
    """Notebook-51 model with an additional destination-only temporal adapter."""

    def __init__(
        self,
        *,
        destination_adapter_width=64,
        destination_adapter_dilation=8,
        width=128,
        tcn_kernel_size=3,
        skill_dropout=0.35,
        **options,
    ):
        for name, value in (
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
        self.destination_adapter_width = destination_adapter_width
        self.destination_adapter_dilation = destination_adapter_dilation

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

        destination_features = self.destination_adapter_input(shared_frames)
        destination_delta = self.destination_adapter_output(
            self.destination_adapter_temporal(destination_features)[:, -1]
        )
        # This residual form is exactly identity-preserving when the adapter output
        # projection is zero-initialised, so epoch zero reproduces notebook 51.
        destination_shared = shared + self.destination_adapter_norm(destination_delta)
        destination_repeated = destination_shared[:, None, :].expand(-1, len(HORIZONS), -1)
        destination_conditioned = self.destination_horizon_fusion(
            torch.cat((destination_repeated, horizon), -1)
        )
        destination_family_logits = self.destination_family_head(destination_conditioned)
        destination_direction_logits = self.destination_direction_head(
            destination_conditioned
        ).reshape(batch_size, len(HORIZONS), self.num_pairs, 2)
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
        gate_delta = self.gate_adapter_output(self.gate_adapter_temporal(gate_features)[:, -1])
        gate_shared = self.gate_adapter_norm(shared + gate_delta)
        gate_repeated = gate_shared[:, None, :].expand(-1, len(HORIZONS), -1)
        gate_conditioned = self.gate_horizon_fusion(torch.cat((gate_repeated, horizon), -1))
        transition_logits = self.transition_gate(gate_conditioned).squeeze(-1)
        skill_log_probs = gated.transition_gated_skill_log_probs(
            current_skill_log_probs, destination_skill_log_probs, transition_logits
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


def default_finetuning_config():
    return {
        "seed": 42,
        "destination_adapter_width": 64,
        "destination_adapter_dilation": 8,
        "warmup_epochs": 8,
        "mixed_epochs": 24,
        "batch_size": 360,
        "evaluation_batch_size": 1800,
        "evaluation_interval": 1,
        "learning_rate": 1e-4,
        "weight_decay": 0.02,
        "l2_sp_weight": 1e-4,
        "gradient_clip": 1.0,
        "destination_horizon_loss_weights": [1.0, 1.0, 1.0],
        "targeted_draw_weight": 1.0,
        "natural_transition_draw_weight": 1.0,
        "selection_changed_weight": 0.75,
        "selection_rare_weight": 0.25,
        "precision": "bf16",
        "evaluation_precision": "bf16",
        "early_stopping_patience": 8,
        "early_stopping_min_mixed_epochs": 6,
        "cpu_threads": 4,
    }


def _validate_config(config):
    if config["warmup_epochs"] < 0 or config["mixed_epochs"] < 1:
        raise ValueError("Use nonnegative warm-up and at least one mixed epoch")
    if config["batch_size"] < 1 or config["evaluation_batch_size"] < 1:
        raise ValueError("Batch sizes must be positive")
    weights = np.asarray(config["destination_horizon_loss_weights"], dtype=float)
    if weights.shape != (len(HORIZONS),) or (weights < 0).any() or not weights.sum() > 0:
        raise ValueError("Destination loss needs three nonnegative, nonzero horizon weights")
    if config["targeted_draw_weight"] <= 0 or config["natural_transition_draw_weight"] < 0:
        raise ValueError("Targeted weight must be positive and natural weight nonnegative")
    if not math.isclose(
        config["selection_changed_weight"] + config["selection_rare_weight"],
        1.0,
        abs_tol=1e-8,
    ):
        raise ValueError("Validation selection weights must sum to one")


def _destination_parameter_names(model):
    prefixes = (
        "destination_adapter_",
        "destination_horizon_fusion.",
        "destination_family_head.",
        "destination_direction_head.",
    )
    return [name for name, _ in model.named_parameters() if name.startswith(prefixes)]


def load_base_with_destination_adapter(
    natural_data,
    base_run,
    *,
    device="cpu",
    destination_adapter_width=64,
    destination_adapter_dilation=8,
):
    """Load notebook 51 and add an initially function-preserving destination adapter."""
    base_model, checkpoint = gated.load_selected_model(natural_data, base_run, device)
    if checkpoint["training"].get("architecture") != gated.GATE_ADAPTER_ARCHITECTURE:
        raise ValueError("Destination fine-tuning requires a notebook-51 gate-adapter run")
    config = {**checkpoint["training"], **checkpoint["model_config"]}
    model = DestinationAdapterTransitionGatedSkillMoE(
        **gated.model_configuration(config),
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
        if name.startswith(("destination_adapter_", "destination_horizon_fusion."))
    }
    if set(missing) != expected_missing or unexpected:
        raise ValueError(f"Unexpected notebook-51 state mismatch: {missing}, {unexpected}")
    model.destination_horizon_fusion.load_state_dict(model.horizon_fusion.state_dict())
    nn.init.zeros_(model.destination_adapter_output.weight)
    nn.init.zeros_(model.destination_adapter_output.bias)
    del base_model
    return model, checkpoint


def _batch(data, ids, device):
    ids = np.asarray(ids, dtype=np.int64)
    return {
        "inputs": torch.from_numpy(data.history(ids).astype(np.float32)).to(device),
        "skill_targets": torch.from_numpy(data.skill_targets[ids]).to(device),
        "transition_targets": torch.from_numpy(data.transition_targets[ids]).to(device),
    }


def _destination_loss(outputs, batch, config, mapping, class_weights, handedness_weights):
    settings = hierarchical_loss_settings(config)
    values = baseline._smoothed_hierarchical_example_losses(
        outputs["destination_family_logits"],
        outputs["destination_direction_logits"],
        batch["skill_targets"],
        mapping,
        class_weights,
        handedness_weights,
        config["label_smoothing"],
        **settings,
    )
    valid = (batch["skill_targets"] >= 0) & (batch["transition_targets"] == 1)
    counts = valid.sum(0)
    horizon_weights = values.new_tensor(config["destination_horizon_loss_weights"])
    active = horizon_weights * (counts > 0)
    per_horizon = (values * valid).sum(0) / counts.clamp_min(1)
    return (per_horizon * active).sum() / active.sum().clamp_min(1)


def _mixed_schedule(targeted, natural_ids, config, rng, stage):
    targeted_ids = rng.permutation(targeted.indices["train"])
    tasks = [
        ("targeted", ids)
        for ids in np.array_split(
            targeted_ids, max(1, math.ceil(len(targeted_ids) / config["batch_size"]))
        )
        if len(ids)
    ]
    if stage == "mixed" and config["natural_transition_draw_weight"] > 0:
        requested = round(
            len(targeted_ids)
            * config["natural_transition_draw_weight"]
            / config["targeted_draw_weight"]
        )
        if requested:
            replace = requested > len(natural_ids)
            selected = rng.choice(natural_ids, size=requested, replace=replace)
            tasks.extend(
                ("natural", ids)
                for ids in np.array_split(
                    selected, max(1, math.ceil(len(selected) / config["batch_size"]))
                )
                if len(ids)
            )
    rng.shuffle(tasks)
    return tasks


def _validation_score(result, config):
    conditioned = result["conditioned_skill_metrics"]
    changed = conditioned.loc[
        conditioned.condition.eq("transition"), "exact_skill_macro_f1"
    ].dropna()
    changed_f1 = float(changed.mean()) if len(changed) else 0.0
    rare_f1 = float(result["rare_macro_f1"])
    score = (
        config["selection_changed_weight"] * changed_f1 + config["selection_rare_weight"] * rare_f1
    )
    return score, changed_f1, rare_f1


def fit_destination_expert(
    natural_data,
    targeted_data,
    base_run,
    output,
    config=None,
    *,
    device=None,
    progress_callback=None,
):
    """Warm up on targeted windows, then mix natural transition training windows."""
    if not isinstance(targeted_data, DestinationTransitionWindowData):
        raise TypeError("Expected a destination-transition window corpus")
    if targeted_data.classes != natural_data.classes:
        raise ValueError("Targeted and natural skill catalogues differ")
    supplied = config or {}
    config = {**default_finetuning_config(), **supplied}
    _validate_config(config)
    output = Path(output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty destination fine-tuning run directory")
    output.mkdir(parents=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    rng = np.random.default_rng(config["seed"])

    model, base_checkpoint = load_base_with_destination_adapter(
        natural_data,
        base_run,
        device=device,
        destination_adapter_width=config["destination_adapter_width"],
        destination_adapter_dilation=config["destination_adapter_dilation"],
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable_names = set(_destination_parameter_names(model))
    for name, parameter in model.named_parameters():
        if name in trainable_names:
            parameter.requires_grad_(True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("No destination parameters were selected")
    anchors = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        fused=bool(device.type == "cuda"),
    )
    mapping = hierarchy_mapping_tensors(natural_data.manifest["skill_hierarchy"], device)
    class_weights = baseline._class_weight_tensor(base_checkpoint["class_weighting"], device)
    handedness_weights = _handedness_weight_tensor(base_checkpoint["handedness_weighting"], device)
    precision = effective_precision(device, config["precision"])
    natural_train = np.asarray(natural_data.indices["train"], dtype=np.int64)
    if "source_corpus" in natural_data.samples.columns:
        natural_train = natural_train[
            natural_data.samples.iloc[natural_train].source_corpus.eq("natural").to_numpy()
        ]
    natural_train = natural_train[(natural_data.transition_targets[natural_train] == 1).any(axis=1)]
    if not len(natural_train):
        raise ValueError("Natural training data contains no transition endpoints")

    base_config = dict(base_checkpoint["training"])
    base_config["evaluation_precision"] = config["evaluation_precision"]
    run = {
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
        "selection": "natural validation transition macro-F1 plus rare-skill macro-F1",
        "test_policy": "sealed until evaluate_destination_finetune",
    }
    write_json(output / "run.json", run)

    def evaluate():
        return baseline.evaluate_skill(
            model,
            natural_data,
            "validation",
            device,
            config["evaluation_batch_size"],
            base_config,
            base_checkpoint["class_weighting"],
            base_checkpoint["handedness_weighting"],
            base_checkpoint["transition_weighting"],
        )

    initial = evaluate()
    best_score, initial_changed, initial_rare = _validation_score(initial, config)
    best_epoch = 0
    best_payload = {
        "model_contract": MODEL_CONTRACT,
        "model_state": model.state_dict(),
        "base_checkpoint": base_checkpoint,
        "training": config,
        "best_epoch": 0,
        "best_score": best_score,
    }
    torch.save(best_payload, output / "best.pt")
    history = [
        {
            "epoch": 0,
            "stage": "base",
            "train_destination_loss": np.nan,
            "train_l2_sp": 0.0,
            "validation_selection_score": best_score,
            "validation_changed_macro_f1": initial_changed,
            "validation_rare_macro_f1": initial_rare,
            "seconds": 0.0,
            "best_epoch": 0,
        }
    ]
    stale = 0
    total_epochs = config["warmup_epochs"] + config["mixed_epochs"]
    for epoch in range(1, total_epochs + 1):
        started = time.perf_counter()
        stage = "warmup" if epoch <= config["warmup_epochs"] else "mixed"
        model.train()
        loss_sum = l2_sum = 0.0
        batches = 0
        for source, ids in _mixed_schedule(targeted_data, natural_train, config, rng, stage):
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
                anchor_loss = sum(
                    (parameter.float() - anchors[name].float()).square().sum()
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                ) / sum(parameter.numel() for parameter in trainable)
                total = destination + config["l2_sp_weight"] * anchor_loss
            if not torch.isfinite(total):
                raise ValueError("Nonfinite destination fine-tuning loss")
            total.backward()
            nn.utils.clip_grad_norm_(trainable, config["gradient_clip"])
            optimizer.step()
            loss_sum += float(destination.detach().cpu())
            l2_sum += float(anchor_loss.detach().cpu())
            batches += 1
        evaluated = epoch % config["evaluation_interval"] == 0 or epoch == total_epochs
        score = changed_f1 = rare_f1 = np.nan
        if evaluated:
            validation = evaluate()
            score, changed_f1, rare_f1 = _validation_score(validation, config)
            if score > best_score + 1e-4:
                best_score, best_epoch, stale = score, epoch, 0
                torch.save(
                    {
                        "model_contract": MODEL_CONTRACT,
                        "model_state": model.state_dict(),
                        "base_checkpoint": base_checkpoint,
                        "training": config,
                        "best_epoch": best_epoch,
                        "best_score": best_score,
                    },
                    output / "best.pt",
                )
            elif stage == "mixed":
                stale += 1
        row = {
            "epoch": epoch,
            "stage": stage,
            "train_destination_loss": loss_sum / batches,
            "train_l2_sp": l2_sum / batches,
            "validation_selection_score": score,
            "validation_changed_macro_f1": changed_f1,
            "validation_rare_macro_f1": rare_f1,
            "seconds": time.perf_counter() - started,
            "best_epoch": best_epoch,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        if progress_callback:
            progress_callback(row)
        mixed_epoch = epoch - config["warmup_epochs"]
        if (
            stage == "mixed"
            and mixed_epoch >= config["early_stopping_min_mixed_epochs"]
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
            "test_accessed": False,
        },
    )
    return pd.DataFrame(history)


def load_finetuned_model(natural_data, run, device="cpu"):
    run = Path(run).expanduser().resolve()
    metadata = read_json(run / "run.json")
    if metadata.get("model_contract") != MODEL_CONTRACT:
        raise ValueError("Expected a destination-adapter fine-tuning run")
    if metadata.get("natural_data_manifest_sha256") != sha256(
        natural_data.directory / "manifest.json"
    ):
        raise ValueError("Natural dataset differs from the fine-tuning run")
    saved = torch.load(run / "best.pt", map_location=device, weights_only=False)
    config = saved["training"]
    model, _ = load_base_with_destination_adapter(
        natural_data,
        metadata["base_run"],
        device=device,
        destination_adapter_width=config["destination_adapter_width"],
        destination_adapter_dilation=config["destination_adapter_dilation"],
    )
    model.load_state_dict(saved["model_state"])
    return model.eval(), saved


def evaluate_destination_finetune(natural_data, run, device="cpu", overwrite=False):
    """Evaluate natural validation and open the sealed natural test exactly here."""
    run = Path(run).expanduser().resolve()
    outputs = {
        name: run / f"final_{name}.csv"
        for name in ("skill_metrics", "transition_metrics", "conditioned_skill", "per_class")
    }
    if not overwrite and all(path.is_file() for path in outputs.values()):
        return {name: pd.read_csv(path) for name, path in outputs.items()}
    model, saved = load_finetuned_model(natural_data, run, device)
    base_checkpoint = saved["base_checkpoint"]
    config = dict(base_checkpoint["training"])
    config["evaluation_precision"] = saved["training"]["evaluation_precision"]
    rows = {name: [] for name in outputs}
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
        )
        for key, source in (
            ("skill_metrics", "skill_metrics"),
            ("transition_metrics", "transition_metrics"),
            ("conditioned_skill", "conditioned_skill_metrics"),
            ("per_class", "skill_per_class"),
        ):
            frame = result[source].copy()
            rows[key].append(frame)
    result = {key: pd.concat(frames, ignore_index=True) for key, frames in rows.items()}
    for key, frame in result.items():
        frame.to_csv(outputs[key], index=False)
    status = read_json(run / "training_status.json")
    status["test_accessed"] = True
    write_json(run / "training_status.json", status)
    return result
