"""Lightweight Universal-Transformer temporal element for the transition expert.

The existing transition-gated mixture model uses a shared causal TCN before its
current-skill, gate, and destination heads.  This module keeps that shared
backbone intact for a controlled ablation, then adds a small branch-specific
temporal residual to the destination (transition) expert.  The branch-specific
element has two ordinary encoder layers, two weight-tied Universal Transformer
layers, and two ordinary decoder layers.
"""

from __future__ import annotations

import torch
from torch import nn

from . import transition_gated_skill_forecasting_gnn as gated
from .joint_forecasting import HORIZONS


MODEL_CONTRACT = (
    "skill-only-transition-gated-moe-hgt-v3-absolute-bearing-"
    "universal-transition-expert-v1"
)
ARCHITECTURE = "hgt_v3_absolute_bearing_skill_universal_transition_expert"
GATE_ARCHITECTURE = "hgt_v3_absolute_bearing_skill_universal_gate_transformer"
GATE_MODEL_CONTRACT = (
    "skill-only-transition-gated-moe-hgt-v3-absolute-bearing-"
    "universal-gate-transformer-v1"
)


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class UniversalLoopLayer(nn.Module):
    """One Universal Transformer layer with shared weights across its recurrences."""

    def __init__(self, width, heads, feedforward_width, dropout, loop_steps):
        super().__init__()
        _positive_int("width", width)
        _positive_int("heads", heads)
        _positive_int("feedforward_width", feedforward_width)
        _positive_int("loop_steps", loop_steps)
        self.block = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=feedforward_width,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.step_embedding = nn.Parameter(torch.zeros(loop_steps, width))
        nn.init.normal_(self.step_embedding, std=0.02)
        self.loop_steps = loop_steps

    def forward(self, values):
        for step in range(self.loop_steps):
            # The block parameters are deliberately reused at every step.  The
            # step embedding lets one shared block specialise its computation
            # without turning the recurrence into an untied six-layer stack.
            values = self.block(values + self.step_embedding[step])
        return values


class LightweightUniversalTemporal(nn.Module):
    """Encoder -> Universal loop -> decoder temporal element.

    ``encoder_layers`` and ``decoder_layers`` are unlooped.  ``looped_layers``
    counts separate weight-tied Universal blocks; each block is recurrently
    applied ``loop_steps`` times.  The decoder receives learned horizon queries
    (the +1/+2/+5 second embeddings from the parent model) and can therefore
    return one destination representation per forecast horizon.
    """

    def __init__(
        self,
        input_width=128,
        width=64,
        heads=4,
        feedforward_multiplier=2,
        dropout=0.1,
        encoder_layers=2,
        looped_layers=2,
        loop_steps=2,
        decoder_layers=2,
        max_history=20,
        query_count=len(HORIZONS),
    ):
        super().__init__()
        for name, value in (
            ("input_width", input_width),
            ("width", width),
            ("heads", heads),
            ("encoder_layers", encoder_layers),
            ("looped_layers", looped_layers),
            ("loop_steps", loop_steps),
            ("decoder_layers", decoder_layers),
            ("max_history", max_history),
            ("query_count", query_count),
        ):
            _positive_int(name, value)
        if encoder_layers != 2 or looped_layers != 2 or decoder_layers != 2:
            raise ValueError("The transition expert requires a 2-2-2 transformer layout")
        if width % heads:
            raise ValueError("Transformer width must be divisible by the number of heads")
        feedforward_width = width * _positive_int(
            "feedforward_multiplier", feedforward_multiplier
        )
        self.input_projection = nn.Sequential(
            nn.Linear(input_width, width),
            nn.LayerNorm(width),
        )
        self.history_position = nn.Parameter(torch.zeros(1, max_history, width))
        nn.init.normal_(self.history_position, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=feedforward_width,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=encoder_layers)
        self.looped_layers = nn.ModuleList(
            [
                UniversalLoopLayer(
                    width,
                    heads,
                    feedforward_width,
                    dropout,
                    loop_steps,
                )
                for _ in range(looped_layers)
            ]
        )
        self.query_projection = nn.Sequential(
            nn.Linear(input_width, width),
            nn.LayerNorm(width),
        )
        self.query_position = nn.Parameter(torch.zeros(1, query_count, width))
        nn.init.normal_(self.query_position, std=0.02)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=feedforward_width,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=decoder_layers)
        self.output_norm = nn.LayerNorm(width)
        self.input_width = input_width
        self.width = width
        self.heads = heads
        self.feedforward_multiplier = feedforward_multiplier
        self.encoder_layers = encoder_layers
        self.looped_layers_count = looped_layers
        self.loop_steps = loop_steps
        self.decoder_layers = decoder_layers
        self.max_history = max_history
        self.query_count = query_count

    def forward(self, history, horizon_queries):
        if history.ndim != 3 or history.shape[-1] != self.input_width:
            raise ValueError(
                f"Expected history with shape (batch, time, {self.input_width})"
            )
        if history.shape[1] > self.max_history:
            raise ValueError("History is longer than the configured positional table")
        if horizon_queries.ndim != 3 or horizon_queries.shape[-1] != self.input_width:
            raise ValueError(
                f"Expected horizon queries with shape (batch, horizon, {self.input_width})"
            )
        if horizon_queries.shape[1] != self.query_count:
            raise ValueError("Horizon query count does not match the configured decoder")

        memory = self.input_projection(history)
        memory = memory + self.history_position[:, : history.shape[1]]
        memory = self.encoder(memory)
        for layer in self.looped_layers:
            memory = layer(memory)
        queries = self.query_projection(horizon_queries) + self.query_position
        decoded = self.decoder(queries, memory)
        return self.output_norm(decoded)


class UniversalTransitionExpertMoE(gated.HorizonConditionedTransitionGatedSkillMoE):
    """Transition-gated mixture with a branch-specific Universal Transformer.

    The parent model's shared TCN remains frozen for the current-skill and gate
    paths.  The destination branch reads the pre-TCN graph frame embeddings,
    so its new temporal signal is attention-based rather than another TCN
    block.  A zero-initialised residual preserves the selected baseline at
    epoch zero while the transformer learns a destination-specific correction.
    """

    def __init__(
        self,
        *,
        universal_width=64,
        universal_heads=4,
        universal_feedforward_multiplier=2,
        universal_dropout=0.1,
        universal_loop_steps=2,
        width=128,
        **options,
    ):
        super().__init__(width=width, **options)
        self.destination_expert_temporal = LightweightUniversalTemporal(
            input_width=width,
            width=universal_width,
            heads=universal_heads,
            feedforward_multiplier=universal_feedforward_multiplier,
            dropout=universal_dropout,
            encoder_layers=2,
            looped_layers=2,
            loop_steps=universal_loop_steps,
            decoder_layers=2,
            max_history=20,
            query_count=len(HORIZONS),
        )
        self.destination_expert_output = nn.Linear(universal_width, width)
        self.destination_expert_norm = nn.LayerNorm(width)
        # Zero output makes the new branch an identity residual at epoch zero:
        # the loaded checkpoint and the new model start with the same forecast.
        nn.init.zeros_(self.destination_expert_output.weight)
        nn.init.zeros_(self.destination_expert_output.bias)
        self.universal_width = universal_width
        self.universal_heads = universal_heads
        self.universal_feedforward_multiplier = universal_feedforward_multiplier
        self.universal_dropout = universal_dropout
        self.universal_loop_steps = universal_loop_steps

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

        # The transition branch intentionally bypasses the shared TCN.  The
        # shared TCN still serves the frozen current/gate path, while the
        # destination expert gets its temporal signal from this transformer.
        destination_residual = self.destination_expert_temporal(frames, horizon)
        destination_delta = self.destination_expert_output(destination_residual)
        destination_shared = shared[:, None, :] + self.destination_expert_norm(
            destination_delta
        )
        destination_conditioned = self.horizon_fusion(
            torch.cat((destination_shared, horizon), -1)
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
        transition_logits = self.transition_gate(conditioned).squeeze(-1)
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
            "current_skill_log_probs": current_skill_log_probs,
            "current_family_logits": current_family_logits,
            "current_direction_logits": current_direction_logits,
            "destination_skill_log_probs": destination_skill_log_probs,
            "destination_family_logits": destination_family_logits,
            "destination_direction_logits": destination_direction_logits,
        }


class UniversalGateTransitionGatedSkillMoE(
    gated.HorizonConditionedTransitionGatedSkillMoE
):
    """Use the Universal Transformer only for the transition gate.

    The current-skill estimator and destination expert retain the parent
    model's single shared causal TCN path.  The gate reads pre-TCN graph frame
    embeddings through its own lightweight Universal Transformer residual.
    """

    def __init__(
        self,
        *,
        universal_width=64,
        universal_heads=4,
        universal_feedforward_multiplier=2,
        universal_dropout=0.1,
        universal_loop_steps=2,
        width=128,
        **options,
    ):
        super().__init__(width=width, **options)
        self.gate_expert_temporal = LightweightUniversalTemporal(
            input_width=width,
            width=universal_width,
            heads=universal_heads,
            feedforward_multiplier=universal_feedforward_multiplier,
            dropout=universal_dropout,
            encoder_layers=2,
            looped_layers=2,
            loop_steps=universal_loop_steps,
            decoder_layers=2,
            max_history=20,
            query_count=len(HORIZONS),
        )
        self.gate_expert_output = nn.Linear(universal_width, width)
        self.gate_expert_norm = nn.LayerNorm(width)
        nn.init.zeros_(self.gate_expert_output.weight)
        nn.init.zeros_(self.gate_expert_output.bias)
        self.universal_width = universal_width
        self.universal_heads = universal_heads
        self.universal_feedforward_multiplier = universal_feedforward_multiplier
        self.universal_dropout = universal_dropout
        self.universal_loop_steps = universal_loop_steps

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

        # Current-skill and destination distributions stay on the single
        # shared-TCN backbone.  Only the gate receives the transformer path.
        destination_family_logits = self.destination_family_head(conditioned)
        destination_direction_logits = self.destination_direction_head(
            conditioned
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

        gate_residual = self.gate_expert_temporal(frames, horizon)
        gate_delta = self.gate_expert_output(gate_residual)
        gate_shared = shared[:, None, :] + self.gate_expert_norm(gate_delta)
        gate_conditioned = self.horizon_fusion(
            torch.cat((gate_shared, horizon), -1)
        )
        transition_logits = self.transition_gate(gate_conditioned).squeeze(-1)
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
            "current_skill_log_probs": current_skill_log_probs,
            "current_family_logits": current_family_logits,
            "current_direction_logits": current_direction_logits,
            "destination_skill_log_probs": destination_skill_log_probs,
            "destination_family_logits": destination_family_logits,
            "destination_direction_logits": destination_direction_logits,
        }


def load_from_base(
    natural_data,
    base_run,
    *,
    device="cpu",
    universal_width=64,
    universal_heads=4,
    universal_feedforward_multiplier=2,
    universal_dropout=0.1,
    universal_loop_steps=2,
):
    """Load a selected notebook-50 checkpoint with an identity transformer residual."""
    base_model, checkpoint = gated.load_selected_model(natural_data, base_run, device)
    if checkpoint["training"].get("architecture") != gated.ARCHITECTURE:
        raise ValueError("The Universal transition expert requires a notebook-50 base run")
    config = {**checkpoint["training"], **checkpoint["model_config"]}
    model = UniversalTransitionExpertMoE(
        **gated.model_configuration(config),
        universal_width=universal_width,
        universal_heads=universal_heads,
        universal_feedforward_multiplier=universal_feedforward_multiplier,
        universal_dropout=universal_dropout,
        universal_loop_steps=universal_loop_steps,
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
                "destination_expert_temporal.",
                "destination_expert_output.",
                "destination_expert_norm.",
            )
        )
    }
    if set(missing) != expected_missing or unexpected:
        raise ValueError(f"Unexpected notebook-50 state mismatch: {missing}, {unexpected}")
    del base_model
    return model, checkpoint


def load_gate_from_base(
    natural_data,
    base_run,
    *,
    device="cpu",
    universal_width=64,
    universal_heads=4,
    universal_feedforward_multiplier=2,
    universal_dropout=0.1,
    universal_loop_steps=2,
):
    """Load notebook 50 with an identity-initialised gate transformer residual."""
    base_model, checkpoint = gated.load_selected_model(natural_data, base_run, device)
    if checkpoint["training"].get("architecture") != gated.ARCHITECTURE:
        raise ValueError("The Universal gate requires a notebook-50 base run")
    config = {**checkpoint["training"], **checkpoint["model_config"]}
    model = UniversalGateTransitionGatedSkillMoE(
        **gated.model_configuration(config),
        universal_width=universal_width,
        universal_heads=universal_heads,
        universal_feedforward_multiplier=universal_feedforward_multiplier,
        universal_dropout=universal_dropout,
        universal_loop_steps=universal_loop_steps,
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
                "gate_expert_temporal.",
                "gate_expert_output.",
                "gate_expert_norm.",
            )
        )
    }
    if set(missing) != expected_missing or unexpected:
        raise ValueError(f"Unexpected notebook-50 state mismatch: {missing}, {unexpected}")
    del base_model
    return model, checkpoint


def freeze_for_transition_expert(model, train_destination_heads=True):
    """Freeze the general model and return the names enabled for fine-tuning."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    prefixes = (
        "destination_expert_temporal.",
        "destination_expert_output.",
        "destination_expert_norm.",
    )
    if train_destination_heads:
        prefixes += ("destination_family_head.", "destination_direction_head.")
    trainable = []
    for name, parameter in model.named_parameters():
        if name.startswith(prefixes):
            parameter.requires_grad = True
            trainable.append(name)
    if not trainable:
        raise ValueError("No transition-expert parameters were enabled")
    return tuple(trainable)


def freeze_for_gate_expert(model):
    """Freeze the TCN-backed experts and enable only the gate path."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    prefixes = (
        "gate_expert_temporal.",
        "gate_expert_output.",
        "gate_expert_norm.",
        "transition_gate.",
    )
    trainable = []
    for name, parameter in model.named_parameters():
        if name.startswith(prefixes):
            parameter.requires_grad = True
            trainable.append(name)
    if not trainable:
        raise ValueError("No gate-expert parameters were enabled")
    return tuple(trainable)


def architecture_summary(model):
    """Return a compact, notebook-friendly description of the 2-2-2 layout."""
    temporal = model.destination_expert_temporal
    return {
        "architecture": ARCHITECTURE,
        "model_contract": MODEL_CONTRACT,
        "encoding_layers_unlooped": temporal.encoder_layers,
        "looped_universal_layers": temporal.looped_layers_count,
        "loop_steps_per_looped_layer": temporal.loop_steps,
        "decoding_layers_unlooped": temporal.decoder_layers,
        "temporal_width": temporal.width,
        "attention_heads": temporal.heads,
        "feedforward_multiplier": temporal.feedforward_multiplier,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }


def gate_architecture_summary(model):
    """Return a compact description of the gate-transformer layout."""
    temporal = model.gate_expert_temporal
    return {
        "architecture": GATE_ARCHITECTURE,
        "model_contract": GATE_MODEL_CONTRACT,
        "encoding_layers_unlooped": temporal.encoder_layers,
        "looped_universal_layers": temporal.looped_layers_count,
        "loop_steps_per_looped_layer": temporal.loop_steps,
        "decoding_layers_unlooped": temporal.decoder_layers,
        "temporal_width": temporal.width,
        "attention_heads": temporal.heads,
        "feedforward_multiplier": temporal.feedforward_multiplier,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }


__all__ = [
    "ARCHITECTURE",
    "GATE_ARCHITECTURE",
    "GATE_MODEL_CONTRACT",
    "MODEL_CONTRACT",
    "LightweightUniversalTemporal",
    "UniversalLoopLayer",
    "UniversalTransitionExpertMoE",
    "architecture_summary",
    "gate_architecture_summary",
    "freeze_for_gate_expert",
    "freeze_for_transition_expert",
    "load_gate_from_base",
    "load_from_base",
]
