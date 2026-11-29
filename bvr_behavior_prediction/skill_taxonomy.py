"""Lightweight frozen hierarchy and intent mappings for forecast skill labels."""

import numpy as np

HORIZON_COUNT = 3
INTENT_CLASSES = ["offensive", "defensive", "context_dependent"]
INTENT_GROUPS = {
    "offensive": ["pursue_target", "lead_pursuit", "recommit", "launch", "support_missile"],
    "defensive": [
        "preemptive_crank",
        "notch_left",
        "notch_right",
        "beam_missile_left",
        "beam_missile_right",
        "drag_missile",
        "dive_defense",
        "last_ditch_break",
        "defensive_reversal",
        "turn_cold",
    ],
    "context_dependent": [
        "set_trajectory",
        "search",
        "lag_pursuit",
        "extend",
        "beam_target_left",
        "beam_target_right",
        "crank_target_left",
        "crank_target_right",
    ],
}
SKILL_TO_INTENT = {skill: group for group, skills in INTENT_GROUPS.items() for skill in skills}
MIRROR_PAIRS = {
    family: [f"{family}_left", f"{family}_right"]
    for family in ("beam_missile", "beam_target", "crank_target", "notch")
}


def intent_policy(classes):
    unknown = set(classes) - set(SKILL_TO_INTENT)
    if unknown:
        raise ValueError(f"Unknown skills in frozen intent taxonomy: {sorted(unknown)}")
    return {
        "version": "skill-intent-v1",
        "classes": list(INTENT_CLASSES),
        "skill_to_intent": [INTENT_CLASSES.index(SKILL_TO_INTENT[skill]) for skill in classes],
        "mapping": {skill: SKILL_TO_INTENT[skill] for skill in classes},
        "meaning": (
            "catalogue skill grouping; context_dependent does not infer latent tactical intent"
        ),
        "missing": "preserve each original skill target's -1 mask at each horizon",
    }


def hierarchy_policy(classes):
    """Freeze leaf skills into singleton/mirrored families and optional directions."""
    intent_policy(classes)
    if not classes or len(classes) != len(set(classes)):
        raise ValueError("Hierarchy requires distinct, nonempty skill classes")
    pairs = {}
    for family, leaves in MIRROR_PAIRS.items():
        included = set(leaves) & set(classes)
        if included and included != set(leaves):
            raise ValueError(f"Incomplete mirror pair: {family}; include both left and right")
        if included:
            pairs[family] = leaves
    leaf_family = {skill: family for family, leaves in pairs.items() for skill in leaves}
    families = sorted({leaf_family.get(skill, skill) for skill in classes})
    paired = sorted(pairs)
    return {
        "version": "skill-family-direction-v1",
        "classes": list(classes),
        "families": families,
        "paired_families": paired,
        "directions": ["left", "right"],
        "mirror_pairs": pairs,
        "skill_to_family": [families.index(leaf_family.get(skill, skill)) for skill in classes],
        "skill_to_pair": [
            paired.index(leaf_family[skill]) if skill in leaf_family else -1 for skill in classes
        ],
        "skill_to_direction": [
            pairs[leaf_family[skill]].index(skill) if skill in leaf_family else -1
            for skill in classes
        ],
        "family_to_pair": [paired.index(family) if family in paired else -1 for family in families],
        "factorization": ("P(skill)=P(family)*P(direction|family); singleton P(skill)=P(family)"),
        "missing": (
            "family=-1 for missing skill; direction=-1 for missing or non-directional skill"
        ),
    }


def map_intent_targets(targets, mapping):
    """Map exact skill labels while retaining independent -1 horizon masks."""
    targets, mapping = np.asarray(targets), np.asarray(mapping)
    if (
        targets.ndim != 2
        or targets.shape[1] != HORIZON_COUNT
        or not np.issubdtype(targets.dtype, np.integer)
        or np.any(targets < -1)
        or np.any(targets >= len(mapping))
    ):
        raise ValueError("Invalid skill targets for intent mapping")
    return np.where(targets >= 0, mapping[np.maximum(targets, 0)], -1).astype(np.int64)
