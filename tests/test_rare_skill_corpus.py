import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/generate_rare_skill_forecasting_corpus.py"
SPEC = importlib.util.spec_from_file_location("generate_rare_skill_forecasting_corpus", SCRIPT)
rare_corpus = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rare_corpus)


def test_limits_accept_requested_hard_caps():
    rare_corpus.validate_limits(12.0, 5_000, 300.0, 300.0)


@pytest.mark.parametrize(
    ("hours", "flights", "episode_seconds", "reserve"),
    [
        (12.01, 5_000, 300.0, 300.0),
        (12.0, 5_001, 300.0, 300.0),
        (12.0, 5_000, 300.01, 300.0),
        (12.0, 5_000, 300.0, 12.0 * 60 * 60),
    ],
)
def test_limits_reject_values_above_hard_caps(hours, flights, episode_seconds, reserve):
    with pytest.raises(ValueError):
        rare_corpus.validate_limits(hours, flights, episode_seconds, reserve)


@pytest.mark.parametrize(
    ("cap", "saved", "inflight", "workers", "expected"),
    [
        (5_000, 0, 0, 8, 8),
        (5_000, 4_995, 3, 8, 2),
        (5_000, 4_999, 1, 8, 0),
        (5_000, 5_000, 0, 8, 0),
    ],
)
def test_submission_slots_reserve_capacity_for_every_inflight_attempt(
    cap, saved, inflight, workers, expected
):
    assert rare_corpus.submission_slots(cap, saved, inflight, workers) == expected
    assert saved + inflight + expected <= cap


def test_case_stream_is_seeded_and_uses_notebook_32_pilot_rotation():
    pilots = [f"pilot_{index:03d}" for index in range(10)]
    left = rare_corpus.CaseStream(1234, pilots, batch_size=6)
    right = rare_corpus.CaseStream(1234, pilots, batch_size=6)
    left_cases = [left.next() for _ in range(12)]
    right_cases = [right.next() for _ in range(12)]

    assert left_cases == right_cases
    assert len({case["episode_id"] for case in left_cases}) == len(left_cases)
    assert left_cases[0]["pilots"] == {"A01": pilots[0], "B01": pilots[0]}
    assert left_cases[9]["pilots"] == {"A01": pilots[9], "B01": pilots[0]}
    assert left_cases[10]["pilots"] == {"A01": pilots[0], "B01": pilots[1]}


def test_episode_row_summarises_required_skill_evidence():
    record = {
        "episode_id": "nn_7_00000",
        "scenario_group": "nn_7_00000",
        "seed": 7,
        "pilots": {"A01": "pilot_001", "B01": "pilot_002"},
        "frames": 101,
        "duration_s": 10.0,
        "termination_reason": "aircraft_elimination",
        "matched_required_skills": ["notch_right"],
        "first_required_skill_events": [
            {"aircraft_id": "B01", "skill": "notch_right", "step": 30, "time_s": 3.0}
        ],
        "required_skill_decisions": {
            "A01": {},
            "B01": {"notch_right": 4},
        },
    }

    row = rare_corpus.episode_row(record)

    assert row["first_required_skill_time_s"] == 3.0
    assert row["required_skill_decisions"] == 4
    assert row["matched_required_skills_json"] == '["notch_right"]'
