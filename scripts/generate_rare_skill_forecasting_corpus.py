"""Collect only randomized NN duels that exhibit a configured rare skill.

This is the time- and count-bounded companion to ``generate_forecasting_corpus.py``.
It preserves that collector's radar-aware schema while rejecting non-rare flights
before Pandas/Parquet materialisation.  The default rare set is the training-defined
rare set reported by notebook 45.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "bvr_sim_source")]

import generate_forecasting_corpus as base
from bvr_sim.agents.skill_manager import SkillManager
from tactical_corpus_schema import DT, observation_columns

from bvr_behavior_prediction.rl.observation_features import (
    RADAR_POLICY_OBSERVATION_SIZE,
    observation_feature_schema,
)
from bvr_behavior_prediction.rl.scenarios import ScenarioSampler

HARD_MAX_HOURS = 12.0
HARD_MAX_SAVED_FLIGHTS = 5_000
HARD_MAX_EPISODE_SECONDS = 300.0
DEFAULT_RARE_SKILLS = (
    "notch_left",
    "notch_right",
    "beam_missile_left",
    "dive_defense",
    "last_ditch_break",
    "defensive_reversal",
)


def utc_timestamp(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    temporary.replace(path)


def validate_limits(max_hours, max_saved_flights, episode_seconds, finalize_reserve_seconds):
    """Validate user controls against the non-negotiable corpus limits."""
    if not 0 < max_hours <= HARD_MAX_HOURS:
        raise ValueError(f"max_hours must be in (0, {HARD_MAX_HOURS:g}]")
    if not 1 <= max_saved_flights <= HARD_MAX_SAVED_FLIGHTS:
        raise ValueError(
            f"max_saved_flights must be in [1, {HARD_MAX_SAVED_FLIGHTS}]"
        )
    if not 0 < episode_seconds <= HARD_MAX_EPISODE_SECONDS:
        raise ValueError(
            f"episode_seconds must be in (0, {HARD_MAX_EPISODE_SECONDS:g}]"
        )
    total_seconds = max_hours * 60 * 60
    if not 0 < finalize_reserve_seconds < total_seconds:
        raise ValueError("finalize_reserve_seconds must be positive and below the run limit")


def submission_slots(max_saved_flights, saved_flights, inflight_flights, workers):
    """Return safe new work slots while reserving one save slot per active attempt."""
    values = (max_saved_flights, saved_flights, inflight_flights, workers)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("flight counts and workers must be nonnegative integers")
    if saved_flights + inflight_flights > max_saved_flights or inflight_flights > workers:
        raise ValueError("existing saved/in-flight work already exceeds capacity")
    remaining_save_capacity = max_saved_flights - saved_flights - inflight_flights
    available_workers = workers - inflight_flights
    return max(0, min(remaining_save_capacity, available_workers))


def completed_pilot_records(population):
    population = Path(population).resolve()
    manifest = json.loads((population / "pilots.json").read_text(encoding="utf8"))
    records = [record for record in manifest["pilots"] if record.get("status") == "completed"]
    if len(records) != 10:
        raise ValueError("Expected exactly ten completed pilots")
    return population, records


class CaseStream:
    """Lazily generate deterministic randomized scenarios and notebook-32 pilot pairs."""

    def __init__(self, seed, pilot_ids, batch_size=256):
        if batch_size < 3:
            raise ValueError("scenario batch size must be at least three")
        self.seed = int(seed)
        self.pilot_ids = tuple(pilot_ids)
        self.batch_size = int(batch_size)
        self.sampler = ScenarioSampler(self.seed)
        self.buffer = deque()
        self.index = 0

    def next(self):
        if not self.buffer:
            self.buffer.extend(self.sampler.sample_batch(self.batch_size))
        index = self.index
        self.index += 1
        return base.scenario_case(
            self.buffer.popleft(),
            index,
            self.pilot_ids[index % len(self.pilot_ids)],
            self.pilot_ids[(index // len(self.pilot_ids)) % len(self.pilot_ids)],
            self.seed,
        )


def terminate_executor(executor, futures):
    """Stop queued/running work when the hard wall-clock guard is reached."""
    processes = list(getattr(executor, "_processes", {}).values())
    for future in futures:
        future.cancel()
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5)
    executor.shutdown(wait=False, cancel_futures=True)


def progress_state(
    *,
    started_epoch,
    hard_deadline_epoch,
    collection_deadline_epoch,
    submitted,
    completed,
    saved,
    inflight,
    discarded,
    rare_flights,
    termination_reason=None,
):
    now = time()
    return {
        "complete": False,
        "started_at_utc": utc_timestamp(started_epoch),
        "updated_at_utc": utc_timestamp(now),
        "hard_deadline_utc": utc_timestamp(hard_deadline_epoch),
        "collection_deadline_utc": utc_timestamp(collection_deadline_epoch),
        "elapsed_seconds": now - started_epoch,
        "attempts_submitted": submitted,
        "attempts_completed": completed,
        "saved_flights": saved,
        "inflight_flights": inflight,
        "discarded": dict(sorted(discarded.items())),
        "rare_flights": dict(sorted(rare_flights.items())),
        "termination_reason": termination_reason,
    }


def episode_row(record):
    events = record["first_required_skill_events"]
    first_time = min((event["time_s"] for event in events), default=None)
    decision_count = sum(
        count
        for side_counts in record["required_skill_decisions"].values()
        for count in side_counts.values()
    )
    return {
        "episode_id": record["episode_id"],
        "scenario_group": record["scenario_group"],
        "seed": record["seed"],
        "pilot_A01": record["pilots"]["A01"],
        "pilot_B01": record["pilots"]["B01"],
        "frames": record["frames"],
        "duration_s": record["duration_s"],
        "termination_reason": record["termination_reason"],
        "matched_required_skills_json": json.dumps(record["matched_required_skills"]),
        "first_required_skill_time_s": first_time,
        "required_skill_decisions": decision_count,
    }


def case_from_record(record):
    return {
        "episode_id": record["episode_id"],
        "scenario_group": record["scenario_group"],
        "seed": record["seed"],
        "pilots": record["pilots"],
        "scenario": record["scenario"],
    }


def serializable_record(record):
    return {key: value for key, value in record.items() if key != "files"}


def generate(
    population,
    output,
    rare_skills=DEFAULT_RARE_SKILLS,
    max_saved_flights=HARD_MAX_SAVED_FLIGHTS,
    max_hours=HARD_MAX_HOURS,
    seed=26120600,
    episode_seconds=HARD_MAX_EPISODE_SECONDS,
    workers=0,
    finalize_reserve_seconds=300.0,
    scenario_batch_size=256,
    progress_seconds=60.0,
):
    """Run randomized attempts until the saved-flight or wall-clock limit is met."""
    started_epoch = time()
    started_perf = perf_counter()
    validate_limits(max_hours, max_saved_flights, episode_seconds, finalize_reserve_seconds)
    if type(workers) is not int or workers < 0:
        raise ValueError("workers must be a nonnegative integer")
    if workers == 0:
        workers = max(1, min(8, os.cpu_count() or 1))
    if progress_seconds <= 0:
        raise ValueError("progress_seconds must be positive")

    population, records = completed_pilot_records(population)
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Corpus output must be empty; choose a new directory")

    classes, parameter_names = base._skill_metadata()
    rare_skills = tuple(
        dict.fromkeys(str(name).strip() for name in rare_skills if str(name).strip())
    )
    unknown = sorted(set(rare_skills) - set(classes))
    if not rare_skills or unknown:
        raise ValueError(f"rare_skills must be nonempty catalogue entries; unknown={unknown}")
    output.mkdir(parents=True, exist_ok=True)

    hard_deadline_epoch = started_epoch + max_hours * 60 * 60
    collection_deadline_epoch = hard_deadline_epoch - finalize_reserve_seconds
    pilot_ids = [record["pilot_id"] for record in records]
    cases = CaseStream(seed, pilot_ids, scenario_batch_size)
    accepted = []
    file_digests = {}
    discarded = Counter()
    rare_flights = Counter()
    rare_decisions = Counter()
    submitted = 0
    completed = 0
    next_progress = started_epoch
    termination_reason = None

    state_path = output / "run_state.json"
    write_json_atomic(
        state_path,
        progress_state(
            started_epoch=started_epoch,
            hard_deadline_epoch=hard_deadline_epoch,
            collection_deadline_epoch=collection_deadline_epoch,
            submitted=0,
            completed=0,
            saved=0,
            inflight=0,
            discarded=discarded,
            rare_flights=rare_flights,
        ),
    )

    executor = ProcessPoolExecutor(
        max_workers=workers,
        initializer=base._initialize_corpus_worker,
        initargs=(
            population,
            records,
            output,
            20,
            episode_seconds,
            rare_skills,
            collection_deadline_epoch,
            True,
        ),
    )
    futures = {}
    try:
        while termination_reason is None:
            now = time()
            if now >= hard_deadline_epoch:
                termination_reason = "hard_wall_clock_limit"
                break

            # Every in-flight attempt reserves one remaining save slot.  Even if
            # all complete concurrently, the hard 5,000-flight cap cannot be exceeded.
            if now < collection_deadline_epoch:
                slots = submission_slots(
                    max_saved_flights, len(accepted), len(futures), workers
                )
                for _ in range(slots):
                    case = cases.next()
                    futures[executor.submit(base._collect_case_worker, case)] = case
                    submitted += 1

            if not futures:
                termination_reason = (
                    "saved_flight_limit"
                    if len(accepted) >= max_saved_flights
                    else "wall_clock_limit"
                )
                break

            remaining = hard_deadline_epoch - time()
            if remaining <= 0:
                termination_reason = "hard_wall_clock_limit"
                break
            done, _ = wait(
                tuple(futures),
                timeout=min(1.0, remaining),
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                case = futures.pop(future)
                record = future.result()
                completed += 1
                if record["episode_id"] != case["episode_id"]:
                    raise RuntimeError("Worker returned a different episode identity")
                if record["saved"]:
                    if len(record["files"]) != 6:
                        raise RuntimeError("A retained physical flight must contain six files")
                    accepted.append(record)
                    file_digests.update(record["files"])
                    rare_flights.update(record["matched_required_skills"])
                    for counts in record["required_skill_decisions"].values():
                        rare_decisions.update(counts)
                else:
                    discarded[record["discard_reason"]] += 1

            now = time()
            if now >= next_progress or len(accepted) >= max_saved_flights:
                state = progress_state(
                    started_epoch=started_epoch,
                    hard_deadline_epoch=hard_deadline_epoch,
                    collection_deadline_epoch=collection_deadline_epoch,
                    submitted=submitted,
                    completed=completed,
                    saved=len(accepted),
                    inflight=len(futures),
                    discarded=discarded,
                    rare_flights=rare_flights,
                )
                write_json_atomic(state_path, state)
                print(
                    f"attempted={completed:,}/{submitted:,} saved={len(accepted):,} "
                    f"rejected={sum(discarded.values()):,} inflight={len(futures):,} "
                    f"elapsed={state['elapsed_seconds'] / 3600:.2f}h",
                    flush=True,
                )
                next_progress = now + progress_seconds

            if len(accepted) >= max_saved_flights:
                termination_reason = "saved_flight_limit"
    except BaseException:
        terminate_executor(executor, futures)
        raise

    if termination_reason == "hard_wall_clock_limit":
        terminate_executor(executor, futures)
        raise TimeoutError(
            "The hard wall-clock deadline was reached before clean finalisation; "
            f"partial state is recorded in {state_path}"
        )
    executor.shutdown(wait=True, cancel_futures=True)
    if futures:
        raise RuntimeError("Executor stopped with unconsumed flight results")
    if time() >= hard_deadline_epoch:
        raise TimeoutError("Collection exhausted the finalisation reserve")

    accepted.sort(key=lambda record: record["episode_id"])
    collection_seconds = perf_counter() - started_perf
    episode_columns = [
        "episode_id",
        "scenario_group",
        "seed",
        "pilot_A01",
        "pilot_B01",
        "frames",
        "duration_s",
        "termination_reason",
        "matched_required_skills_json",
        "first_required_skill_time_s",
        "required_skill_decisions",
    ]
    episode_frame = pd.DataFrame(
        [episode_row(record) for record in accepted], columns=episode_columns
    )
    base.write_parquet(output / "episodes.parquet", episode_frame)

    config = {
        "schema_version": "nn-duels-radar-v1",
        "selection_policy": "required_skill_presence",
        "observation_size": RADAR_POLICY_OBSERVATION_SIZE,
        "sample_interval_s": DT,
        "decision_interval_s": 1.0,
        "history_steps": 20,
        "episode_limit_s": episode_seconds,
        "flights": len(accepted),
        "max_saved_flights": max_saved_flights,
        "max_hours": max_hours,
        "finalize_reserve_seconds": finalize_reserve_seconds,
        "pilots": pilot_ids,
        "skill_catalogue": classes,
        "parameter_names": parameter_names,
        "source_population": str(population),
        "collection_workers": workers,
        "collection_seconds": collection_seconds,
        "attempts_submitted": submitted,
        "attempts_completed": completed,
        "discarded": dict(sorted(discarded.items())),
        "rare_filter": {
            "keep_rule": "either aircraft selected at least one required skill",
            "required_skills": list(rare_skills),
            "rare_flights": dict(sorted(rare_flights.items())),
            "rare_decisions": dict(sorted(rare_decisions.items())),
        },
        "scenario_sampling": {
            "class": "bvr_behavior_prediction.rl.scenarios.ScenarioSampler",
            "seed": seed,
            "batch_size": scenario_batch_size,
            "pilot_pairing": "notebook-32 deterministic 10-by-10 rotation",
        },
        "cases": [case_from_record(record) for record in accepted],
        "episodes": [serializable_record(record) for record in accepted],
    }
    write_json_atomic(output / "config.json", config)
    write_json_atomic(
        output / "skill_catalogue.json",
        {
            "version": SkillManager().skills[next(iter(classes))].version,
            "skills": SkillManager().describe_skills(),
            "classes": classes,
            "parameter_names": parameter_names,
        },
    )
    write_json_atomic(
        output / "schema.json",
        {
            "schema_version": "nn-duels-radar-v1",
            "observation_columns": list(
                observation_columns(RADAR_POLICY_OBSERVATION_SIZE)
            ),
            "features": observation_feature_schema(RADAR_POLICY_OBSERVATION_SIZE),
            "history": (
                "Chronological 20 frames at 10 Hz; reset frame is repeated for left padding."
            ),
            "decision_labels": {
                "skill_index": "catalogue index",
                "skill_one_hot": "one-hot vector in skill_catalogue.classes order",
                "parameters_json": "decoded public SkillManager parameters",
                "parameter_vector_json": "raw NN Gaussian output in parameter_names order",
            },
            "tracks": "Simulator-truth physical state retained for trajectory/maneuver targets.",
            "flight_selection": {
                "rule": "Retain a physical flight iff either aircraft selects a required skill.",
                "required_skills": list(rare_skills),
                "unit": "physical flight; both aircraft perspectives are retained",
            },
        },
    )

    ended_epoch = time()
    final_state = progress_state(
        started_epoch=started_epoch,
        hard_deadline_epoch=hard_deadline_epoch,
        collection_deadline_epoch=collection_deadline_epoch,
        submitted=submitted,
        completed=completed,
        saved=len(accepted),
        inflight=0,
        discarded=discarded,
        rare_flights=rare_flights,
        termination_reason=termination_reason,
    )
    final_state.update({"complete": True, "ended_at_utc": utc_timestamp(ended_epoch)})
    write_json_atomic(state_path, final_state)

    for name in (
        "config.json",
        "schema.json",
        "skill_catalogue.json",
        "episodes.parquet",
        "run_state.json",
    ):
        file_digests[name] = base.sha256(output / name)
    total_seconds = time() - started_epoch
    manifest = {
        "complete": bool(accepted),
        "run_finalized": True,
        "schema_version": "nn-duels-radar-v1",
        "selection_policy": "required_skill_presence",
        "observation_size": RADAR_POLICY_OBSERVATION_SIZE,
        "episodes": len(accepted),
        "physical_flights": len(accepted),
        "perspective_episodes": 2 * len(accepted),
        "requested_flights": len(accepted),
        "max_saved_flights": max_saved_flights,
        "attempts_submitted": submitted,
        "attempts_completed": completed,
        "termination_reason": termination_reason,
        "collection_workers": workers,
        "collection_seconds": collection_seconds,
        "total_seconds": total_seconds,
        "configured_max_seconds": max_hours * 60 * 60,
        "deadline_overshoot_seconds": max(0.0, time() - hard_deadline_epoch),
        "acceptance_rate": len(accepted) / completed if completed else 0.0,
        "discarded": dict(sorted(discarded.items())),
        "required_skills": list(rare_skills),
        "rare_flights": dict(sorted(rare_flights.items())),
        "rare_decisions": dict(sorted(rare_decisions.items())),
        "files": dict(sorted(file_digests.items())),
    }
    if len(accepted) > max_saved_flights or max_saved_flights > HARD_MAX_SAVED_FLIGHTS:
        raise AssertionError("Saved-flight cap was violated")
    if manifest["deadline_overshoot_seconds"] > 0:
        raise TimeoutError("Corpus finalisation exceeded the hard wall-clock deadline")
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rare-skills", nargs="+", default=list(DEFAULT_RARE_SKILLS))
    parser.add_argument("--max-saved-flights", type=int, default=HARD_MAX_SAVED_FLIGHTS)
    parser.add_argument("--max-hours", type=float, default=HARD_MAX_HOURS)
    parser.add_argument("--seed", type=int, default=26120600)
    parser.add_argument("--episode-seconds", type=float, default=HARD_MAX_EPISODE_SECONDS)
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.getenv("BVR_RARE_CORPUS_WORKERS", "0")),
        help="parallel flight collectors; 0 selects a conservative maximum of eight",
    )
    parser.add_argument("--finalize-reserve-seconds", type=float, default=300.0)
    parser.add_argument("--scenario-batch-size", type=int, default=256)
    parser.add_argument("--progress-seconds", type=float, default=60.0)
    args = parser.parse_args()
    manifest = generate(
        args.population,
        args.output,
        args.rare_skills,
        args.max_saved_flights,
        args.max_hours,
        args.seed,
        args.episode_seconds,
        args.workers,
        args.finalize_reserve_seconds,
        args.scenario_batch_size,
        args.progress_seconds,
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
