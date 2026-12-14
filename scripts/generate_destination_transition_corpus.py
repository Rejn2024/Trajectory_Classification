"""Generate a bounded, transition-only destination-expert corpus from NN duels.

Each worker loads the notebook-32 pilot population once, runs randomized one-versus-one
flights, and retains only causal histories whose exact +1/+2/+5 second endpoint skill
differs from the target skill at the origin.  Complete observations, tracks, and
non-transition windows are never written to disk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "bvr_sim_source")]

import generate_forecasting_corpus as base
from bvr_sim.agents.skill_manager import SkillManager
from tactical_corpus_schema import DT, observer_frame

from bvr_behavior_prediction.forecasting.destination_transition_corpus import (
    TransitionWindowTracker,
    compact_transition_shards,
    write_transition_shard,
)
from bvr_behavior_prediction.forecasting.joint_forecasting import write_json
from bvr_behavior_prediction.rl.observation_features import RADAR_POLICY_OBSERVATION_SIZE
from bvr_behavior_prediction.rl.scenarios import ScenarioSampler

HARD_MAX_HOURS = 12.0
HARD_MAX_ATTEMPTED_FLIGHTS = 20_000
HARD_MAX_EPISODE_SECONDS = 300.0
SIDES = ("A01", "B01")

_MODELS = None
_OUTPUT = None
_CLASSES = None
_EPISODE_SECONDS = None
_COLLECTION_DEADLINE = None


def utc_timestamp(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def write_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


def validate_limits(max_hours, max_attempted_flights, episode_seconds, reserve_seconds):
    if not 0 < max_hours <= HARD_MAX_HOURS:
        raise ValueError(f"max_hours must be in (0, {HARD_MAX_HOURS:g}]")
    if not 1 <= max_attempted_flights <= HARD_MAX_ATTEMPTED_FLIGHTS:
        raise ValueError(f"max_attempted_flights must be in [1, {HARD_MAX_ATTEMPTED_FLIGHTS}]")
    if not 0 < episode_seconds <= HARD_MAX_EPISODE_SECONDS:
        raise ValueError(f"episode_seconds must be in (0, {HARD_MAX_EPISODE_SECONDS:g}]")
    if not 0 < reserve_seconds < max_hours * 3600:
        raise ValueError("finalization reserve must be positive and below the run limit")


class CaseStream:
    """Lazily reproduce notebook-32 randomized geometry and pilot-pair rotation."""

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


def _initialize_worker(population, records, output, classes, episode_seconds, deadline):
    global _MODELS, _OUTPUT, _CLASSES, _EPISODE_SECONDS, _COLLECTION_DEADLINE
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _MODELS = base._load_models(population, records)
    _OUTPUT = Path(output)
    _CLASSES = tuple(classes)
    _EPISODE_SECONDS = float(episode_seconds)
    _COLLECTION_DEADLINE = float(deadline)


def _collect_worker(case):
    return collect_transition_case(
        case,
        _MODELS,
        _OUTPUT,
        _CLASSES,
        _EPISODE_SECONDS,
        _COLLECTION_DEADLINE,
    )


def collect_transition_case(case, models, output, classes, episode_seconds, deadline_epoch):
    """Run one flight and write at most one compact transition-window shard."""
    from bvr_sim import BVR3DEnv

    scenario = case["scenario"]
    config = {
        "dt": DT,
        "max_steps": round(episode_seconds / DT),
        "red_fighters": {"A01": {"model": "F16", "record": False}},
        "blue_fighters": {"B01": {"model": "F16", "record": False}},
        "blue_opponent_type": None,
        "obs_type": "compact",
        "initial_separation_nm": float(scenario["range_m"]) / 1852.0,
        "formation_max_spread_nm": 0.0,
        "min_altitude": min(float(scenario["blue_altitude_m"]), float(scenario["red_altitude_m"])),
        "max_altitude": max(float(scenario["blue_altitude_m"]), float(scenario["red_altitude_m"])),
        "ground_units": {},
    }
    log_dir = (
        Path(tempfile.gettempdir()) / "bvr-destination-transition-simulator" / str(os.getpid())
    )
    env = BVR3DEnv(config, logdir=str(log_dir))
    tracker = TransitionWindowTracker(case["episode_id"], case["scenario_group"], classes, SIDES)
    managers = {side: SkillManager() for side in SIDES}
    active = {}
    skill_objects = {}
    deadline_reached = False
    eliminated = False

    def snapshot():
        frames = {
            side: observer_frame(
                env, side, "B01" if side == "A01" else "A01", RADAR_POLICY_OBSERVATION_SIZE
            )
            for side in SIDES
        }
        alive = {side: bool(env.agents[side].is_alive) for side in SIDES}
        tracker.add_frame(env.current_step, frames, alive)

    try:
        env.reset(seed=case["seed"])
        snapshot()
        for step in range(config["max_steps"]):
            if time() >= deadline_epoch:
                deadline_reached = True
                break
            if step % 10 == 0:
                choices = {}
                raw_choices = {}
                for side in SIDES:
                    history = np.stack([item["frame"] for item in tracker.histories[side]], axis=0)
                    if len(history) < 20:
                        history = np.concatenate(
                            (np.repeat(history[:1], 20 - len(history), axis=0), history),
                            axis=0,
                        )
                    pilot_id = case["pilots"][side]
                    name, parameters, _, _, raw = models[pilot_id].act(history, deterministic=True)
                    choices[side] = name
                    raw_choices[side] = (name, parameters, raw)
                tracker.record_decisions(step, choices)
                for side, (name, parameters, _) in raw_choices.items():
                    choice = (name, json.dumps(parameters, sort_keys=True))
                    if active.get(side) != choice:
                        skill_objects[side] = managers[side].create_skill(name, parameters)
                        active[side] = choice

            actions = {}
            for side, other in (("A01", "B01"), ("B01", "A01")):
                guidance, _ = skill_objects[side].execute(
                    base.guidance_observation(env, side, other)
                )
                actions[side] = env.act_manager.legacy_norm_campus_action(guidance, to_std1=True)
            env.step(actions)
            snapshot()
            if any(not env.agents[side].is_alive for side in SIDES):
                eliminated = True
                break
    finally:
        env.close()

    if time() >= deadline_epoch:
        deadline_reached = True
    windows = [] if deadline_reached else tracker.finish()
    shard = None
    if windows:
        shard = write_transition_shard(
            Path(output) / "shards" / f"{case['episode_id']}.npz", windows, classes
        )
    destination_counts = Counter()
    if shard:
        destination_counts.update(shard["destination_counts"])
    return {
        "episode_id": case["episode_id"],
        "scenario_group": case["scenario_group"],
        "seed": case["seed"],
        "pilots": case["pilots"],
        "saved": bool(shard),
        "windows": int(shard["windows"] if shard else 0),
        "destination_counts": dict(destination_counts),
        "termination_reason": (
            "wall_clock_deadline"
            if deadline_reached
            else "aircraft_elimination"
            if eliminated
            else "episode_limit"
        ),
        "duration_s": tracker.last_step * DT,
    }


def _terminate_executor(executor, futures):
    processes = list(getattr(executor, "_processes", {}).values())
    for future in futures:
        future.cancel()
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5)
    executor.shutdown(wait=False, cancel_futures=True)


def _state(
    started,
    hard_deadline,
    collection_deadline,
    submitted,
    completed,
    retained,
    windows,
    inflight,
    reason=None,
):
    now = time()
    return {
        "complete": False,
        "started_at_utc": utc_timestamp(started),
        "updated_at_utc": utc_timestamp(now),
        "hard_deadline_utc": utc_timestamp(hard_deadline),
        "collection_deadline_utc": utc_timestamp(collection_deadline),
        "elapsed_seconds": now - started,
        "attempted_flights_submitted": submitted,
        "attempted_flights_completed": completed,
        "retained_flights": retained,
        "transition_windows": windows,
        "inflight_flights": inflight,
        "termination_reason": reason,
    }


def generate(
    population,
    output,
    *,
    max_attempted_flights=HARD_MAX_ATTEMPTED_FLIGHTS,
    max_hours=HARD_MAX_HOURS,
    seed=26121400,
    episode_seconds=HARD_MAX_EPISODE_SECONDS,
    workers=0,
    finalize_reserve_seconds=300.0,
    scenario_batch_size=256,
    progress_seconds=60.0,
):
    """Collect until the attempt cap or wall-clock collection deadline is reached."""
    started_epoch = time()
    started_perf = perf_counter()
    validate_limits(max_hours, max_attempted_flights, episode_seconds, finalize_reserve_seconds)
    if workers == 0:
        workers = max(1, min(8, os.cpu_count() or 1))
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be zero or a positive integer")
    if progress_seconds <= 0:
        raise ValueError("progress_seconds must be positive")

    population, records = (
        Path(population).resolve(),
        json.loads((Path(population) / "pilots.json").read_text(encoding="utf8"))["pilots"],
    )
    records = [record for record in records if record.get("status") == "completed"]
    if len(records) != 10:
        raise ValueError("Expected exactly ten completed notebook-32 pilots")
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Destination corpus output must be empty")
    (output / "shards").mkdir(parents=True, exist_ok=True)

    classes, parameter_names = base._skill_metadata()
    hard_deadline = started_epoch + max_hours * 3600
    collection_deadline = hard_deadline - finalize_reserve_seconds
    cases = CaseStream(seed, [record["pilot_id"] for record in records], scenario_batch_size)
    state_path = output / "run_state.json"
    write_json_atomic(
        state_path,
        _state(started_epoch, hard_deadline, collection_deadline, 0, 0, 0, 0, 0),
    )

    executor = ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialize_worker,
        initargs=(
            population,
            records,
            output,
            classes,
            episode_seconds,
            collection_deadline,
        ),
    )
    futures = {}
    submitted = completed = retained = transition_windows = 0
    destinations = Counter()
    next_progress = started_epoch
    reason = None
    try:
        while reason is None:
            now = time()
            if now >= hard_deadline:
                reason = "hard_wall_clock_limit"
                break
            while (
                now < collection_deadline
                and len(futures) < workers
                and submitted < max_attempted_flights
            ):
                case = cases.next()
                futures[executor.submit(_collect_worker, case)] = case
                submitted += 1
            if not futures:
                reason = (
                    "attempted_flight_limit"
                    if submitted >= max_attempted_flights
                    else "wall_clock_limit"
                )
                break
            done, _ = wait(
                tuple(futures),
                timeout=min(1.0, max(0.0, hard_deadline - time())),
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                case = futures.pop(future)
                record = future.result()
                if record["episode_id"] != case["episode_id"]:
                    raise RuntimeError("Worker returned a different episode identity")
                completed += 1
                if record["saved"]:
                    retained += 1
                    transition_windows += record["windows"]
                    destinations.update(record["destination_counts"])
            now = time()
            if now >= next_progress or completed == max_attempted_flights:
                current = _state(
                    started_epoch,
                    hard_deadline,
                    collection_deadline,
                    submitted,
                    completed,
                    retained,
                    transition_windows,
                    len(futures),
                )
                write_json_atomic(state_path, current)
                print(
                    f"attempted={completed:,}/{submitted:,}/{max_attempted_flights:,} "
                    f"retained={retained:,} windows={transition_windows:,} "
                    f"inflight={len(futures):,} elapsed={current['elapsed_seconds'] / 3600:.2f}h",
                    flush=True,
                )
                next_progress = now + progress_seconds
    except BaseException:
        _terminate_executor(executor, futures)
        raise

    if reason == "hard_wall_clock_limit":
        _terminate_executor(executor, futures)
        raise TimeoutError(f"Hard deadline reached; partial state is in {state_path}")
    executor.shutdown(wait=True, cancel_futures=True)
    if futures:
        raise RuntimeError("Executor stopped with unconsumed results")
    if time() >= hard_deadline:
        raise TimeoutError("Collection exhausted the finalization reserve")

    collection_seconds = perf_counter() - started_perf
    collection_metadata = {
        "source_population": str(population),
        "source_population_manifest_sha256": base.sha256(population / "pilots.json"),
        "scenario_sampling": {
            "class": "bvr_behavior_prediction.rl.scenarios.ScenarioSampler",
            "seed": seed,
            "batch_size": scenario_batch_size,
            "pilot_pairing": "notebook-32 deterministic 10-by-10 rotation",
        },
        "max_attempted_flights": max_attempted_flights,
        "max_hours": max_hours,
        "episode_limit_s": episode_seconds,
        "finalize_reserve_seconds": finalize_reserve_seconds,
        "workers": workers,
        "attempted_flights_submitted": submitted,
        "attempted_flights_completed": completed,
        "retained_physical_flights": retained,
        "transition_windows": transition_windows,
        "destination_endpoint_counts": dict(sorted(destinations.items())),
        "termination_reason": reason,
        "collection_seconds": collection_seconds,
        "storage_policy": "transition shards only; no full-flight files",
    }
    manifest = compact_transition_shards(
        output, classes, collection_metadata, deadline_epoch=hard_deadline
    )
    write_json(
        output / "skill_catalogue.json",
        {
            "version": SkillManager().skills[next(iter(classes))].version,
            "skills": SkillManager().describe_skills(),
            "classes": classes,
            "parameter_names": parameter_names,
        },
    )
    # Include the catalogue in the immutable file inventory after compaction.
    manifest["files"]["skill_catalogue.json"] = base.sha256(output / "skill_catalogue.json")
    write_json(output / "manifest.json", manifest)

    ended = time()
    final_state = _state(
        started_epoch,
        hard_deadline,
        collection_deadline,
        submitted,
        completed,
        retained,
        transition_windows,
        0,
        reason,
    )
    final_state.update({"complete": True, "ended_at_utc": utc_timestamp(ended)})
    write_json_atomic(state_path, final_state)
    if submitted > HARD_MAX_ATTEMPTED_FLIGHTS or ended > hard_deadline:
        raise AssertionError("Hard flight/time ceiling was exceeded")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-attempted-flights", type=int, default=HARD_MAX_ATTEMPTED_FLIGHTS)
    parser.add_argument("--max-hours", type=float, default=HARD_MAX_HOURS)
    parser.add_argument("--seed", type=int, default=26121400)
    parser.add_argument("--episode-seconds", type=float, default=HARD_MAX_EPISODE_SECONDS)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--finalize-reserve-seconds", type=float, default=300.0)
    parser.add_argument("--scenario-batch-size", type=int, default=256)
    parser.add_argument("--progress-seconds", type=float, default=60.0)
    args = parser.parse_args()
    generate(
        args.population,
        args.output,
        max_attempted_flights=args.max_attempted_flights,
        max_hours=args.max_hours,
        seed=args.seed,
        episode_seconds=args.episode_seconds,
        workers=args.workers,
        finalize_reserve_seconds=args.finalize_reserve_seconds,
        scenario_batch_size=args.scenario_batch_size,
        progress_seconds=args.progress_seconds,
    )


if __name__ == "__main__":
    main()
