"""Collect a forecasting-ready radar-aware corpus from a newly trained population.

The collector deliberately records the exact frame submitted to each runtime
controller.  It does not reconstruct a reduced observation later, which keeps
hostile-missile geometry, radar state, energy features, and future skill labels aligned.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "bvr_sim_source")]

from bvr_sim.agents.skill_manager import SkillManager
from tactical_corpus_schema import DT, KEYS, observation_columns, observer_frame

from bvr_behavior_prediction.rl.multi_pilot import load_trained_pilot
from bvr_behavior_prediction.rl.observation_features import (
    RADAR_POLICY_OBSERVATION_SIZE,
    observation_feature_schema,
)
from bvr_behavior_prediction.rl.scenarios import ScenarioSampler

SIDES = ("A01", "B01")

_CORPUS_MODELS = None
_CORPUS_OUTPUT = None
_CORPUS_HISTORY_STEPS = 20
_CORPUS_EPISODE_SECONDS = 120.0
_CORPUS_REQUIRED_SKILLS = None
_CORPUS_DEADLINE_EPOCH = None
_CORPUS_RETURN_FILE_HASHES = False


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def write_parquet(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")


def _load_models(population, records):
    population = Path(population)
    return {
        record["pilot_id"]: load_trained_pilot(
            population / record["output_dir"], device="cpu"
        )
        for record in records
    }


def _skill_metadata():
    """Return the installed catalogue order without initializing Torch."""
    manager = SkillManager()
    classes = list(manager.list_skills())
    properties = [manager.get_contract(name)["parameter_schema"]["properties"]
                  for name in classes]
    parameter_names = sorted({
        key for contract in properties for key, schema in contract.items()
        if schema["type"] == "number"
    })
    return classes, parameter_names


def _initialize_corpus_worker(
    population,
    records,
    output,
    history_steps,
    episode_seconds,
    required_skills=None,
    deadline_epoch=None,
    return_file_hashes=False,
):
    """Load one CPU model cache per worker and prevent BLAS oversubscription."""
    global _CORPUS_MODELS, _CORPUS_OUTPUT, _CORPUS_HISTORY_STEPS, _CORPUS_EPISODE_SECONDS
    global _CORPUS_REQUIRED_SKILLS, _CORPUS_DEADLINE_EPOCH, _CORPUS_RETURN_FILE_HASHES
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # A spawned/forked worker may already have initialized Torch inter-op.
        pass
    _CORPUS_MODELS = _load_models(population, records)
    _CORPUS_OUTPUT = Path(output)
    _CORPUS_HISTORY_STEPS = history_steps
    _CORPUS_EPISODE_SECONDS = episode_seconds
    _CORPUS_REQUIRED_SKILLS = (
        frozenset(required_skills) if required_skills is not None else None
    )
    _CORPUS_DEADLINE_EPOCH = deadline_epoch
    _CORPUS_RETURN_FILE_HASHES = bool(return_file_hashes)


def _collect_case_worker(case):
    return collect_case(
        case, _CORPUS_MODELS, _CORPUS_OUTPUT,
        history_steps=_CORPUS_HISTORY_STEPS,
        episode_seconds=_CORPUS_EPISODE_SECONDS,
        required_skills=_CORPUS_REQUIRED_SKILLS,
        deadline_epoch=_CORPUS_DEADLINE_EPOCH,
        return_file_hashes=_CORPUS_RETURN_FILE_HASHES,
    )


def skill_vector(model, name, parameters, raw):
    names = tuple(model.skill_names)
    if name not in names:
        raise ValueError(f"Unknown selected skill: {name}")
    return {
        "skill": name,
        "skill_index": names.index(name),
        "skill_one_hot": [int(item == name) for item in names],
        "parameters_json": json.dumps(parameters, sort_keys=True),
        "parameter_vector_json": json.dumps(
            np.asarray(raw, dtype=np.float32).tolist(), separators=(",", ":")
        ),
    }


def guidance_observation(env, side, other):
    aircraft = env.agents[side]
    target = env.agents[other]
    targets = {
        "primary": {
            "id": target.uid,
            "position": np.asarray(target.position, dtype=float).tolist(),
            "velocity": np.asarray(target.velocity, dtype=float).tolist(),
        }
    } if target.is_alive else {}
    incoming = []
    support = []
    for missile in aircraft.under_missiles:
        if missile.is_alive and missile.target is aircraft:
            incoming.append({
                "id": missile.uid, "target_id": aircraft.uid,
                "position": np.asarray(missile.position, dtype=float).tolist(),
                "velocity": np.asarray(missile.velocity, dtype=float).tolist(),
                "is_alive": True,
            })
    for missile in aircraft.launched_missiles:
        if missile.is_alive:
            support.append({
                "id": missile.uid,
                "target_id": getattr(getattr(missile, "target", None), "uid", None),
                "position": np.asarray(missile.position, dtype=float).tolist(),
                "velocity": np.asarray(missile.velocity, dtype=float).tolist(),
                "is_alive": True,
            })
    return {
        "time": env.current_step * env.dt,
        "self_status": {
            "position": {
                "heading_deg": float(np.degrees(aircraft.get_heading()) % 360),
                "altitude_m": float(aircraft.get_altitude()),
            },
            "performance": {"speed_mps": float(aircraft.get_speed())},
        },
        "targets": targets,
        "incoming_missiles": incoming,
        "support_missiles": support,
    }


def scenario_case(scenario, index, pilot_a, pilot_b, seed):
    return {
        "episode_id": f"nn_{seed}_{index:05d}",
        "scenario_group": f"nn_{seed}_{index:05d}",
        "seed": seed + index,
        "pilots": {"A01": pilot_a, "B01": pilot_b},
        "scenario": scenario.as_dict(),
    }


def collect_case(
    case,
    models,
    output,
    history_steps=20,
    episode_seconds=120.0,
    required_skills=None,
    deadline_epoch=None,
    return_file_hashes=False,
):
    """Collect one duel, optionally retaining it only when a required skill occurs.

    Filtering is deliberately performed before Pandas/Parquet materialisation.  A
    rejected flight therefore incurs simulator and policy-inference work, but no
    compression or corpus I/O.  ``deadline_epoch`` is checked throughout the
    simulator loop and once more before any files are written.
    """
    from bvr_sim import BVR3DEnv

    episode_id = case["episode_id"]
    scenario = case["scenario"]
    required_skills = (
        frozenset(required_skills) if required_skills is not None else None
    )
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
    # Filtered collection can reject many attempts.  Reuse one tiny temporary
    # recorder directory per worker instead of creating an empty corpus log
    # directory for every rejected flight.
    simulator_log_dir = (
        output / "logs" / episode_id
        if required_skills is None
        else Path(tempfile.gettempdir()) / "bvr-rare-corpus-simulator" / str(os.getpid())
    )
    env = BVR3DEnv(config, logdir=str(simulator_log_dir))
    frames = {side: [] for side in SIDES}
    histories = {side: deque(maxlen=history_steps) for side in SIDES}
    tracks = {side: [] for side in SIDES}
    decisions = {side: [] for side in SIDES}
    managers = {side: SkillManager() for side in SIDES}
    active = {}
    skills = {}
    observed_skills = {side: set() for side in SIDES}
    rare_skill_counts = {side: Counter() for side in SIDES}
    first_rare = {}
    deadline_reached = False
    aircraft_eliminated = False

    def snapshot():
        for side, other in (("A01", "B01"), ("B01", "A01")):
            frame = observer_frame(env, side, other, RADAR_POLICY_OBSERVATION_SIZE)
            frames[side].append(frame)
            histories[side].append(frame)
            if len(histories[side]) < history_steps:
                padded = np.stack([frame] * (history_steps - len(histories[side])))
                histories[side] = deque(
                    [*padded, *histories[side]], maxlen=history_steps
                )
            row = {"episode_id": episode_id, "step": env.current_step,
                   "time_s": round(env.current_step * DT, 8)}
            for role, uid in (("observer", side), ("target", other)):
                aircraft = env.agents[uid]
                for name, value in zip(
                    ("x", "y", "z", "vx", "vy", "vz"),
                    [*aircraft.position, *aircraft.velocity], strict=True,
                ):
                    row[f"{role}_{name}"] = float(value)
                row[f"{role}_alive"] = bool(aircraft.is_alive)
                row[f"{role}_launches"] = len(aircraft.launched_missiles)
                row[f"{role}_missiles_remaining"] = int(aircraft.num_left_missiles)
                row[f"{role}_incoming_missiles"] = sum(
                    missile.is_alive for missile in aircraft.under_missiles
                )
            tracks[side].append(row)

    try:
        env.reset(seed=case["seed"])
        snapshot()
        max_steps = config["max_steps"]
        for step in range(max_steps):
            if deadline_epoch is not None and time() >= deadline_epoch:
                deadline_reached = True
                break
            if step % 10 == 0:
                for side, other in (("A01", "B01"), ("B01", "A01")):
                    pilot_id = case["pilots"][side]
                    name, parameters, _, _, raw = models[pilot_id].act(
                        np.stack(histories[side]), deterministic=True
                    )
                    observed_skills[side].add(name)
                    if required_skills is not None and name in required_skills:
                        rare_skill_counts[side][name] += 1
                        first_rare.setdefault(
                            f"{side}:{name}",
                            {"aircraft_id": side, "skill": name, "step": step,
                             "time_s": round(step * DT, 8)},
                        )
                    choice = (name, json.dumps(parameters, sort_keys=True))
                    if active.get(side) != choice:
                        skills[side] = managers[side].create_skill(name, parameters)
                        active[side] = choice
                    decisions[side].append({
                        "episode_id": episode_id, "aircraft_id": side,
                        "step": step, "time_s": round(step * DT, 8),
                        **skill_vector(models[pilot_id], name, parameters, raw),
                        "history_start_step": max(0, step - history_steps + 1),
                        "history_end_step": step,
                        "policy_history_sha256": hashlib.sha256(
                            np.asarray(histories[side], dtype="<f4").tobytes()
                        ).hexdigest(),
                    })
            actions = {}
            for side, other in (("A01", "B01"), ("B01", "A01")):
                guidance, _ = skills[side].execute(guidance_observation(env, side, other))
                actions[side] = env.act_manager.legacy_norm_campus_action(guidance, to_std1=True)
            env.step(actions)
            snapshot()
            if any(not env.agents[side].is_alive for side in SIDES):
                aircraft_eliminated = True
                break
    finally:
        env.close()

    if deadline_epoch is not None and time() >= deadline_epoch:
        deadline_reached = True
    matched_skills = sorted({name for counts in rare_skill_counts.values() for name in counts})
    saved = not deadline_reached and (
        required_skills is None or bool(matched_skills)
    )
    termination_reason = (
        "wall_clock_deadline"
        if deadline_reached
        else "aircraft_elimination"
        if aircraft_eliminated
        else "episode_limit"
    )
    record = {
        "episode_id": episode_id,
        "scenario_group": case["scenario_group"],
        "seed": case["seed"],
        "pilots": case["pilots"],
        "frames": len(tracks["A01"]),
        "duration_s": float(tracks["A01"][-1]["time_s"]),
        "scenario": scenario,
        "saved": saved,
        "discard_reason": None if saved else (
            "wall_clock_deadline" if deadline_reached else "no_required_skill"
        ),
        "termination_reason": termination_reason,
        "observed_skills": {
            side: sorted(names) for side, names in observed_skills.items()
        },
        "matched_required_skills": matched_skills,
        "required_skill_decisions": {
            side: dict(sorted(counts.items())) for side, counts in rare_skill_counts.items()
        },
        "first_required_skill_events": sorted(
            first_rare.values(), key=lambda item: (item["step"], item["aircraft_id"], item["skill"])
        ),
        "files": {},
    }
    if not saved:
        return record

    written = []
    for side in SIDES:
        observation = pd.DataFrame(
            frames[side], columns=observation_columns(RADAR_POLICY_OBSERVATION_SIZE)
        )
        key_frame = pd.DataFrame(tracks[side])[list(KEYS)]
        observation = pd.concat([key_frame.reset_index(drop=True), observation], axis=1)
        track = pd.DataFrame(tracks[side])
        decision = pd.DataFrame(decisions[side])
        directory = output / side
        directory.mkdir(parents=True, exist_ok=True)
        # One file per side keeps future grouped splits simple and preserves the
        # exact raw feature channels independently for both viewpoints.
        paths = (
            directory / "observations" / f"{episode_id}.parquet",
            directory / "tracks" / f"{episode_id}.parquet",
            directory / "target_decisions" / f"{episode_id}.parquet",
        )
        for path, frame in zip(paths, (observation, track, decision), strict=True):
            write_parquet(path, frame)
            written.append(path)
    if return_file_hashes:
        record["files"] = {
            path.relative_to(output).as_posix(): sha256(path) for path in written
        }
    return record


def generate(population, output, flights=100, seed=26110600, episode_seconds=120.0, workers=0):
    population = Path(population).resolve()
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Corpus output must be empty; choose a new directory")
    records = json.loads((population / "pilots.json").read_text(encoding="utf8"))["pilots"]
    records = [record for record in records if record.get("status") == "completed"]
    if len(records) != 10:
        raise ValueError("Expected exactly ten completed pilots")
    if type(workers) is not int or workers < 0:
        raise ValueError("workers must be a nonnegative integer")
    if workers == 0:
        workers = max(1, min(8, os.cpu_count() or 1))
    sampler = ScenarioSampler(seed)
    scenarios = sampler.sample_batch(flights)
    cases = []
    pilot_ids = [record["pilot_id"] for record in records]
    for index, scenario in enumerate(scenarios):
        cases.append(scenario_case(
            scenario, index, pilot_ids[index % 10], pilot_ids[(index // 10) % 10], seed
        ))
    output.mkdir(parents=True, exist_ok=True)
    episode_records = []
    classes, parameter_names = _skill_metadata()
    collection_started = perf_counter()
    if workers == 1:
        models = _load_models(population, records)
        for case in cases:
            print(f"Collecting {case['episode_id']}", flush=True)
            episode_records.append(collect_case(case, models, output, episode_seconds=episode_seconds))
    else:
        # Each worker owns its model cache and one simulator at a time.  Cases
        # write disjoint episode paths, so no shared simulator or writer lock is
        # needed and map() preserves the deterministic case order.
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_corpus_worker,
            initargs=(population, records, output, 20, episode_seconds),
        ) as executor:
            for case, record in zip(cases, executor.map(_collect_case_worker, cases, chunksize=1), strict=True):
                print(f"Collected {case['episode_id']}", flush=True)
                episode_records.append(record)
    collection_seconds = perf_counter() - collection_started
    write_parquet(output / "episodes.parquet", pd.DataFrame([
        {
            "episode_id": record["episode_id"],
            "scenario_group": record["scenario_group"],
            "seed": record["seed"],
            "pilot_A01": record["pilots"]["A01"],
            "pilot_B01": record["pilots"]["B01"],
            "frames": record["frames"],
            "duration_s": record["duration_s"],
        }
        for record in episode_records
    ]))
    config = {
        "schema_version": "nn-duels-radar-v1",
        "observation_size": RADAR_POLICY_OBSERVATION_SIZE,
        "sample_interval_s": DT,
        "decision_interval_s": 1.0,
        "history_steps": 20,
        "episode_limit_s": episode_seconds,
        "flights": flights,
        "pilots": pilot_ids,
        "skill_catalogue": classes,
        "parameter_names": parameter_names,
        "source_population": str(population),
        "collection_workers": workers,
        "collection_seconds": collection_seconds,
        "collection_flights_per_second": len(episode_records) / collection_seconds if collection_seconds else 0.0,
        "cases": cases,
        "episodes": episode_records,
    }
    write_json(output / "config.json", config)
    write_json(output / "skill_catalogue.json", {
        "version": SkillManager().skills[next(iter(classes))].version,
        "skills": SkillManager().describe_skills(),
        "classes": classes,
        "parameter_names": parameter_names,
    })
    write_json(output / "schema.json", {
        "schema_version": "nn-duels-radar-v1",
        "observation_columns": list(observation_columns(RADAR_POLICY_OBSERVATION_SIZE)),
        "features": observation_feature_schema(RADAR_POLICY_OBSERVATION_SIZE),
        "history": "Chronological 20 frames at 10 Hz; reset frame is repeated for left padding.",
        "decision_labels": {
            "skill_index": "catalogue index",
            "skill_one_hot": "one-hot vector in skill_catalogue.classes order",
            "parameters_json": "decoded public SkillManager parameters",
            "parameter_vector_json": "raw NN Gaussian output in parameter_names order",
        },
        "tracks": "Simulator-truth physical state retained for trajectory/maneuver targets.",
    })
    files = {p.relative_to(output).as_posix(): sha256(p)
             for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "manifest.json", {
        "complete": True, "schema_version": "nn-duels-radar-v1",
        "observation_size": RADAR_POLICY_OBSERVATION_SIZE, "episodes": len(episode_records),
        "physical_flights": len(episode_records), "perspective_episodes": len(episode_records) * 2,
        "collection_workers": workers,
        "collection_seconds": collection_seconds,
        "collection_flights_per_second": len(episode_records) / collection_seconds if collection_seconds else 0.0,
        "files": files,
    })
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flights", type=int, default=100)
    parser.add_argument("--seed", type=int, default=26110600)
    parser.add_argument("--episode-seconds", type=float, default=120.0)
    parser.add_argument(
        "--workers", type=int,
        default=int(os.getenv("BVR_CORPUS_WORKERS", "0")),
        help="parallel flight collectors; 0 selects a conservative maximum of eight",
    )
    args = parser.parse_args()
    generate(
        args.population, args.output, args.flights, args.seed,
        args.episode_seconds, args.workers,
    )


if __name__ == "__main__":
    main()
