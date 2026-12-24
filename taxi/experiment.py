"""Freeze February selection before evaluating a March empirical environment."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
from .io import digest, write_json
from .io import load_pools
from .planning import draw_model_menus, solve_empirical_dp, arrivals
from .simulation import make_fields, simulate_batch, presence
from .provenance import legacy_signature, runtime_signature

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["all", "per_minute", "per_km", "dp", "dp_no_zone", "dp_beta1"]
from .io import save_csv


def records(metrics, fields, scenario, k, method, split, index=0):
    return [
        dict(
            scenario=scenario,
            menu_size=k,
            method=method,
            split=split,
            seed=int(fields["replica"][i]),
            **{key: round(float(value[index, i]), 8) for key, value in metrics.items()},
        )
        for i in range(len(fields["day"]))
    ]


def prepare(config, prepared, output, protocol="scale"):
    if (output / "frozen.json").exists():
        raise ValueError("Frozen run already exists; choose a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    started = time.monotonic()
    january = load_pools(prepared / "2024-01_pools.npz")
    february = load_pools(prepared / "2024-02_pools.npz")
    normalizer = float(january["counts"].mean())
    fields = make_fields(february, config, 2, config["validation_episodes"])
    full = draw_model_menus(january, config)
    pooled = draw_model_menus(january, config, True)
    tuning = []
    validation = []
    selected = {}
    training = []
    for scenario in config["arrival_scenarios"]:
        q = arrivals(january["counts"].mean(axis=0), normalizer, scenario, config["arrival_cap"])
        present = presence(fields, february, config, scenario, normalizer)
        for menu_size in config["menu_sizes"]:
            name = f"{scenario['name']}_k{menu_size}"
            start = time.monotonic()
            full_values = solve_empirical_dp(
                full, q, config["horizon_minutes"], config["distance_budget_km"], menu_size
            )
            pooled_values = solve_empirical_dp(
                pooled,
                q.mean(axis=1, keepdims=True),
                config["horizon_minutes"],
                config["distance_budget_km"],
                menu_size,
            )
            np.savez_compressed(
                output / "models" / f"{name}.npz", full=full_values, pooled=pooled_values
            )
            training.append(
                dict(
                    scenario=scenario["name"],
                    menu_size=menu_size,
                    model_initial_value=float(full_values[-1, -1, config["start_zone"]]),
                    pooled_initial_value=float(pooled_values[-1, -1, 0]),
                )
            )
            selected[name] = {}
            for method, grid in [
                ("per_minute", config["threshold_per_minute"]),
                ("per_km", config["threshold_per_km"]),
                ("dp", config["continuation_scales"]),
            ]:
                values = full_values if method == "dp" else None
                metrics = simulate_batch(fields, present, config, menu_size, method, grid, values)
                means = metrics["reward"].mean(axis=1)
                best = int(np.argmax(means))
                selected[name][method] = grid[best]
                for j, param in enumerate(grid):
                    tuning.append(
                        dict(
                            scenario=scenario["name"],
                            menu_size=menu_size,
                            method=method,
                            parameter=param,
                            mean_reward=float(means[j]),
                            reward_sd=float(metrics["reward"][j].std(ddof=1)),
                            n=len(fields["day"]),
                        )
                    )
                validation += records(
                    metrics, fields, scenario["name"], menu_size, method, "validation", best
                )
            for method, param, values in [
                ("all", 0, None),
                ("dp_no_zone", selected[name]["dp"], pooled_values),
                ("dp_beta1", 1, full_values),
            ]:
                metrics = simulate_batch(
                    fields, present, config, menu_size, method, [param], values
                )
                validation += records(
                    metrics, fields, scenario["name"], menu_size, method, "validation"
                )
            print(
                "PREPARE",
                name,
                "selected",
                selected[name],
                f"{time.monotonic() - start:.1f}s",
                flush=True,
            )
    save_csv(output / "validation_tuning.csv", tuning)
    save_csv(output / "validation_episodes.csv", validation)
    save_csv(output / "training_values.csv", training)
    frozen = dict(
        config=config,
        source_sha256=legacy_signature(config, protocol),
        runtime_sha256=runtime_signature(config),
        selected=selected,
        normalizer=normalizer,
        data_sha256={m: digest(prepared / f"{m}_pools.npz") for m in ["2024-01", "2024-02"]},
        model_sha256={p.name: digest(p) for p in (output / "models").glob("*.npz")},
        target_sha256=(
            digest(prepared / "target_distribution.json")
            if (prepared / "target_distribution.json").exists()
            else None
        ),
        python=platform.python_version(),
        numpy=np.__version__,
        prepare_seconds=time.monotonic() - started,
        uncertainty="paired seed bootstrap conditional on fixed sampled trips; not population or causal uncertainty",
    )
    write_json(output / "frozen.json", frozen)
    print("FROZEN", output / "frozen.json", flush=True)


def evaluate(config, prepared, output, protocol="scale"):
    if (output / "test_complete.json").exists() or (output / "test_episodes.csv").exists():
        raise ValueError("Test already evaluated; use a fresh directory for reproduction")
    frozen = json.loads((output / "frozen.json").read_text())
    if legacy_signature(config, protocol) != frozen["source_sha256"]:
        raise ValueError("Historical source or config changed")
    if frozen.get("runtime_sha256") != runtime_signature(config):
        raise ValueError("Runtime code changed or was not frozen; run prepare in a fresh directory")
    if (
        frozen.get("target_sha256") is not None
        and digest(prepared / "target_distribution.json") != frozen["target_sha256"]
    ):
        raise ValueError("Fixed distribution changed")
    for month, h in frozen["data_sha256"].items():
        if digest(prepared / f"{month}_pools.npz") != h:
            raise ValueError("Training/validation data changed")
    for name, h in frozen["model_sha256"].items():
        if digest(output / "models" / name) != h:
            raise ValueError("Frozen model changed")
    started = time.monotonic()
    march = load_pools(prepared / "2024-03_pools.npz")
    fields = make_fields(march, config, 3, config["test_episodes"])
    rows = []
    example = []
    for z in range(len(config["boroughs"])):
        for j in range(config["max_menu_size"]):
            example.append(
                dict(
                    seed=0,
                    minute=0,
                    origin=config["boroughs"][z],
                    candidate=j + 1,
                    source_row=int(fields["row_id"][0, 0, z, j]),
                    destination=config["boroughs"][int(fields["destination"][0, 0, z, j])],
                    pay_usd=float(fields["pay"][0, 0, z, j]),
                    duration_minutes=int(fields["duration"][0, 0, z, j]),
                    distance_km=float(fields["km"][0, 0, z, j]),
                    net_usd=float(fields["reward"][0, 0, z, j]),
                )
            )
    save_csv(output / "random_offer_examples.csv", example)
    for scenario in config["arrival_scenarios"]:
        present = presence(fields, march, config, scenario, frozen["normalizer"])
        for menu_size in config["menu_sizes"]:
            key = f"{scenario['name']}_k{menu_size}"
            params = frozen["selected"][key]
            with np.load(output / "models" / f"{key}.npz") as a:
                full_values = a["full"]
                pooled_values = a["pooled"]
            for method in METHODS:
                param = (
                    params["dp"]
                    if method == "dp_no_zone"
                    else 1 if method == "dp_beta1" else params.get(method, 0)
                )
                values = (
                    pooled_values
                    if method == "dp_no_zone"
                    else full_values if method in ["dp", "dp_beta1"] else None
                )
                result = simulate_batch(fields, present, config, menu_size, method, [param], values)
                rows += records(result, fields, scenario["name"], menu_size, method, "test")
            print("TEST", key, flush=True)
    save_csv(output / "test_episodes.csv", rows)
    write_json(
        output / "test_complete.json",
        dict(
            frozen_sha256=digest(output / "frozen.json"),
            test_pool_sha256=digest(prepared / "2024-03_pools.npz"),
            test_episodes_sha256=digest(output / "test_episodes.csv"),
            policy_episodes=len(rows),
            test_seconds=time.monotonic() - started,
        ),
    )
