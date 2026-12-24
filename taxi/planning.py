"""Empirical menu integration and finite-horizon Bellman recursion."""

import numpy as np


def arrivals(counts, normalizer, scenario, cap):
    q = np.full(np.shape(counts), scenario["base_rate"], dtype=float)
    if scenario["volume_scaled"]:
        q *= counts / normalizer
    return np.where(counts > 0, np.minimum(cap, q), 0.0)


def draw_model_menus(pools, config, pooled=False):
    """January-only Monte Carlo integration; sample complete records with count-weighted days."""
    hours = pools["counts"].shape[1]
    zone_count = 1 if pooled else pools["counts"].shape[2]
    shape = (hours, zone_count, config["model_menu_samples"], config["max_menu_size"])
    result = {
        k: np.empty(
            shape, dtype=np.int32 if k in ["duration", "distance", "destination"] else float
        )
        for k in ["duration", "distance", "destination", "reward"]
    }
    for hour in range(hours):
        for zone in range(zone_count):
            rng = np.random.default_rng(
                np.random.SeedSequence([config["model_seed"], int(pooled), hour, zone])
            )
            weight = (
                pools["counts"][:, hour, :] if pooled else pools["counts"][:, hour, zone : zone + 1]
            )
            flat = rng.choice(weight.size, size=shape[2:], p=weight.ravel() / weight.sum())
            day = flat // weight.shape[1]
            origin = flat % weight.shape[1] if pooled else np.full(shape[2:], zone)
            pool_length = pools["lengths"][day, hour, origin]
            sample_index = (rng.random(shape[2:]) * pool_length).astype(int)
            km = pools["km"][day, hour, origin, sample_index] + config["pickup_km"]
            result["duration"][hour, zone] = np.ceil(
                pools["minutes"][day, hour, origin, sample_index] + config["pickup_minutes"]
            ).astype(int)
            result["distance"][hour, zone] = np.ceil(km).astype(int)
            result["destination"][hour, zone] = (
                0 if pooled else pools["destination"][day, hour, origin, sample_index]
            )
            result["reward"][hour, zone] = (
                pools["pay"][day, hour, origin, sample_index] - config["cost_per_km_usd"] * km
            )
    return result


def solve_empirical_dp(menus, arrival_probability, horizon, budget, menu_size):
    """Return V[remaining_minutes, remaining_km, zone] in USD.

    menus has axes (hour, zone, sampled_menu, candidate). Probability has
    axes (hour, zone). Resources are integer units rounded up before planning.
    The recurrence visits smaller time states first; no policy-iteration loop
    is required. Invalid candidates have -infinity gain, so waiting stays feasible.
    """
    zone_count = arrival_probability.shape[1]
    values = np.zeros((horizon + 1, budget + 1, zone_count), dtype=float)
    budget_grid = np.arange(budget + 1)[None, None, :]
    for remaining_minutes in range(1, horizon + 1):
        hour = (horizon - remaining_minutes) // 60
        for zone in range(zone_count):
            duration = menus["duration"][hour, zone, :, :menu_size, None]
            distance = menus["distance"][hour, zone, :, :menu_size, None]
            destination = menus["destination"][hour, zone, :, :menu_size, None]
            wait = values[remaining_minutes - 1, :, zone]
            accept = (
                menus["reward"][hour, zone, :, :menu_size, None]
                + values[
                    np.maximum(0, remaining_minutes - duration),
                    np.maximum(0, budget_grid - distance),
                    destination,
                ]
            )
            gain = np.where(
                (duration <= remaining_minutes) & (distance <= budget_grid), accept - wait, -np.inf
            )
            values[remaining_minutes, :, zone] = wait + arrival_probability[
                hour, zone
            ] * np.maximum(0, gain.max(axis=1)).mean(axis=0)
    return values
