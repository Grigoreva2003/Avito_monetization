"""Common random offers and resource-feasible online policy rollouts."""

import numpy as np
from .planning import arrivals


def make_fields(pools, config, month_number, replicas):
    """A policy-independent random field. First candidate is shared between K=1 and K=3."""
    days, hours, zones = pools["counts"].shape
    horizon = config["horizon_minutes"]
    menu_size = config["max_menu_size"]
    episode_count = days * replicas
    shape = (episode_count, horizon, zones, menu_size)
    fields = {
        key: np.zeros(
            shape,
            dtype=(
                np.int16
                if key in ["duration", "distance", "destination"]
                else np.int64 if key == "row_id" else float
            ),
        )
        for key in ["duration", "distance", "destination", "reward", "pay", "km", "row_id"]
    }
    fields["uniform"] = np.empty((episode_count, horizon, zones))
    fields["day"] = np.repeat(np.arange(days), replicas)
    fields["replica"] = np.tile(np.arange(replicas), days)
    for episode, (day, replica) in enumerate(zip(fields["day"], fields["replica"])):
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [config["simulation_seed"], month_number, int(day), int(replica)]
            )
        )
        fields["uniform"][episode] = rng.random((horizon, zones))
        uniform = rng.random((horizon, zones, menu_size))
        for hour in range(hours):
            minutes = slice(hour * 60, (hour + 1) * 60)
            for zone in range(zones):
                pool_length = pools["lengths"][day, hour, zone]
                if pool_length == 0:
                    continue
                sample_index = (uniform[minutes, zone] * pool_length).astype(int)
                km = pools["km"][day, hour, zone, sample_index] + config["pickup_km"]
                fields["duration"][episode, minutes, zone] = np.ceil(
                    pools["minutes"][day, hour, zone, sample_index] + config["pickup_minutes"]
                )
                fields["distance"][episode, minutes, zone] = np.ceil(km)
                fields["destination"][episode, minutes, zone] = pools["destination"][
                    day, hour, zone, sample_index
                ]
                fields["pay"][episode, minutes, zone] = pools["pay"][day, hour, zone, sample_index]
                fields["km"][episode, minutes, zone] = km
                fields["reward"][episode, minutes, zone] = (
                    fields["pay"][episode, minutes, zone] - config["cost_per_km_usd"] * km
                )
                fields["row_id"][episode, minutes, zone] = pools["row_id"][
                    day, hour, zone, sample_index
                ]
    return fields


def simulate_batch(fields, present, config, menu_size, method, parameters, values=None):
    """Roll out each parameter on the same policy-independent offer fields.

    Field axes: episode, minute, origin zone, candidate. Returned metric arrays
    have shape (parameter, episode). A rejection consumes one minute; acceptance
    advances by the rounded trip duration and moves to its destination.
    All methods use the same feasibility mask before selecting an action.
    """
    parameters_array = np.asarray(parameters, dtype=float)
    episode_count = len(fields["day"])
    parameter_count = len(parameters_array)
    batch_size = episode_count * parameter_count
    episode = np.tile(np.arange(episode_count), parameter_count)
    parameter = np.repeat(parameters_array, episode_count)
    horizon = config["horizon_minutes"]
    budget = config["distance_budget_km"]
    time = np.zeros(batch_size, dtype=int)
    remaining = np.full(batch_size, budget, dtype=int)
    zone = np.full(batch_size, config["start_zone"], dtype=int)
    metrics = {
        key: np.zeros(batch_size, dtype=float)
        for key in [
            "reward",
            "pay",
            "rides",
            "offers",
            "rejected",
            "waiting_minutes",
            "km",
            "pickup_minutes",
        ]
    }
    while True:
        active = np.flatnonzero(time < horizon)
        if not len(active):
            break
        episode_ids = episode[active]
        minute = time[active]
        current_zone = zone[active]
        offered = present[episode_ids, minute, current_zone]
        duration = fields["duration"][episode_ids, minute, current_zone, :menu_size]
        distance = fields["distance"][episode_ids, minute, current_zone, :menu_size]
        destination = fields["destination"][episode_ids, minute, current_zone, :menu_size]
        reward = fields["reward"][episode_ids, minute, current_zone, :menu_size]
        feasible = (
            offered[:, None]
            & (duration > 0)
            & (distance > 0)
            & (duration <= horizon - minute[:, None])
            & (distance <= remaining[active, None])
        )
        if values is not None:
            h = horizon - minute
            value_zone = np.zeros_like(current_zone) if values.shape[2] == 1 else current_zone
            value_destination = np.zeros_like(destination) if values.shape[2] == 1 else destination
            continuation = values[
                np.maximum(0, h[:, None] - duration),
                np.maximum(0, remaining[active, None] - distance),
                value_destination,
            ]
            wait = values[h - 1, remaining[active], value_zone]
            score = reward + parameter[active, None] * (continuation - wait[:, None])
            feasible &= score >= 0
        elif method == "per_minute":
            score = np.divide(
                reward, duration, out=np.full_like(reward, -np.inf), where=duration > 0
            )
            feasible &= score >= parameter[active, None]
        elif method == "per_km":
            score = np.divide(
                reward, distance, out=np.full_like(reward, -np.inf), where=distance > 0
            )
            feasible &= score >= parameter[active, None]
        elif method == "all":
            score = np.broadcast_to(-np.arange(menu_size), (len(active), menu_size))
        else:
            raise ValueError(method)
        score = np.where(feasible, score, -np.inf)
        choice = np.argmax(score, axis=1)
        take = feasible.any(axis=1)
        accepted = active[take]
        accepted_episode = episode_ids[take]
        accepted_minute = minute[take]
        accepted_zone = current_zone[take]
        accepted_candidate = choice[take]
        chosen = (accepted_episode, accepted_minute, accepted_zone, accepted_candidate)
        metrics["offers"][active] += offered
        metrics["rejected"][active] += offered & ~take
        metrics["waiting_minutes"][active[~take]] += 1
        time[active[~take]] += 1
        if len(accepted):
            time[accepted] += fields["duration"][chosen]
            remaining[accepted] -= fields["distance"][chosen]
            zone[accepted] = fields["destination"][chosen]
            for key in ["reward", "pay", "km"]:
                metrics[key][accepted] += fields[key][chosen]
            metrics["rides"][accepted] += 1
            metrics["pickup_minutes"][accepted] += config["pickup_minutes"]
    metrics["distance_rounded"] = budget - remaining
    metrics["passenger_minutes"] = horizon - metrics["waiting_minutes"] - metrics["pickup_minutes"]
    metrics["income_per_hour"] = metrics["reward"] / (horizon / 60)
    metrics["time_violation"] = np.maximum(time - horizon, 0)
    metrics["distance_violation"] = np.maximum(-remaining, 0)
    return {key: value.reshape(parameter_count, episode_count) for key, value in metrics.items()}


def presence(fields, pools, config, scenario, normalizer):
    probability = arrivals(pools["counts"], normalizer, scenario, config["arrival_cap"])
    day = fields["day"][:, None, None]
    hour = np.arange(config["horizon_minutes"])[None, :, None] // 60
    zone = np.arange(len(config["boroughs"]))[None, None, :]
    return fields["uniform"] < probability[day, hour, zone]
