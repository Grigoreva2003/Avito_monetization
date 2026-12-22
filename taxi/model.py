"""Exogenous offer field, empirical environment model and Bellman solver."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Orders:
    origin: np.ndarray
    destination: np.ndarray
    duration: np.ndarray
    distance: np.ndarray
    pickup_time: np.ndarray
    pickup_distance: np.ndarray
    fare: np.ndarray
    reward: np.ndarray


def load_config(path='configs/experiment.json'):
    c = json.loads(Path(path).read_text())
    groups = [set(range(*c[k])) for k in ('train_seeds', 'validation_seeds', 'test_seeds')]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError('Split seeds must be disjoint')
    if len(c['hour_profile']) * 60 != c['horizon']:
        raise ValueError('Hourly profile must cover horizon')
    return c


def catalogue(c):
    rows = []
    for z in range(3):
        for dest in range(3):
            for k, scale in enumerate(c['length_factors']):
                km = max(1, int(np.rint(c['ride_km'][z][dest] * scale)))
                minutes = max(1, int(np.rint(c['ride_minutes'][z][dest] * scale)))
                pickup = c['pickup_minutes'][z] + 2*k
                pickup_km = 1+k
                fare = round((c['fare_intercept'] + c['fare_per_ride_km']*km
                              + c['fare_per_ride_minute']*minutes)
                             * c['destination_pay_factors'][dest], 2)
                distance = km + pickup_km
                rows.append((z, dest, minutes+pickup, distance, pickup, pickup_km,
                             fare, round(fare-c['cost_per_km']*distance, 2)))
    arr = np.array(rows)
    return Orders(*(arr[:, i].astype(int if i < 6 else float) for i in range(8)))


def scenarios(c):
    for q in c['base_rates']:
        for ratio in c['demand_ratios']:
            yield f'q{q:.2f}_r{ratio}', q, ratio


def true_model(c, base_rate, ratio):
    # Center / outskirts ratio is exactly ratio at every hour.
    q = base_rate * np.array(c['hour_profile'])[:, None] * np.array([1, ratio**-0.5, 1/ratio])
    p = np.zeros((len(q), 3, 27))
    for z in range(3):
        p[:, z, z*9:(z+1)*9] = np.outer(c['destination_probabilities'][z], c['class_probabilities']).ravel()
    return q, p


def offer_field(seed, q, p, horizon):
    """One fixed random field for all policies; RNG never depends on decisions."""
    rng = np.random.default_rng(np.random.SeedSequence([20261222, int(seed)]))
    u = rng.random((horizon, 3, 2))
    hour = np.arange(horizon)//60
    present = u[:, :, 0] < q[hour]
    cumulative = np.cumsum(p[hour], axis=-1)
    cumulative[:, :, -1] = 1.0
    ids = np.sum(u[:, :, 1, None] >= cumulative, axis=-1).astype(np.int16)
    return np.where(present, ids, -1).astype(np.int16)


def collect_counts(c, q, p):
    """Training logs cover every zone-time cell (simulator instrumentation)."""
    hours = c['horizon']//60
    counts = np.zeros((hours, 3, 27), dtype=np.int64)
    for seed in range(*c['train_seeds']):
        field = offer_field(seed, q, p, c['horizon'])
        for hour in range(hours):
            for z in range(3):
                ids = field[hour*60:(hour+1)*60, z]
                counts[hour, z] += np.bincount(ids[ids >= 0], minlength=27)
    exposures = np.full((hours, 3), (c['train_seeds'][1]-c['train_seeds'][0])*60)
    return counts, exposures


def fit_model(counts, exposures, alpha, orders, pooled=False):
    if alpha < 0:
        raise ValueError('Negative smoothing')
    if pooled:
        counts = counts.sum(axis=1, keepdims=True)
        exposures = exposures.sum(axis=1, keepdims=True)
        prior = np.ones((1, len(orders.reward)))/len(orders.reward)
    else:
        prior = np.array([orders.origin == z for z in range(3)], dtype=float)
        prior /= prior.sum(axis=1, keepdims=True)
    arrivals = counts.sum(axis=-1)
    global_rate = arrivals.sum()/exposures.sum()
    q = (arrivals + alpha*global_rate)/(exposures+alpha)
    denom = arrivals[..., None]+alpha
    p = np.divide(counts+alpha*prior, denom,
                  out=np.broadcast_to(prior, counts.shape).copy(), where=denom > 0)
    if pooled:
        q = np.repeat(q, 3, axis=1)
        p = np.repeat(p, 3, axis=1)
    return q, p


def solve_dp(q, p, orders, horizon, budget):
    """V[h,l,z] before observing an offer; finite-horizon backward induction."""
    if not (np.all((q >= 0) & (q <= 1)) and np.all(p >= 0)
            and np.allclose(p.sum(axis=-1), 1)):
        raise ValueError('Invalid probabilities')
    if np.any(orders.duration < 1) or np.any(orders.distance < 1):
        raise ValueError('Orders must consume positive integer resources')
    v = np.zeros((horizon+1, budget+1, 3))
    for h in range(1, horizon+1):
        hour = (horizon-h)//60
        for z in range(3):
            wait = v[h-1, :, z]
            value = wait.copy()
            for oid in np.flatnonzero(p[hour, z]):
                tau, dist = orders.duration[oid], orders.distance[oid]
                if tau > h or dist > budget:
                    continue
                accept = orders.reward[oid] + v[h-tau, :budget+1-dist, orders.destination[oid]]
                value[dist:] += q[hour, z]*p[hour, z, oid]*np.maximum(accept-wait[dist:], 0)
            v[h, :, z] = value
    return v
