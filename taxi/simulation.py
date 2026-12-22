"""Policy observations contain current offer and state, never future offers."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Observation:
    minutes_left: int
    km_left: int
    zone: int
    order_id: int


class Policy:
    def __init__(self, name, orders, threshold=0, values=None):
        self.name, self.orders, self.threshold, self.values = name, orders, threshold, values

    def accept(self, obs):
        h, l, z, oid = obs.minutes_left, obs.km_left, obs.zone, obs.order_id
        o = self.orders
        tau, d = int(o.duration[oid]), int(o.distance[oid])
        if tau > h or d > l:
            return False
        if self.values is not None:
            return o.reward[oid]+self.values[h-tau, l-d, o.destination[oid]] >= self.values[h-1, l, z]
        if self.name == 'all':
            return True
        if self.name == 'per_minute':
            return o.reward[oid]/tau >= self.threshold
        if self.name == 'per_km':
            return o.reward[oid]/d >= self.threshold
        raise ValueError(self.name)


def simulate(field, policy, budget=200, start_zone=0, trace=False):
    horizon = len(field)
    t, l, z = 0, budget, start_zone
    reward = fare = 0.
    accepted = offered = rejected = infeasible = pickup = waiting = pickup_km = 0
    trajectory = np.zeros((horizon+1, 3)) if trace else None
    o = policy.orders
    while t < horizon:
        oid = int(field[t, z])
        if oid >= 0:
            offered += 1
            feasible = o.duration[oid] <= horizon-t and o.distance[oid] <= l
            infeasible += not feasible
            take = policy.accept(Observation(horizon-t, l, z, oid))
            if take and not feasible:
                raise AssertionError('Policy exceeded resources')
        else:
            take = False
        if take:
            dt, d = int(o.duration[oid]), int(o.distance[oid])
            if trace:
                trajectory[t+1:t+dt] = [reward, waiting, budget-l]
            t += dt
            l -= d
            reward += float(o.reward[oid])
            fare += float(o.fare[oid])
            z = int(o.destination[oid])
            pickup += int(o.pickup_time[oid])
            pickup_km += int(o.pickup_distance[oid])
            accepted += 1
        else:
            rejected += oid >= 0
            t += 1
            waiting += 1
        if trace:
            trajectory[t] = [reward, waiting, budget-l]
    result = dict(reward=round(reward, 8), fare=round(fare, 8), income_per_hour=reward/(horizon/60),
                  rides=accepted, offers=offered, rejected=rejected, infeasible=infeasible,
                  waiting_minutes=waiting, waiting_share=waiting/horizon,
                  pickup_minutes=pickup, pickup_share=pickup/horizon,
                  occupied_minutes=horizon-waiting-pickup,
                  distance=budget-l, pickup_distance=pickup_km,
                  distance_share=(budget-l)/budget if budget else 0.,
                  time_violation=max(t-horizon, 0), distance_violation=max(-l, 0), end_zone=z)
    return result, trajectory
