"""Two-stage protocol: validation selects parameters, then immutable test evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
from .model import load_config, catalogue, scenarios, true_model, offer_field, collect_counts, fit_model, solve_dp
from .simulation import Policy, simulate

ROOT = Path(__file__).resolve().parents[1]


def signature(config):
    paths = [ROOT/'taxi'/f for f in ('model.py','simulation.py','experiment.py')]
    h = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def write_csv(path, rows):
    rows = list(rows)
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def batch(fields, seeds, policy, c, scenario, split, trace=False):
    rows, trace_sum = [], None
    for field, seed in zip(fields, seeds):
        metrics, trajectory = simulate(field, policy, c['distance_budget'], c['start_zone'], trace)
        rows.append(dict(scenario=scenario, split=split, seed=seed, method=policy.name, **metrics))
        if trace:
            if trace_sum is None:
                trace_sum = np.zeros_like(trajectory)
            trace_sum += trajectory
    return rows, trace_sum/len(fields) if trace else None


def prepare(c, out):
    if (out/'frozen.json').exists():
        raise SystemExit('Frozen run already exists. Use a new --output directory to reproduce.')
    out.mkdir(parents=True, exist_ok=True)
    (out/'models').mkdir(exist_ok=True)
    o = catalogue(c)
    started = time.monotonic()
    manifest = dict(protocol_version=1, config=c, source_sha256=signature(c),
                    python=platform.python_version(), numpy=np.__version__, selected={},
                    comparisons=['all','per_minute','per_km','dp_no_zone'],
                    reference='oracle_dp', uncertainty='paired percentile bootstrap; all cells reported')
    tuning, validation, model_diagnostics = [], [], []
    for sid, rate, ratio in scenarios(c):
        print('PREPARE', sid, flush=True)
        q, p = true_model(c, rate, ratio)
        counts, exposures = collect_counts(c, q, p)
        np.savez_compressed(out/'models'/f'{sid}_counts.npz', counts=counts, exposures=exposures)
        seeds = list(range(*c['validation_seeds']))
        fields = [offer_field(s, q, p, c['horizon']) for s in seeds]
        selected = {}
        for name, grid in [('per_minute', c['threshold_per_minute']), ('per_km', c['threshold_per_km']),
                           ('dp', c['smoothing_strengths'])]:
            best_score, best_policy, best_param, best_rows = -np.inf, None, None, None
            for param in grid:
                if name == 'dp':
                    qhat, phat = fit_model(counts, exposures, param, o)
                    v = solve_dp(qhat, phat, o, c['horizon'], c['distance_budget'])
                    policy = Policy(name, o, values=v)
                else:
                    policy = Policy(name, o, threshold=param)
                rows, _ = batch(fields, seeds, policy, c, sid, 'validation')
                score = float(np.mean([r['reward'] for r in rows]))
                tuning.append(dict(scenario=sid, method=name, parameter=param, mean_reward=score,
                                   n=len(rows), split='validation'))
                # Tie-break: first (smallest) parameter in the preregistered grid.
                if score > best_score:
                    best_score, best_policy, best_param, best_rows = score, policy, param, rows
            selected[name] = best_param
            validation.extend(best_rows)
            if name == 'dp':
                np.savez_compressed(out/'models'/f'{sid}_dp.npz', values=best_policy.values)
                qhat, phat = fit_model(counts, exposures, best_param, o)
                model_diagnostics.append(dict(scenario=sid, q_mae=float(np.abs(qhat-q).mean()),
                    probability_total_variation=float(np.abs(phat-p).sum(axis=-1).mean()/2),
                    fitted_start_value=float(best_policy.values[c['horizon'], c['distance_budget'], c['start_zone']])))
        alpha = selected['dp']
        for name, model in [('dp_no_zone', fit_model(counts, exposures, alpha, o, pooled=True)),
                            ('oracle_dp', (q, p))]:
            v = solve_dp(*model, o, c['horizon'], c['distance_budget'])
            np.savez_compressed(out/'models'/f'{sid}_{name}.npz', values=v)
            rows, _ = batch(fields, seeds, Policy(name, o, values=v), c, sid, 'validation')
            validation.extend(rows)
        rows, _ = batch(fields, seeds, Policy('all', o), c, sid, 'validation')
        validation.extend(rows)
        manifest['selected'][sid] = selected
        print(sid, selected, flush=True)
    # Model file hashes pin the tables used on test, not just tuning settings.
    manifest['model_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((out/'models').glob('*.npz'))}
    manifest['prepare_seconds'] = time.monotonic()-started
    write_csv(out/'validation_tuning.csv', tuning)
    write_csv(out/'validation_episodes.csv', validation)
    write_csv(out/'model_diagnostics.csv', model_diagnostics)
    write_json(out/'frozen.json', manifest)
    print('FROZEN:', out/'frozen.json', 'test has not been generated', flush=True)


def evaluate(c, out):
    frozen_path = out/'frozen.json'
    manifest = json.loads(frozen_path.read_text())
    if manifest['source_sha256'] != signature(c) or manifest['config'] != c:
        raise SystemExit('Source/config changed since freezing; use a new run directory.')
    if (out/'test_complete.json').exists():
        raise SystemExit('Test already evaluated. Analyze saved outputs or reproduce in a new directory.')
    for name, digest in manifest['model_sha256'].items():
        if hashlib.sha256((out/'models'/name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f'Frozen model changed: {name}')
    started = time.monotonic()
    o = catalogue(c)
    rows, traces, examples = [], [], []
    for sid, rate, ratio in scenarios(c):
        print('TEST', sid, flush=True)
        q, p = true_model(c, rate, ratio)
        seeds = list(range(*c['test_seeds']))
        fields = [offer_field(s, q, p, c['horizon']) for s in seeds]
        params = manifest['selected'][sid]
        policies = [Policy('all', o), Policy('per_minute', o, params['per_minute']),
                    Policy('per_km', o, params['per_km'])]
        for name in ('dp','dp_no_zone','oracle_dp'):
            v = np.load(out/'models'/f'{sid}_{name}.npz')['values']
            policies.append(Policy(name, o, values=v))
        for policy in policies:
            metrics, trajectory = batch(fields, seeds, policy, c, sid, 'test', trace=True)
            rows.extend(metrics)
            for t, (reward, waiting, distance) in enumerate(trajectory):
                traces.append(dict(scenario=sid, method=policy.name, split='test', minute=t,
                                   reward=reward, waiting_minutes=waiting, distance=distance))
            if policy.name == 'dp' and sid == c['trace_scenario']:
                for example in c['decision_examples']:
                    z, dest, tier = example['origin'], example['destination'], example['tier']
                    h, l = example['minutes_left'], example['km_left']
                    oid = (z*3+dest)*3+tier
                    tau, d = int(o.duration[oid]), int(o.distance[oid])
                    wait = policy.values[h-1, l, z]
                    accept = o.reward[oid]+policy.values[h-tau, l-d, dest] if tau <= h and d <= l else None
                    examples.append(dict(**example, scenario=sid, reward=float(o.reward[oid]),
                                         duration=tau, distance=d, wait_value=float(wait),
                                         accept_value=float(accept) if accept is not None else None))
    write_csv(out/'test_episodes.csv', rows)
    write_csv(out/'test_trajectories.csv', traces)
    write_json(out/'decision_examples.json', examples)
    write_json(out/'test_complete.json', dict(frozen_sha256=hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
               source_sha256=signature(c), test_seconds=time.monotonic()-started,
               episodes=len(rows), scenarios=9, policies=6, independent_seeds_per_scenario=300))
    print('TEST COMPLETE', len(rows), 'policy-episodes', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare','evaluate'])
    parser.add_argument('--config', default='configs/experiment.json')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    c = load_config(args.config)
    (prepare if args.stage == 'prepare' else evaluate)(c, Path(args.output))


if __name__ == '__main__':
    main()
