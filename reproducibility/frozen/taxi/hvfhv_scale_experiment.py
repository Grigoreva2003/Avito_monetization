"""Freeze February selection before evaluating a March empirical environment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
from .hvfhv_data import digest,write_json
from .hvfhv_model import load_pools,draw_model_menus,solve_empirical_dp,make_fields,simulate_batch,presence,arrivals
ROOT=Path(__file__).resolve().parents[1]
METHODS=['all','per_minute','per_km','dp','dp_no_zone','dp_beta1']


def signature(c):
    h=hashlib.sha256(json.dumps(c,sort_keys=True).encode())
    for name in ['hvfhv_data.py','hvfhv_scale_data.py','hvfhv_model.py','hvfhv_scale_experiment.py']:h.update((ROOT/'taxi'/name).read_bytes())
    return h.hexdigest()


def save_csv(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def records(metrics,fields,scenario,k,method,split,index=0):
    return [dict(scenario=scenario,menu_size=k,method=method,split=split,seed=int(fields['replica'][i]),
        **{key:round(float(value[index,i]),8) for key,value in metrics.items()}) for i in range(len(fields['day']))]


def prepare(c,prepared,out):
    if (out/'frozen.json').exists():raise ValueError('Frozen run already exists; choose a fresh output directory')
    out.mkdir(parents=True,exist_ok=True);(out/'models').mkdir(exist_ok=True)
    t0=time.monotonic();jan=load_pools(prepared/'2024-01_pools.npz');feb=load_pools(prepared/'2024-02_pools.npz')
    mu=float(jan['counts'].mean());fields=make_fields(feb,c,2,c['validation_episodes'])
    full=draw_model_menus(jan,c);pooled=draw_model_menus(jan,c,True)
    tuning=[];validation=[];selected={};training=[]
    for scenario in c['arrival_scenarios']:
        q=arrivals(jan['counts'].mean(axis=0),mu,scenario,c['arrival_cap']);pr=presence(fields,feb,c,scenario,mu)
        for k in c['menu_sizes']:
            name=f"{scenario['name']}_k{k}";start=time.monotonic()
            v=solve_empirical_dp(full,q,c['horizon_minutes'],c['distance_budget_km'],k)
            vp=solve_empirical_dp(pooled,q.mean(axis=1,keepdims=True),c['horizon_minutes'],c['distance_budget_km'],k)
            np.savez_compressed(out/'models'/f'{name}.npz',full=v,pooled=vp)
            training.append(dict(scenario=scenario['name'],menu_size=k,model_initial_value=float(v[-1,-1,c['start_zone']]),pooled_initial_value=float(vp[-1,-1,0])))
            selected[name]={}
            for method,grid in [('per_minute',c['threshold_per_minute']),('per_km',c['threshold_per_km']),('dp',c['continuation_scales'])]:
                values=v if method=='dp' else None
                metrics=simulate_batch(fields,pr,c,k,method,grid,values)
                means=metrics['reward'].mean(axis=1);best=int(np.argmax(means));selected[name][method]=grid[best]
                for j,param in enumerate(grid):tuning.append(dict(scenario=scenario['name'],menu_size=k,method=method,parameter=param,mean_reward=float(means[j]),reward_sd=float(metrics['reward'][j].std(ddof=1)),n=len(fields['day'])))
                validation+=records(metrics,fields,scenario['name'],k,method,'validation',best)
            for method,param,values in [('all',0,None),('dp_no_zone',selected[name]['dp'],vp),('dp_beta1',1,v)]:
                metrics=simulate_batch(fields,pr,c,k,method,[param],values)
                validation+=records(metrics,fields,scenario['name'],k,method,'validation')
            print('PREPARE',name,'selected',selected[name],f'{time.monotonic()-start:.1f}s',flush=True)
    save_csv(out/'validation_tuning.csv',tuning);save_csv(out/'validation_episodes.csv',validation);save_csv(out/'training_values.csv',training)
    frozen=dict(config=c,source_sha256=signature(c),selected=selected,normalizer=mu,
      data_sha256={m:digest(prepared/f'{m}_pools.npz') for m in ['2024-01','2024-02']},
      model_sha256={p.name:digest(p) for p in (out/'models').glob('*.npz')},
      target_sha256=digest(prepared/'target_distribution.json'),python=platform.python_version(),numpy=np.__version__,prepare_seconds=time.monotonic()-t0,
      uncertainty='paired seed bootstrap conditional on fixed sampled trips; not population or causal uncertainty')
    write_json(out/'frozen.json',frozen);print('FROZEN',out/'frozen.json',flush=True)


def evaluate(c,prepared,out):
    if (out/'test_complete.json').exists() or (out/'test_episodes.csv').exists():raise ValueError('Test already evaluated; use a fresh directory for reproduction')
    f=json.loads((out/'frozen.json').read_text())
    if signature(c)!=f['source_sha256']:raise ValueError('Code or config changed after freeze')
    if digest(prepared/'target_distribution.json')!=f['target_sha256']:raise ValueError('Fixed distribution changed')
    for month,h in f['data_sha256'].items():
        if digest(prepared/f'{month}_pools.npz')!=h:raise ValueError('Training/validation data changed')
    for name,h in f['model_sha256'].items():
        if digest(out/'models'/name)!=h:raise ValueError('Frozen model changed')
    t0=time.monotonic();mar=load_pools(prepared/'2024-03_pools.npz');fields=make_fields(mar,c,3,c['test_episodes']);rows=[]
    # Save the first random menu for audit; these are synthetic offers from real rows.
    example=[]
    for z in range(len(c['boroughs'])):
        for j in range(c['max_menu_size']):
            example.append(dict(seed=0,minute=0,origin=c['boroughs'][z],candidate=j+1,source_row=int(fields['row_id'][0,0,z,j]),destination=c['boroughs'][int(fields['destination'][0,0,z,j])],pay_usd=float(fields['pay'][0,0,z,j]),duration_minutes=int(fields['duration'][0,0,z,j]),distance_km=float(fields['km'][0,0,z,j]),net_usd=float(fields['reward'][0,0,z,j])))
    save_csv(out/'random_offer_examples.csv',example)
    for scenario in c['arrival_scenarios']:
        pr=presence(fields,mar,c,scenario,f['normalizer'])
        for k in c['menu_sizes']:
            key=f"{scenario['name']}_k{k}";params=f['selected'][key]
            with np.load(out/'models'/f'{key}.npz') as a:v=a['full'];vp=a['pooled']
            for method in METHODS:
                param=params['dp'] if method=='dp_no_zone' else 1 if method=='dp_beta1' else params.get(method,0)
                values=vp if method=='dp_no_zone' else v if method in ['dp','dp_beta1'] else None
                result=simulate_batch(fields,pr,c,k,method,[param],values)
                rows+=records(result,fields,scenario['name'],k,method,'test')
            print('TEST',key,flush=True)
    save_csv(out/'test_episodes.csv',rows)
    write_json(out/'test_complete.json',dict(frozen_sha256=digest(out/'frozen.json'),test_pool_sha256=digest(prepared/'2024-03_pools.npz'),test_episodes_sha256=digest(out/'test_episodes.csv'),policy_episodes=len(rows),test_seconds=time.monotonic()-t0))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','evaluate']);p.add_argument('--config',default='configs/hvfhv_scale_100000.json');p.add_argument('--prepared',default='data/hvfhv_scale/n100000');p.add_argument('--output',default='results/hvfhv_scale/n100000');a=p.parse_args();c=json.loads(Path(a.config).read_text());globals()[a.stage](c,Path(a.prepared),Path(a.output))
if __name__=='__main__':main()
