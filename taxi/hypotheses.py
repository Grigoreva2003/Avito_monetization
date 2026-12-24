"""Preregistered seed-clustered comparisons; no policy selection or simulation."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .experiment import write_json,write_csv


def aggregate(out):
    f=json.loads((out/'frozen.json').read_text())
    with (out/'test_episodes.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    values={(r['scenario'],r['method'],int(r['seed'])):float(r['reward']) for r in rows}
    sids=sorted({r['scenario'] for r in rows}); seeds=list(range(*f['config']['test_seeds']))
    rng=np.random.default_rng(24122027); result=[]
    for name,base,cells in [('H1','per_minute',sids),('H2','dp_no_zone',[s for s in sids if s.startswith('q0.30')])]:
        delta=np.array([[values[s,'dp',seed]-values[s,base,seed] for s in cells] for seed in seeds])
        diffs=delta.mean(axis=1)
        idx=rng.integers(0,len(seeds),size=(f['config']['bootstrap_repetitions'],len(seeds)))
        lo,hi=np.percentile(diffs[idx].mean(axis=1),[2.5,97.5])
        baseline=np.mean([values[s,base,seed] for seed in seeds for s in cells])
        result.append(dict(hypothesis=name,baseline=base,scenarios=len(cells),independent_seed_vectors=len(seeds),
           difference=float(diffs.mean()),difference_sd=float(diffs.std(ddof=1)),ci_low=float(lo),ci_high=float(hi),
           relative_percent=float(100*diffs.mean()/baseline),supported=bool(lo>0),split='test',
           interpretation='primary' if name=='H1' else 'secondary_descriptive'))
    write_json(out/'hypotheses.json',result);write_csv(out/'hypotheses.csv',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='results/v2');a=p.parse_args();aggregate(Path(a.output))
