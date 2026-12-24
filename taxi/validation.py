"""Summarize validation alone; usable before any test fields are generated."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from .experiment import write_csv


def summarize_validation(out):
    groups=defaultdict(list)
    with (out/'validation_episodes.csv').open() as f:
        for row in csv.DictReader(f):
            if row['split']!='validation': raise ValueError('Expected validation only')
            groups[row['scenario'],row['method']].append(row)
    summary=[]
    for (sid,method),rows in sorted(groups.items()):
        entry={'split':'validation','scenario':sid,'method':method,'n':len(rows)}
        for metric in ['reward','waiting_share','distance_share','time_violation','distance_violation']:
            vals=np.array([float(r[metric]) for r in rows])
            entry[metric+'_mean']=float(vals.mean());entry[metric+'_sd']=float(vals.std(ddof=1))
            entry[metric+'_max']=float(vals.max())
        summary.append(entry)
    write_csv(out/'validation_summary.csv',summary)
    print('Validation-only summary:',out/'validation_summary.csv')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='results/v2');a=p.parse_args()
    summarize_validation(Path(a.output))
