"""Compare a fresh run against published results, excluding runtime metadata."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from taxi.experiment import signature

def main():
    p=argparse.ArgumentParser();p.add_argument('replica');p.add_argument('--reference',default='results/v2');p.add_argument('--receipt');a=p.parse_args()
    orig=Path(a.reference);replica=Path(a.replica)
    files=['validation_tuning.csv','validation_episodes.csv','test_episodes.csv','test_trajectories.csv','comparisons.csv','summary.csv','decision_examples.json','model_diagnostics.csv','oracle_consistency.csv']
    if (orig/'hypotheses.csv').exists():files += ['hypotheses.csv','validation_summary.csv']
    checks={name:(orig/name).read_bytes()==(replica/name).read_bytes() for name in files}
    f=json.loads((orig/'frozen.json').read_text());g=json.loads((replica/'frozen.json').read_text())
    checks['selected_parameters']=f['selected']==g['selected']
    checks['source_hash']=signature(f['config'])==f['source_sha256']==g['source_sha256']
    checks['model_archives']=f['model_sha256']==g['model_sha256']
    checks['model_files_intact']=all(hashlib.sha256((orig/'models'/n).read_bytes()).hexdigest()==v for n,v in f['model_sha256'].items())
    rows=list(csv.DictReader((orig/'test_episodes.csv').open()))
    checks['episode_count']=len(rows)==16200
    checks['resource_limits']=all(float(r['distance_violation'])==0 and float(r['time_violation'])==0 for r in rows)
    checks['time_accounting']=all(float(r['waiting_minutes'])+float(r['pickup_minutes'])+float(r['occupied_minutes'])==480 for r in rows)
    result={'passed':all(checks.values()),'checks':checks,'test_policy_episodes':len(rows),'source_sha256':f['source_sha256'],
      'note':'Same-seed reproduction checks repeatability, not independent evidence. Runtime metadata may differ.'}
    if a.receipt:Path(a.receipt).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
