"""Reproduce the complete numerical experiment in a fresh output directory."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent

def run(*args):
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='.cache/reproduction-v2',help='New directory; existing runs are never overwritten.')
    p.add_argument('--config',default='configs/experiment_v2.json')
    p.add_argument('--prepare-only',action='store_true',help='Produce train/validation and its summary without test access.')
    a=p.parse_args(); out=Path(a.output).resolve()
    if out.exists(): p.error(f'{out} already exists. Choose a new --output directory.')
    run('-m','unittest','discover','-s','tests','-v')
    run('-m','taxi.experiment','prepare','--config',a.config,'--output',out/'results')
    run('-m','taxi.validation','--output',out/'results')
    if a.prepare_only:
        print('Validation complete; test not generated:',out)
        return
    run('-m','taxi.experiment','evaluate','--config',a.config,'--output',out/'results')
    run('-m','taxi.analysis','--output',out/'results','--figures',out/'figures')
    import json
    if json.loads((out/'results/frozen.json').read_text())['config'].get('version')==2:
        run('-m','taxi.hypotheses','--output',out/'results')
    run('scripts/build_report.py','--output',out/'results','--figures',out/'figures','--report',out/'report')
    print('Reproduction complete:',out)

if __name__=='__main__':main()
