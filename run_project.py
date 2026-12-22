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
    p.add_argument('--output',default='.cache/reproduction',help='New directory; existing runs are never overwritten.')
    a=p.parse_args(); out=Path(a.output).resolve()
    if out.exists(): p.error(f'{out} already exists. Choose a new --output directory.')
    run('-m','unittest','discover','-s','tests','-v')
    run('-m','taxi.experiment','prepare','--output',out/'results')
    run('-m','taxi.experiment','evaluate','--output',out/'results')
    run('-m','taxi.analysis','--output',out/'results','--figures',out/'figures')
    run('scripts/build_report.py','--output',out/'results','--figures',out/'figures','--report',out/'report')
    print('Reproduction complete:',out)

if __name__=='__main__':main()
