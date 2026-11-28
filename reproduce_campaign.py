#!/usr/bin/env python3
"""Reproduce the four specified IC/BC studies in a fresh output directory."""
import argparse
import concurrent.futures
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
CASES=('thermal_ic','pressure_ic','fast_startup','independent_thermal_bc')
SEEDS=(150001,151001,152001,153001,154001)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=HERE/'archive_inputs')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError('Use a fresh output directory; existing results are not overwritten.')
    a.output.mkdir(parents=True,exist_ok=True)
    def one_case(case):
        base=[sys.executable,str(HERE/'code/run_extension.py'),'--archive',str(a.archive.resolve()),
              '--output',str(a.output.resolve()),'--case',case]
        tasks=[['--prepare']]+[['--seed',str(s)] for s in SEEDS]+[
            ['--refine',s] for s in ('spatial','temporal','combined')]
        logs=a.output/'execution_logs';logs.mkdir(exist_ok=True)
        for task in tasks:
            label='_'.join(t.lstrip('-') for t in task)
            with (logs/f'{case}_{label}.log').open('w') as f:
                subprocess.run(base+task,check=True,stdout=f,stderr=subprocess.STDOUT)
            print(case,label,'complete',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(one_case,CASES))
    subprocess.run([sys.executable,str(HERE/'analysis/analyze_campaign.py'),
                    '--results',str(a.output.resolve()),'--output',str(a.output.resolve()/'analysis')],check=True)


if __name__=='__main__':main()
