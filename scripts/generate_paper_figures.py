"""Rebuild the ten publication figures and independent panels from existing results."""
import argparse
import subprocess
import sys
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding='utf-8')
ENTRIES=[
    'fig01_concept_data.py','fig02_classifier_benchmark.py','fig03_method.py',
    'fig04_covariates.py','fig05_threshold_responses.py','fig06_adjusted_associations.py',
    'fig07_atlas.py','fig08_external_calibration.py','fig09_external_transfer.py','fig10_model_sensitivity.py']

def run(name):
    command=[sys.executable]
    if name.startswith(('fig08','fig09')):
        command+=['-I']
    command += [str(ROOT/'scripts'/name)]
    env=os.environ.copy()
    env['PYTHONIOENCODING']='utf-8'
    if ARGS.subfigures_only:
        env['FIGURE_SUBFIGURES_ONLY']='1'
    p=subprocess.run(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    print(name+':\n'+p.stdout,flush=True)
    if p.returncode:
        raise RuntimeError(f'{name} failed ({p.returncode})')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--only',nargs='*',type=int)
    a.add_argument('--jobs',type=int,default=1)
    a.add_argument('--subfigures-only',action='store_true')
    args=a.parse_args()
    ARGS=args
    names=[n for i,n in enumerate(ENTRIES,1) if not args.only or i in args.only]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run,names))
