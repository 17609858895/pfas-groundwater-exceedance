"""Explicit stage runner. No stage downloads data or runs without being selected."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
STAGES={
 'build':[['01_build_dataset.py']],
 'binary':[['02_benchmark_classifiers.py']],
 'baselines':[['03_censored_benchmark.py'],['03b_strong_threshold_baselines.py']],
 'ensembles':[['04_super_learner.py'],['12_coherent_super_learner.py']],
 'associations':[['05_causal_dml.py'],['05b_causal_sensitivity.py']],
 'checks':[['09_summary_tables.py'],['11_framework_checks.py'],['summarize_benchmarks.py']],
 'rasters':[['06_cache_rasters.py']],
 'maps-censored':[['07b_national_maps_fast.py','--ensemble','censored']],
 'maps-coherent':[['07b_national_maps_fast.py','--ensemble','coherent']],
 'external-censored':[['10_ucmr5_validation.py','--map-directory','maps_sl2','--suffix','_sl2']],
 'external-coherent':[['10_ucmr5_validation.py']],
 'interpretation':[['08_interpretation.py']],
 'comparison':[['13_deployment_comparison.py']],
 'recalibration':[['14_occurrence_recalibration.py']],
 'location-shift':[['17_location_shift.py']],
 'threshold-maps':[['15_threshold_hotspots.py']],
 'single-index':[['16_single_index_external.py','maps'],['16_single_index_external.py','evaluate']],
 'shift-external':[['18_shift_external.py','calib'],['18_shift_external.py','evaluate']],
 'figures':[['generate_paper_figures.py']],
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list',action='store_true')
    p.add_argument('--stage',choices=STAGES,nargs='+')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.list:
        for stage,commands in STAGES.items(): print(stage+': '+ '; '.join(' '.join(c) for c in commands))
        return
    if not a.stage: p.error('Choose --list or --stage; full training is never implicit')
    for stage in a.stage:
        for command in STAGES[stage]:
            args=[sys.executable,str(ROOT/'scripts'/command[0]),*command[1:]]
            print(' '.join(args),flush=True)
            if not a.dry_run: subprocess.run(args,cwd=ROOT,check=True)


if __name__=='__main__': main()
