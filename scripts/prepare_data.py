"""Stage user-downloaded public inputs; this command performs no network access."""
import argparse
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def copy_file(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    if source.resolve()==destination.resolve(): return
    if destination.exists(): raise FileExistsError(f'Refusing to overwrite {destination}')
    shutil.copyfile(source,destination)


def extract_named(archive,names,directory):
    with zipfile.ZipFile(archive) as z:
        for name in names:
            candidates=[x for x in z.namelist() if Path(x).name==name]
            if len(candidates)!=1: raise ValueError(f'Expected one {name}, found {len(candidates)}')
            dest=directory/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists(): raise FileExistsError(f'Refusing to overwrite {dest}')
            with z.open(candidates[0]) as src,dest.open('wb') as out:
                shutil.copyfileobj(src,out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--usgs-directory',type=Path,help='Directory containing env.csv, env_mdls.csv and wells.csv')
    p.add_argument('--model-archive',type=Path,help='Original national_pfas_gw ZIP from the USGS release')
    p.add_argument('--ucmr5-archive',type=Path,help='EPA UCMR5 occurrence-data ZIP')
    p.add_argument('--zcta-archive',type=Path,help='Census 2020 national ZCTA Gazetteer ZIP')
    a=p.parse_args()
    if not any(vars(a).values()): p.error('Supply at least one downloaded input location')
    if a.usgs_directory:
        for name in ['env.csv','env_mdls.csv','wells.csv']:
            copy_file(a.usgs_directory/name,ROOT/name)
    if a.model_archive:
        destination=ROOT/'national_pfas_gw.zip'
        copy_file(a.model_archive,destination)
        with zipfile.ZipFile(destination) as z:
            matches=[x for x in z.namelist() if Path(x).name.lower() in ['training_data.csv','training_data.xlsx']]
            if len(matches)!=1: raise ValueError('Expected exactly one training_data CSV or workbook')
            dest=ROOT/'data_extracted'/'training_data.csv'
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists(): raise FileExistsError(f'Refusing to overwrite {dest}')
            with z.open(matches[0]) as src:
                if matches[0].lower().endswith('.csv'):
                    with dest.open('wb') as out: shutil.copyfileobj(src,out)
                else:
                    import pandas as pd
                    pd.read_excel(src).to_csv(dest,index=False)
    if a.ucmr5_archive:
        extract_named(a.ucmr5_archive,['UCMR5_All.txt','UCMR5_AddtlDataElem.txt','UCMR5_ZIPCodes.txt'],ROOT/'external_data'/'UCMR5'/'extracted')
    if a.zcta_archive:
        extract_named(a.zcta_archive,['2020_Gaz_zcta_national.txt'],ROOT/'external_data'/'Census_ZCTA'/'extracted')
    print('Prepared the supplied public inputs locally. Raw inputs remain excluded from version control.')


if __name__=='__main__': main()
