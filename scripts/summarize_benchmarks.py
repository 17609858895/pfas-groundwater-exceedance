"""Compute the finite eight-setting AUC/Brier tradeoff without running figure code."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'


def main():
    auc,brier={},{}
    for target in ['Q_reg','PFOA','PFOS','sum_det']:
        for scheme in ['network','random']:
            a=pd.read_csv(RES/f'cens_{target}_{scheme}_folds.csv')
            a=a[a.model.isin(['Clf-XGB','Subst-XGB','Hurdle-XGB'])]
            b=pd.read_csv(RES/f'cens2_{target}_{scheme}_folds.csv')
            b=b[b.model.isin(['Clf-CatBoost','Clf-Stack4'])]
            c=pd.read_csv(RES/f'sl3_{target}_{scheme}_folds.csv')
            data=pd.concat([a,b,c],ignore_index=True)
            per=data.groupby(['model','fold']).agg(AUC=('AUC','mean'),Brier=('Brier','mean')).groupby('model').mean()
            auc[f'{target}|{scheme}']=per.AUC
            brier[f'{target}|{scheme}']=per.Brier
    A,B=pd.DataFrame(auc),pd.DataFrame(brier)
    ra=A.max()-A
    rb=(B-B.min())/B.min()*100
    out=pd.DataFrame({'worst_AUC_regret':ra.max(axis=1),'mean_AUC_regret':ra.mean(axis=1),'worst_IBS_excess_pct':rb.max(axis=1),'mean_IBS_excess_pct':rb.mean(axis=1)})
    out.sort_values('worst_AUC_regret').to_csv(RES/'regret_auc_ibs_v3.csv')
    print(out.sort_values('worst_AUC_regret').round(4).to_string())


if __name__=='__main__': main()
