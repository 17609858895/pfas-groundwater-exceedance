"""Compare the two deployed super learners: censored-only (v2 initial, *_sl2) and coherent (current).

External calibration on UCMR 5 (same 4857 systems), national summaries and map agreement.
Output: results/deployment_comparison.csv
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss, roc_auc_score
from common import RES

EXC, DET = "P(Q>=1) (this study)", "Detection (original)"
USERS = {"public": 107.0, "domestic": 37.3}  # millions, USGS 2010 totals
TOK = {"public": (58, 77), "domestic": (11, 18)}


def calib(y, p):
    lp = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    m = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    return m.params[1]


def ucmr(tag, f):
    s = pd.read_csv(f, dtype={"PWSID": str})
    y = s.y_mcl.astype(int).values
    single = s.n_fac.values == 1
    rows = []
    for name, col in [(f"{tag}", EXC), ("Detection map", DET)]:
        p = s[col].values
        rows.append(dict(model=name, AUC=roc_auc_score(y, p), Brier=brier_score_loss(y, p), slope=calib(y, p),
                         mean_pred=p.mean(), single_pred=p[single].mean(), single_obs=y[single].mean(),
                         single_Brier=brier_score_loss(y[single], p[single]),
                         single_OE=y[single].sum() / p[single].sum(), expected_per_well=p.sum(),
                         expected_all_fac=(1 - (1 - p) ** s.n_fac.values).sum(), observed=y.sum()))
    return rows


def national(tag, f):
    s = pd.read_csv(f)
    g = lambda t, sup, m, c=None: s[(s.target == t) & (s.supply == sup) & (s.metric == m) &
                                    (np.isclose(s.threshold, c) if c is not None else s.threshold.isna())].value.iloc[0]
    out = dict(model=tag)
    for sup in ("public", "domestic"):
        out[f"area_mean_Q1_{sup}"] = g("Q_reg", sup, "mean_p_area", 1.0)
        out[f"popw_Q1_{sup}"] = g("Q_reg", sup, "pop_weighted_mean_p", 1.0)
        out[f"people_Q1_{sup}_M"] = USERS[sup] * out[f"popw_Q1_{sup}"]
        ratio = out[f"popw_Q1_{sup}"] / g("Tokranov_detect", sup, "pop_weighted_mean_p")
        out[f"ratio_{sup}"] = ratio
        out[f"rangeB_{sup}"] = (TOK[sup][0] * ratio, TOK[sup][1] * ratio)
    out["people_Q1_total_M"] = out["people_Q1_public_M"] + out["people_Q1_domestic_M"]
    out["rangeB_total_M"] = (out["rangeB_public"][0] + out["rangeB_domestic"][0],
                             out["rangeB_public"][1] + out["rangeB_domestic"][1])
    for t, c in [("PFOA", 4.0), ("PFOS", 4.0), ("sum_det", 30.0), ("sum_det", 100.0), ("Q_reg", 2.5)]:
        out[f"area_mean_{t}_{c:g}_public"] = g(t, "public", "mean_p_area", c)
    return out


def maps():
    new = np.load(RES / "maps" / "p_Q_reg_ge1_public.npz")["p"]
    old = np.load(RES / "maps_sl2" / "p_Q_reg_ge1_public.npz")["p"]
    det = np.load(RES.parent / "data_extracted" / "rasters" / "tokranov_prob_public.npz")["prob"]
    ok = np.isfinite(new) & np.isfinite(old) & np.isfinite(det)
    a, b, d = new[ok], old[ok], det[ok]
    return dict(r_new_old=np.corrcoef(a, b)[0, 1], mad_new_old=np.mean(np.abs(a - b)),
                hot_agree=np.mean((a >= 0.25) == (b >= 0.25)), hot_new=np.mean(a >= 0.25), hot_old=np.mean(b >= 0.25),
                r_new_det=np.corrcoef(a, d)[0, 1], share_hi_det_hot_new=np.mean(a[d >= 0.5] >= 0.25),
                share_hi_det_hot_old=np.mean(b[d >= 0.5] >= 0.25))


def main():
    u = pd.DataFrame(ucmr("Coherent SL", RES / "ucmr5_system_predictions.csv")
                     + ucmr("Censored SL", RES / "ucmr5_system_predictions_sl2.csv")[:1])
    n = pd.DataFrame([national("Coherent SL", RES / "national_map_summary.csv"),
                      national("Censored SL", RES / "national_map_summary_sl2.csv")])
    m = maps()
    print(u.round(3).to_string(index=False))
    print(n.T.to_string())
    print({k: round(v, 3) for k, v in m.items()})
    u.to_csv(RES / "deployment_comparison.csv", index=False)
    n.to_csv(RES / "deployment_comparison_national.csv", index=False)
    pd.Series(m).to_csv(RES / "deployment_comparison_maps.csv")


if __name__ == "__main__":
    main()
