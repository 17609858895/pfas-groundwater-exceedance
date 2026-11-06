"""External evaluation using UCMR 5 data accompanying the July 2026 EPA summary.

UCMR 5 minimum reporting levels for PFOA and PFOS are 4 ng/L, identical to the 2024 MCLs, so a
reported PFOA/PFOS value is itself an MCL-level exceedance. Systems are located by the ZIP codes
they serve (Census 2020 ZCTA internal points), projected to the USGS Albers grid of the national
maps. We compare the original detection map (Tokranov et al., 2024) with this study's
exceedance maps for two system-level outcomes:
  y_mcl : any sample with PFOA >= 4, PFOS >= 4, PFHxS >= 10 or PFNA >= 10 ng/L
  y_any : any of the 29 UCMR 5 PFAS reported (>= its MRL) -- the original validation target
Primary sample: systems whose sampled facilities are all groundwater (GW) without PFAS-specific
treatment reported. Run with python -I (reads downloaded files).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
UC = ROOT / "external_data" / "UCMR5" / "extracted"
ZC = ROOT / "external_data" / "Census_ZCTA" / "extracted" / "2020_Gaz_zcta_national.txt"
RAS = ROOT / "data_extracted" / "rasters"
MAPS = ROOT / "results" / "maps"
RES = ROOT / "results"
MCL_UGL = {"PFOA": 0.004, "PFOS": 0.004, "PFHxS": 0.010, "PFNA": 0.010}
PFAS_TREAT = {"GAC", "IEX", "NRO", "PAC", "MFL", "ROS", "NFL"}  # PFAS-capable treatment codes


def albers(lat, lon):
    """USA Contiguous Albers Equal Area Conic (USGS), NAD83/GRS80: lat0 23, lon0 -96, sp 29.5/45.5."""
    a, f = 6378137.0, 1 / 298.257222101
    e2 = 2 * f - f * f
    e = np.sqrt(e2)
    lat0, lon0, p1, p2 = np.radians([23.0, -96.0, 29.5, 45.5])

    def m(p):
        return np.cos(p) / np.sqrt(1 - e2 * np.sin(p) ** 2)

    def q(p):
        s = np.sin(p)
        return (1 - e2) * (s / (1 - e2 * s * s) - np.log((1 - e * s) / (1 + e * s)) / (2 * e))

    n = (m(p1) ** 2 - m(p2) ** 2) / (q(p2) - q(p1))
    C = m(p1) ** 2 + n * q(p1)
    rho0 = a * np.sqrt(C - n * q(lat0)) / n
    phi, lam = np.radians(lat), np.radians(lon)
    rho = a * np.sqrt(C - n * q(phi)) / n
    th = n * (lam - lon0)
    return rho * np.sin(th), rho0 - rho * np.cos(th)


def window_mean(arr, rows, cols, half=2):
    """Mean of finite cells in a (2*half+1)^2 km window around each (row, col)."""
    out = np.full(len(rows), np.nan)
    for i, (r, c) in enumerate(zip(rows, cols)):
        if r < 0 or c < 0 or r >= arr.shape[0] or c >= arr.shape[1]:
            continue
        w = arr[max(r - half, 0):r + half + 1, max(c - half, 0):c + half + 1]
        if np.isfinite(w).any():
            out[i] = np.nanmean(w)
    return out


def load_ucmr():
    d = pd.read_csv(UC / "UCMR5_All.txt", sep="\t", encoding="latin-1", dtype=str,
                    usecols=["PWSID", "Size", "FacilityID", "FacilityWaterType", "SampleEventCode",
                             "Contaminant", "AnalyticalResultsSign", "AnalyticalResultValue", "State"])
    d["v"] = pd.to_numeric(d.AnalyticalResultValue, errors="coerce")
    d["det"] = d.AnalyticalResultsSign.eq("=")
    pfas = d[d.Contaminant.ne("lithium")]
    reg = pfas[pfas.Contaminant.isin(MCL_UGL)]
    reg = reg.assign(exc=reg.det & (reg.v >= reg.Contaminant.map(MCL_UGL) - 1e-12))
    fac = pfas.groupby(["PWSID", "FacilityID"]).agg(
        water=("FacilityWaterType", "first"), size=("Size", "first"), state=("State", "first"),
        any_det=("det", "any"), n_events=("SampleEventCode", "nunique"))
    fac["mcl_exc"] = reg.groupby(["PWSID", "FacilityID"]).exc.any()
    fac["mcl_exc"] = fac["mcl_exc"].fillna(False)
    a = pd.read_csv(UC / "UCMR5_AddtlDataElem.txt", sep="\t", encoding="latin-1", dtype=str)
    tr = a[a.AdditionalDataElement.eq("PFASTreatment")]
    treated = tr[tr.Response.isin(PFAS_TREAT)].groupby(["PWSID", "FacilityID"]).size().index
    fac["pfas_treated"] = fac.index.isin(treated)
    return fac.reset_index()


def system_table(fac, waters=("GW",), drop_treated=True):
    f = fac.copy()
    f["ok"] = f.water.isin(waters) & (~f.pfas_treated if drop_treated else True)
    g = f.groupby("PWSID").agg(all_ok=("ok", "all"), size=("size", "first"), state=("state", "first"),
                               y_mcl=("mcl_exc", "any"), y_any=("any_det", "any"), n_fac=("FacilityID", "size"))
    return g[g.all_ok].drop(columns="all_ok")


def locate(systems):
    z = pd.read_csv(UC / "UCMR5_ZIPCodes.txt", sep="\t", dtype=str)
    gz = pd.read_csv(ZC, sep="\t", dtype={"GEOID": str})
    gz.columns = [c.strip() for c in gz.columns]
    x, y = albers(gz.INTPTLAT.values.astype(float), gz.INTPTLONG.values.astype(float))
    gz = gz.assign(x=x, y=y).set_index("GEOID")[["x", "y"]]
    z = z[z.PWSID.isin(systems.index)].join(gz, on="ZIPCODE").dropna()
    return z


def main(map_directory="maps", suffix=""):
    global MAPS
    MAPS = ROOT / "results" / map_directory
    hdr = json.load(open(RAS / "grid_header.json"))
    nrows, xll, yll, cs = int(hdr["nrows"]), hdr["xllcorner"], hdr["yllcorner"], hdr["cellsize"]
    maps = {
        "Detection (original)": np.load(RAS / "tokranov_prob_public.npz")["prob"],
        "P(Q>=0.25) (this study)": np.load(MAPS / "p_Q_reg_ge0.25_public.npz")["p"],
        "P(Q>=1) (this study)": np.load(MAPS / "p_Q_reg_ge1_public.npz")["p"],
    }
    fac = load_ucmr()
    print("facilities:", len(fac), fac.water.value_counts().to_dict(), "PFAS-treated:", int(fac.pfas_treated.sum()))
    rows, preds_out = [], {}
    configs = {"GW, untreated": (("GW",), True), "GW, all": (("GW",), False),
               "GW+GU, untreated": (("GW", "GU"), True)}
    for cname, (waters, drop) in configs.items():
        sysd = system_table(fac, waters, drop)
        z = locate(sysd)
        z["row"] = (nrows - 1 - np.floor((z.y - yll) / cs)).astype(int)
        z["col"] = np.floor((z.x - xll) / cs).astype(int)
        for mname, arr in maps.items():
            z[mname] = window_mean(arr, z.row.values, z.col.values)
        agg = z.groupby("PWSID")[list(maps)].mean()
        s = sysd.join(agg, how="inner").dropna(subset=list(maps))
        s = s[s.index.isin(z.PWSID)]
        if cname == "GW, untreated":
            preds_out = s
        for out in ["y_mcl", "y_any"]:
            y = s[out].astype(int).values
            for mname in maps:
                p = s[mname].values
                top = np.argsort(-p)[: max(1, int(0.1 * len(p)))]
                rows.append(dict(config=cname, outcome=out, map=mname, n=len(y), prevalence=y.mean(),
                                 AUC=roc_auc_score(y, p), PRAUC=average_precision_score(y, p),
                                 mean_pred=p.mean(), Brier=brier_score_loss(y, np.clip(p, 0, 1)),
                                 hit_rate_top10=y[top].mean(), lift_top10=y[top].mean() / y.mean()))
        print(cname, "systems:", len(s), "MCL-exceeding:", int(s.y_mcl.sum()), "any detect:", int(s.y_any.sum()),
              flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(RES / f"ucmr5_validation{suffix}.csv", index=False)
    preds_out.to_csv(RES / f"ucmr5_system_predictions{suffix}.csv")
    # bootstrap CI for the AUC difference (exceedance map - detection map) on y_mcl, primary sample
    s = preds_out
    y = s.y_mcl.astype(int).values
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            diffs.append(roc_auc_score(y[i], s["P(Q>=1) (this study)"].values[i])
                         - roc_auc_score(y[i], s["Detection (original)"].values[i]))
    print("AUC diff (P(Q>=1) - detection) on y_mcl: mean %.3f, 95%% CI [%.3f, %.3f]"
          % (np.mean(diffs), *np.percentile(diffs, [2.5, 97.5])))
    pd.set_option("display.width", 220)
    print(R.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--map-directory", choices=["maps", "maps_sl2"], default="maps")
    parser.add_argument("--suffix", choices=["", "_sl2"], default="")
    args = parser.parse_args()
    main(args.map_directory, args.suffix)
