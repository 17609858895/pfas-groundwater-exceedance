"""Build the well-level analysis table from the USGS P93RXTKJ release.

One row per well (1238). Predictors are the 8 national-raster covariates used by
Tokranov et al. (2024); auxiliary (training-only) tracers are tritium and
co-contaminants. PFAS concentrations are stored as censoring intervals
[lower, upper] in ng/L using the sample-specific MDL for non-detects.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

PFAS = ['PFBA', 'PFPeA', 'PFHxA', 'PFHpA', 'PFOA', 'PFNA', 'PFDA', 'PFUnA', 'PFDoA',
        'PFTrDA', 'PFTeDA', 'PFBS', 'PFPeS', 'PFHxS', 'PFHpS', 'PFOS', 'PFNS', 'PFDS',
        'PFOSA', 'N_MeFOSAA', 'N_EtFOSAA', '4_2_FTS', '6_2_FTS', '8_2_FTS', 'HFPO_DA',
        'ADONA', '11Cl_PF3OUdS', '9Cl_PF3ONS']
FEATURES = ["depth_m", "popdensity2000", "n_sep2010", "dist_pfas_sites",
            "nwalt2002_pcturb", "dtw_m", "rech48_mmyr", "avg_clay"]
# 2024 EPA NPDWR single-compound MCLs (ng/L); HI uses health-based water concentrations
MCL = {"PFOA": 4.0, "PFOS": 4.0, "PFHxS": 10.0, "PFNA": 10.0, "HFPO_DA": 10.0}
HI_HBWC = {"PFHxS": 10.0, "PFNA": 10.0, "HFPO_DA": 10.0, "PFBS": 2000.0}
SHORT = ['PFBA', 'PFPeA', 'PFHxA', 'PFBS', 'PFPeS']
LONG = ['PFHpA', 'PFOA', 'PFNA', 'PFDA', 'PFUnA', 'PFHxS', 'PFHpS', 'PFOS']
WW_TRACERS = ['CARBAMAZM', 'SULMOXAZL', 'MEPROBAMT', 'DMXNTHN']
VOCS = ['BDCM_THM', 'BR3_THM', 'DBCM_THM', 'CL3_THM', 'PCE', 'P11DCLETHA', 'P11DCLETHE',
        'P111TCLETH', 'P12DICLPRO', 'T12DCLETHE', 'TCE', 'HCFC_22', 'C12DCETHEN',
        'P123TCP', 'MTBE']


def main():
    env = pd.read_csv(ROOT / "env.csv", low_memory=False).set_index("WELL_ID")
    mdl = pd.read_csv(ROOT / "env_mdls.csv").set_index("WELL_ID")
    wells = pd.read_csv(ROOT / "wells.csv").set_index("WELL_ID")
    train = (pd.read_csv(ROOT / "data_extracted" / "training_data.csv")
             .iloc[:, :11].dropna(subset=["well_id"]).set_index("well_id"))
    ids = wells.index
    df = train.reindex(ids)[FEATURES + ["pfas_sum"]].copy()
    df["pfas_sum"] = df["pfas_sum"].astype(int)

    # Site descriptors (grouping / auxiliary, not national predictors)
    df["water_use"] = wells["WATER_USE"]
    df["network"] = wells["WELL_NETWORK"]
    df["aquifer"] = wells["PRINCIPAL_AQUIFER"]
    df["state"] = wells["STATE"]
    df["year"] = env["DATE"].reindex(ids).str[-4:].astype(int)
    tu = pd.to_numeric(wells["TRITIUM_TU"], errors="coerce")
    df["tritium_tu"] = tu
    df["trit_cat"] = wells["TRITIUM_CATEGORY"].replace("No data", np.nan)

    # Censoring intervals per PFAS: detects are exact, non-detects are [0, MDL]
    for a in PFAS:
        v = pd.to_numeric(env[a + "_VAL"].reindex(ids), errors="coerce")
        rmk = env[a + "_RMK"].reindex(ids).astype(str)
        m = pd.to_numeric(mdl[a + "_MDL"].reindex(ids), errors="coerce")
        nodata = rmk.eq("No data") | v.isna()
        det = (~rmk.eq("<")) & (~nodata)
        df[a + "_det"] = np.where(nodata, np.nan, det.astype(float))
        df[a + "_lo"] = np.where(nodata, np.nan, np.where(det, v, 0.0))
        df[a + "_hi"] = np.where(nodata, np.nan, np.where(det, v, m.fillna(v)))

    detv = lambda a: df[a + "_lo"].fillna(0.0)
    df["n_detected"] = sum((df[a + "_det"] == 1).astype(int) for a in PFAS)
    df["sum_lo"] = sum(detv(a) for a in PFAS)
    df["mcl_any"] = np.any([detv(a).values >= t for a, t in MCL.items()], axis=0).astype(int)
    df["hazard_index"] = sum(detv(a) / h for a, h in HI_HBWC.items())
    df["regulatory_exceed"] = ((df["mcl_any"] == 1) | (df["hazard_index"] >= 1)).astype(int)
    df["short_det"] = np.any([(df[a + "_det"] == 1).values for a in SHORT], axis=0).astype(int)
    df["long_det"] = np.any([(df[a + "_det"] == 1).values for a in LONG], axis=0).astype(int)

    # Co-contaminant tracers (privileged / training-only information)
    for grp, names in [("ww", WW_TRACERS), ("voc", VOCS)]:
        dets = []
        for a in names:
            v = pd.to_numeric(env[a + "_VAL"].reindex(ids), errors="coerce")
            rmk = env[a + "_RMK"].reindex(ids).astype(str)
            nodata = rmk.eq("No data") | v.isna()
            dets.append(np.where(nodata, np.nan, (~rmk.eq("<")).astype(float)))
        arr = np.vstack(dets)
        df[grp + "_measured"] = (~np.isnan(arr)).any(0).astype(int)
        df[grp + "_ndet"] = np.where(df[grp + "_measured"] == 1, np.nansum(arr, 0), np.nan)

    df.index.name = "well_id"
    df.to_csv(OUT / "analysis_table.csv")
    summ = {
        "wells": len(df), "pfas_detect": int(df.pfas_sum.sum()),
        "mcl_any": int(df.mcl_any.sum()), "regulatory_exceed": int(df.regulatory_exceed.sum()),
        "PFOA>=4": int((detv("PFOA") >= 4).sum()), "PFOS>=4": int((detv("PFOS") >= 4).sum()),
        "short_det": int(df.short_det.sum()), "long_det": int(df.long_det.sum()),
        "tritium_known": int(df.trit_cat.notna().sum()),
        "ww_measured": int(df.ww_measured.sum()), "voc_measured": int(df.voc_measured.sum()),
        "networks": df.network.nunique(), "aquifers": df.aquifer.nunique(),
        "feature_missing_rows": int(df[FEATURES].isna().any(axis=1).sum()),
    }
    print(pd.Series(summ).to_string())
    print(pd.crosstab(df.trit_cat, df.pfas_sum, normalize="index").round(3))
    print(pd.crosstab(df.trit_cat, df.regulatory_exceed, normalize="index").round(3))


if __name__ == "__main__":
    main()
