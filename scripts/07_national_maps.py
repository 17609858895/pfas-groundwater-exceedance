"""National 1-km exceedance-probability maps from the censored super learner.

Fits the super learner on all 1238 wells (stacking weights from network-grouped inner CV),
predicts exceedance curves for every CONUS cell at public- and domestic-supply depths, and
summarises area and a population proxy (2000 census density x 1 km2; not groundwater users).
"""
import json
import numpy as np
from joblib import Parallel, delayed
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from common import FEATURES, RES, ROOT, load
from censored_models import CensoredSuperLearner
from importlib import import_module

sl_mod = import_module("04_super_learner")
bench = import_module("03_censored_benchmark")
RAS = ROOT / "data_extracted" / "rasters"
MAPS = RES / "maps"
MAPS.mkdir(exist_ok=True)
# thresholds reported on the maps, per target (units: quotient of MCL, or ng/L)
MAP_THR = {"Q_reg": [0.25, 1.0], "PFOA": [4.0], "PFOS": [4.0], "sum_det": [1.0, 4.0, 30.0, 100.0]}


def inner(X, lo, groups):
    return StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, (lo > 0).astype(int), groups)


def main(targets=("Q_reg", "PFOA", "PFOS", "sum_det")):
    df = load()
    X, Z, groups = df[FEATURES].values, bench.privileged(df), df["network"].values
    grids = {s: np.load(RAS / f"inputs_{s}.npz") for s in ["public", "domestic"]}
    tok = {s: np.load(RAS / f"tokranov_prob_{s}.npz")["prob"] for s in ["public", "domestic"]}
    mask = np.isfinite(tok["public"]) & np.isfinite(tok["domestic"])
    pop = grids["public"]["popdensity2000"][mask].astype(float)  # people per km2 == per cell
    Xc = {s: np.column_stack([grids[s][f][mask] for f in FEATURES]).astype(float) for s in grids}
    # applicability domain: share of cells with any covariate outside the training 1-99 % range
    q1, q99 = np.nanpercentile(X, 1, axis=0), np.nanpercentile(X, 99, axis=0)
    rows, weights = [], {}
    for s in Xc:
        out = (Xc[s] < q1) | (Xc[s] > q99)
        rows.append(dict(target="AD", supply=s, threshold=np.nan, metric="share_cells_outside_1_99",
                         value=float(np.mean(out.any(axis=1)))))
    for target in targets:
        lo, hi = bench.bounds(df, target)
        thr = np.asarray(bench.THRESH[target], float)
        grid = np.unique(np.r_[thr, np.geomspace(thr.min(), thr.max(), 9)])
        sl = CensoredSuperLearner(sl_mod.library(2024), grid, inner).fit(X, lo, hi, Z, groups=groups)
        weights[target] = sl.weights_
        for s in Xc:
            chunks = np.array_split(Xc[s], 16)
            P = np.vstack(Parallel(n_jobs=8)(delayed(sl.exceed)(ch, np.asarray(MAP_THR[target], float))
                                             for ch in chunks))
            for j, c in enumerate(MAP_THR[target]):
                full = np.full(mask.shape, np.nan, np.float32)
                full[mask] = P[:, j]
                np.savez_compressed(MAPS / f"p_{target}_ge{c:g}_{s}.npz", p=full)
                p = P[:, j]
                rows += [dict(target=target, supply=s, threshold=c, metric=m, value=v) for m, v in [
                    ("area_km2_p>=0.5", float((p >= 0.5).sum())),
                    ("mean_p_area", float(p.mean())),
                    ("pop_proxy_p>=0.5", float(pop[p >= 0.5].sum())),
                    ("pop_weighted_mean_p", float((pop * p).sum() / pop.sum())),
                    ("expected_pop_proxy", float((pop * p).sum())),
                ]]
            print(target, s, "done", flush=True)
    for s in Xc:
        p = tok[s][mask]
        rows += [dict(target="Tokranov_detect", supply=s, threshold=np.nan, metric=m, value=v) for m, v in [
            ("area_km2_p>=0.5", float((p >= 0.5).sum())), ("mean_p_area", float(p.mean())),
            ("pop_proxy_p>=0.5", float(pop[p >= 0.5].sum())),
            ("pop_weighted_mean_p", float((pop * p).sum() / pop.sum())),
            ("expected_pop_proxy", float((pop * p).sum()))]]
    pd.DataFrame(rows).to_csv(RES / "national_map_summary.csv", index=False)
    json.dump(weights, open(RES / "national_sl_weights.json", "w"), indent=1)
    print(pd.DataFrame(rows).pivot_table(index=["target", "threshold", "supply"], columns="metric",
                                         values="value").round(3).to_string())


if __name__ == "__main__":
    main()
