"""National exceedance maps (full 1-km grid for the regulated quotient) and scenario summaries.

Full-resolution Q maps and seeded 5% Bernoulli cell summaries.
Use --ensemble coherent (primary) or censored (sensitivity); their outputs are separate.
Maps are regenerated for each selected ensemble.
"""
import argparse
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from common import FEATURES, RES, ROOT, load
from censored_models import CoherentSuperLearner, CensoredSuperLearner
from importlib import import_module

coh = import_module("12_coherent_super_learner")
bench = import_module("03_censored_benchmark")
RAS = ROOT / "data_extracted" / "rasters"
MAPS = RES / "maps"
MAPS.mkdir(exist_ok=True)
SCEN = {"Q_reg": [0.25, 1.0, 2.5], "PFOA": [4.0, 8.0, 14.0], "PFOS": [4.0, 13.0, 16.0],
        "sum_det": [1.0, 4.0, 30.0, 100.0]}
FULL = {"Q_reg": [0.25, 1.0]}
FRAC = 0.05


def inner(X, lo, groups):
    return StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, (lo > 0).astype(int), groups)


def predict(sl, X, c, n_chunks=48):
    return np.vstack(Parallel(n_jobs=3)(delayed(sl.exceed)(ch, c) for ch in np.array_split(X, n_chunks)))


def main(ensemble="coherent"):
    global MAPS
    suffix = "_sl2" if ensemble == "censored" else ""
    MAPS = RES / ("maps_sl2" if suffix else "maps")
    MAPS.mkdir(parents=True, exist_ok=True)
    df = load()
    X, Z, groups = df[FEATURES].values, bench.privileged(df), df["network"].values
    grids = {s: np.load(RAS / f"inputs_{s}.npz") for s in ["public", "domestic"]}
    tok = {s: np.load(RAS / f"tokranov_prob_{s}.npz")["prob"] for s in ["public", "domestic"]}
    mask = np.isfinite(tok["public"]) & np.isfinite(tok["domestic"])
    pop = np.nan_to_num(grids["public"]["popdensity2000"][mask].astype(float), nan=0.0)  # NaN cells: no population
    Xc = {s: np.column_stack([grids[s][f][mask] for f in FEATURES]).astype(float) for s in grids}
    rng = np.random.default_rng(2024)
    samp = rng.random(mask.sum()) < FRAC
    q1, q99 = np.nanpercentile(X, 1, axis=0), np.nanpercentile(X, 99, axis=0)
    rows, weights = [], {}
    for s in Xc:
        rows.append(dict(target="AD", supply=s, threshold=np.nan, metric="share_cells_outside_1_99",
                         value=float(np.mean(((Xc[s] < q1) | (Xc[s] > q99)).any(axis=1)))))
        p = tok[s][mask]
        rows += [dict(target="Tokranov_detect", supply=s, threshold=np.nan, metric=m, value=v) for m, v in [
            ("mean_p_area", float(p.mean())), ("area_km2_p>=0.5", float((p >= 0.5).sum())),
            ("pop_weighted_mean_p", float((pop * p).sum() / pop.sum())),
            ("expected_pop_proxy", float((pop * p).sum())), ("pop_proxy_p>=0.5", float(pop[p >= 0.5].sum()))]]
    for target, thr_s in SCEN.items():
        lo, hi = bench.bounds(df, target)
        thr = np.asarray(bench.THRESH[target], float)
        grid = np.unique(np.r_[thr, np.geomspace(thr.min(), thr.max(), 9), thr_s])
        sl = (CensoredSuperLearner(coh.sl2.library(2024), grid, inner) if suffix else CoherentSuperLearner(coh.full_library(2024, grid), grid, inner)).fit(X, lo, hi, Z, groups=groups)
        weights[target] = {k: float(v) for k, v in sl.weights_.items()}
        print(target, "weights", {k: round(v, 3) for k, v in sl.used_.items()}, flush=True)
        for s in Xc:
            full_thr = list(FULL.get(target, []))  # regenerate; never reuse another ensemble's map
            if full_thr:
                PF = predict(sl, Xc[s], np.asarray(full_thr, float))
                for j, c in enumerate(full_thr):
                    arr = np.full(mask.shape, np.nan, np.float32)
                    arr[mask] = PF[:, j]
                    np.savez_compressed(MAPS / f"p_{target}_ge{c:g}_{s}.npz", p=arr)
                print(target, s, "full-resolution maps written", flush=True)
            P = predict(sl, Xc[s][samp], np.asarray(thr_s, float), n_chunks=12)
            ps = pop[samp]
            for j, c in enumerate(thr_s):
                p = P[:, j]
                rows += [dict(target=target, supply=s, threshold=c, metric=m, value=v) for m, v in [
                    ("mean_p_area", float(p.mean())), ("area_km2_p>=0.5", float((p >= 0.5).sum() / FRAC)),
                    ("pop_weighted_mean_p", float((ps * p).sum() / ps.sum())),
                    ("expected_pop_proxy", float((ps * p).sum() / FRAC)),
                    ("pop_proxy_p>=0.5", float(ps[p >= 0.5].sum() / FRAC))]]
            print(target, s, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES / f"national_map_summary{suffix}.csv", index=False)
    json.dump(weights, open(RES / f"national_sl_weights{suffix}.json", "w"), indent=1)
    print(out.pivot_table(index=["target", "threshold", "supply"], columns="metric", values="value")
          .round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble", choices=["coherent", "censored"], default="coherent")
    main(parser.parse_args().ensemble)
