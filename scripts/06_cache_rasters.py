"""Cache the national 1-km input/output ASCII grids from the model archive as float32 .npz."""
import io
import zipfile
import numpy as np
import pandas as pd
from common import FEATURES, ROOT

OUT = ROOT / "data_extracted" / "rasters"
OUT.mkdir(parents=True, exist_ok=True)
Z = ROOT / "national_pfas_gw.zip"
BASE = "national_pfas_gw/"


def read_asc(z, name):
    with z.open(BASE + name) as f:
        header = {}
        for _ in range(6):
            k, v = f.readline().decode().split()
            header[k.lower()] = float(v)
        arr = pd.read_csv(f, sep=r"\s+", header=None, dtype=np.float32, engine="c").values
    arr[arr == header["nodata_value"]] = np.nan
    return arr, header


def main():
    z = zipfile.ZipFile(Z)
    for supply in ["Public", "Domestic"]:
        layers = {}
        for f in FEATURES:
            arr, hdr = read_asc(z, f"Inputs/{supply}_rasters/{f}.asc")
            layers[f] = arr
            print(supply, f, arr.shape, np.nanmin(arr), np.nanmax(arr), flush=True)
        np.savez_compressed(OUT / f"inputs_{supply.lower()}.npz", **layers)
        prob, _ = read_asc(z, f"Outputs/prob_{supply.lower()}.asc")
        np.savez_compressed(OUT / f"tokranov_prob_{supply.lower()}.npz", prob=prob)
    pd.Series(hdr).to_json(OUT / "grid_header.json")


if __name__ == "__main__":
    main()
