"""Inventory of nominal features in the 31 main-study datasets (brief item 4).

Sources (downloaded 21 Nov 2026 and kept in the repository):
  * PMLB: Data/pmlb_metadata/<name>.yaml, the per-dataset metadata.yaml of the PMLB
    repository (github.com/EpistasisLab/pmlb, datasets/<name>/metadata.yaml). A feature is
    nominal if its type is "categorical" or "nominal"; "binary", "ordinal" and "continuous"
    are left as they are; a "nominal" column with a single value (constant) is counted in
    nominal_constant and left as it is. Most of these files say "Reviewed by [your name here]", i.e. the
    types were assigned automatically and not checked by a person; the column `reviewed`
    records this.
  * OpenML: Data/openml_metadata/features_<id>.json (api/v1/json/data/features/<id>).
    Nominal features were one-hot encoded when the data were downloaded
    (download_openml_cc18.py), so nothing changes for them.
  * Pima (OpenML 37), banknote (UCI 267), breast cancer (scikit-learn): numeric only.

Writes
  report_tables/experiments/nominal_features.csv   one row per dataset
  report_tables/experiments/nominal_columns.csv    one row per nominal PMLB column
                                                   (column index in X, name, levels)

    python -m experiments.classification.nominal_features
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import yaml

from experiments.classification.run_main_v2 import STUDIES

PMLB_META = pathlib.Path("Data/pmlb_metadata")
OPENML_META = pathlib.Path("Data/openml_metadata")
PMLB_DATA = pathlib.Path("Data/pmlb_classification")
OUT = pathlib.Path("report_tables/experiments")
OPENML_ID = {"breast_w": 15, "credit_approval": 29, "credit_g": 31, "sick": 38, "pc4": 1049,
             "pc3": 1050, "kc1": 1067, "blood_transfusion_service_center": 1464, "ilpd": 1480,
             "ozone_level_8hr": 1487, "qsar_biodeg": 1494, "Bioresponse": 4134,
             "cylinder_bands": 6332, "dresses_sales": 23381, "Internet_Advertisements": 40978,
             "wilt": 40983}                  # from download_openml_cc18.py
NOMINAL_TYPES = {"categorical", "nominal"}


def pmlb_rows(name):
    meta = yaml.safe_load((PMLB_META / f"{name}.yaml").read_text())
    reviewed = "your name here" not in (PMLB_META / f"{name}.yaml").read_text().splitlines()[0]
    frame = pd.read_csv(PMLB_DATA / name / f"{name}.tsv.gz", sep="\t")
    features = [c for c in frame.columns if c != "target"]          # order of X in the loader
    types = {str(f["name"]): f["type"] for f in meta["features"]}   # spambase names are integers
    assert set(types) == set(features), f"{name}: metadata names differ from the data"
    cols = []
    for j, c in enumerate(features):
        if types[c] in NOMINAL_TYPES:
            cols.append({"dataset": name, "column": j, "name": c, "type": types[c],
                         "levels": int(frame[c].nunique())})
    counts = pd.Series(list(types.values())).value_counts().to_dict()
    real = [c for c in cols if c["levels"] >= 2]           # constant "nominal" columns are left as they are
    summary = {"dataset": name, "source": "PMLB", "features_raw": len(features),
               "nominal": len(real), "nominal_constant": len(cols) - len(real),
               "binary": counts.get("binary", 0),
               "ordinal": counts.get("ordinal", 0), "reviewed": reviewed,
               "encoding_v3": "integer codes, used as numbers" if real else "numeric",
               "encoding_v4": "one-hot (nominal), rest unchanged" if real else "unchanged"}
    return summary, cols


def openml_row(name, data_id):
    feats = json.loads((OPENML_META / f"features_{data_id}.json").read_text())["data_features"]["feature"]
    feats = [f for f in feats if f["is_target"] == "false" and f["is_ignore"] == "false"
             and f["is_row_identifier"] == "false"]
    nominal = sum(f["data_type"] == "nominal" for f in feats)
    return {"dataset": name, "source": f"OpenML {data_id}", "features_raw": len(feats),
            "nominal": nominal, "nominal_constant": 0, "binary": np.nan, "ordinal": np.nan, "reviewed": True,
            "encoding_v3": "one-hot at download" if nominal else "numeric",
            "encoding_v4": "unchanged"}


def main():
    rows, cols = [], []
    for name in STUDIES["v3"]["datasets"]:
        if name.startswith("openml_"):
            rows.append(openml_row(name, OPENML_ID[name[7:]]))
        elif name in ("main_pima", "main_banknote", "main_breast_cancer_wdbc"):
            src = {"main_pima": "OpenML 37", "main_banknote": "UCI 267",
                   "main_breast_cancer_wdbc": "scikit-learn"}[name]
            n = {"main_pima": 8, "main_banknote": 4, "main_breast_cancer_wdbc": 30}[name]
            if name == "main_pima":   # check against the OpenML metadata
                f = json.loads((OPENML_META / "features_37.json").read_text())["data_features"]["feature"]
                assert sum(x["data_type"] == "nominal" for x in f if x["is_target"] == "false") == 0
            rows.append({"dataset": name, "source": src, "features_raw": n, "nominal": 0, "nominal_constant": 0,
                         "binary": np.nan, "ordinal": np.nan, "reviewed": True,
                         "encoding_v3": "numeric", "encoding_v4": "unchanged"})
        else:
            r, c = pmlb_rows(name)
            rows.append(r)
            cols += c
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "nominal_features.csv", index=False)
    pd.DataFrame(cols).to_csv(OUT / "nominal_columns.csv", index=False)
    print(pd.DataFrame(rows).to_string())
    print(f"{len(cols)} nominal PMLB columns in "
          f"{pd.DataFrame(cols).dataset.nunique()} datasets")


if __name__ == "__main__":
    main()
