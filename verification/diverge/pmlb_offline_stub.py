# Offline stand-in: reads the PMLB files already cached in Data/pmlb_classification.
import pathlib, pandas as pd
def fetch_data(name, return_X_y=True, local_cache_dir=None):
    df = pd.read_csv(pathlib.Path(local_cache_dir) / name / f"{name}.tsv.gz", sep="\t")
    return df.drop(columns="target").to_numpy(), df["target"].to_numpy()
