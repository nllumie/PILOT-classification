import pilot  # must load before xgboost/numpy on this machine
import pathlib
import joblib

from benchmark_config import UCI_DATASET_IDS, IGNORE_COLUMNS, LOGTRANSFORM_TARGET, IGNORE_PMLB
from benchmark_util import load_data

from pmlb import regression_dataset_names

# Paper excludes these: too large for the grid search
PMLB_EXCLUDE = {"1191", "1195", "1595"}

DATAFOLDER = pathlib.Path(__file__).parent / "Data"
DATAFOLDER.mkdir(exist_ok=True)

for repo_id in UCI_DATASET_IDS:
    filename = DATAFOLDER / f"uci_{repo_id}.pkl"
    if filename.exists():
        print(f"{filename.name} already exists, skipping")
        continue
    try:
        dataset = load_data(
            repo_id,
            ignore_feat=IGNORE_COLUMNS.get(repo_id),
            logtransform_target=(repo_id in LOGTRANSFORM_TARGET),
            use_download=False,
        )
    except Exception as e:
        print(f"FAILED uci_{repo_id}: {e}")
        continue
    print(f"Storing data in {filename}")
    joblib.dump(dataset, filename)

for repo_id in regression_dataset_names:
    numeric_id = repo_id.split("_")[0]
    if repo_id in IGNORE_PMLB or numeric_id in PMLB_EXCLUDE:
        print(f"Skipping {repo_id}")
        continue
    filename = DATAFOLDER / f"pmlb_{numeric_id}.pkl"
    if filename.exists():
        print(f"{filename.name} already exists, skipping")
        continue
    try:
        dataset = load_data(
            repo_id,
            ignore_feat=IGNORE_COLUMNS.get(repo_id),
            logtransform_target=(repo_id in LOGTRANSFORM_TARGET),
            use_download=False,
            kind="pmlb",
        )
    except Exception as e:
        print(f"FAILED pmlb_{numeric_id} ({repo_id}): {e}")
        continue
    print(f"Storing data in {filename}")
    joblib.dump(dataset, filename)

print("Download finished.")