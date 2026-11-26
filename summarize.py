import pandas as pd

df = pd.read_csv("Output/reduced_run/results_10k.csv")
df["family"] = df.model.str.split(" - ").str[0]

# Mean R2 over the 5 folds for each configuration
per = df.groupby(["id", "family", "model"]).r2.mean().reset_index()

# Best configuration per dataset and family (tuned on the same folds, so optimistic)
best = per.loc[per.groupby(["id", "family"]).r2.idxmax()].copy()

# Relative R2 as in the paper: clip negatives to 0, divide by the best method per dataset
best["r2c"] = best.r2.clip(lower=0)
best["rel"] = best.r2c / best.groupby("id").r2c.transform("max")

summary = best.groupby("family").rel.agg(["mean", "std", "count"]).round(2)
print(summary.sort_values("mean", ascending=False))