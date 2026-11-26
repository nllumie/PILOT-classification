# Diff regenerated tables (tie rule TIE_TOL=1e-12) against the committed laptop tables.
import pandas as pd, numpy as np, sys
NEW = "/tmp/claude-0/-home-claude/22c71811-a83c-5354-ab0f-c073daecb8ff/scratchpad/regen/report_tables/final/"
OLD = "/tmp/claude-0/-home-claude/22c71811-a83c-5354-ab0f-c073daecb8ff/scratchpad/verify/data/report_tables/final/"
TABLES = ["T04_main_cv_stats_tuned", "T05_main_cv_stats_default", "T11_holdout_stats", "T12_benchmark_stats",
          "T06_tuning_effect", "T08_threshold_rule", "T09_pilot_vs_cart", "T13_ablation"]
for t in TABLES:
    o, n = pd.read_csv(OLD + t + ".csv"), pd.read_csv(NEW + t + ".csv")
    assert o.shape == n.shape, (t, o.shape, n.shape)
    keys = [c for c in o.columns if not pd.api.types.is_numeric_dtype(o[c]) and c != "W/T/L"]
    num = [c for c in o.columns if pd.api.types.is_numeric_dtype(o[c])]
    moved = []
    for i in range(len(o)):
        assert (o.loc[i, keys] == n.loc[i, keys]).all(), (t, i)
        ch = {}
        if o.loc[i, "W/T/L"] != n.loc[i, "W/T/L"]:
            ch["W/T/L"] = (o.loc[i, "W/T/L"], n.loc[i, "W/T/L"])
        for c in num:
            if not np.isclose(o.loc[i, c], n.loc[i, c], rtol=0, atol=1e-12):
                ch[c] = (o.loc[i, c], n.loc[i, c])
        if ch:
            moved.append((dict(o.loc[i, keys]), ch))
    print(f"{t}: {len(o)} rows, {len(moved)} moved")
    for k, ch in moved:
        print("   ", k, {c: f"{a} -> {b}" for c, (a, b) in ch.items()})
