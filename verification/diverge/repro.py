import sys, numpy as np
sys.path.insert(0, "/home/claude/work/PILOT")
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from experiments.classification.run_benchmark_v2 import load, make
name, seed, model, fold_want = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
X, y = load(name)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
    if fold != fold_want: continue
    fits = {}
    for b in ("python", "cpp"):
        m = make(model, seed, X.shape[1], b); m.fit(X[tr], y[tr]); fits[b] = m
        p = m.predict_proba(X[te])[:, 1]
        print(b, "AUC", roc_auc_score(y[te], p))
    fp = fits["python"].named_steps["model"] if hasattr(fits["python"], "named_steps") else fits["python"]
    fc = fits["cpp"].named_steps["model"] if hasattr(fits["cpp"], "named_steps") else fits["cpp"]
    Xte = X[te]
    if hasattr(fits["python"], "named_steps") and "imputer" in fits["python"].named_steps:
        Xte = fits["python"].named_steps["imputer"].transform(Xte)
    ndiff = 0
    for i, (ep, ec, fpi, fci) in enumerate(zip(fp.estimators_, fc.estimators_, fp.estimators_features_, fc.estimators_features_)):
        assert (fpi == fci).all()
        a = ep.predict_proba(Xte[:, fpi])[:, 1]; c = ec.predict_proba(Xte[:, fci])[:, 1]
        dmax = np.abs(a - c).max()
        if dmax > 1e-9:
            ndiff += 1
            print(f"tree {i}: max |p_py - p_cpp| = {dmax:.3g}")
    print("trees differing:", ndiff, "of", len(fp.estimators_))
    import pickle; pickle.dump((fp, fc, fpi), open(f"/tmp/claude-0/-home-claude/22c71811-a83c-5354-ab0f-c073daecb8ff/scratchpad/diverge/{name}_{seed}_{fold}.pkl", "wb"))
