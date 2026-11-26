import sys, pickle, numpy as np
sys.path.insert(0, "/home/claude/work/PILOT")
fp, fc, _ = pickle.load(open(sys.argv[1], "rb")); t = int(sys.argv[2])
a, b = fp.estimators_[t].tree_, fc.estimators_[t].tree_
def desc(n):
    return f"{n.kind} feat={n.feature} thr={n.threshold} coef={None if n.coefficients is None else np.round(n.coefficients,6)}"
def walk(x, y, path="root"):
    if x is None and y is None: return False
    if (x is None) != (y is None) or x.kind != y.kind or x.feature != y.feature or \
       (x.threshold is not None and abs(x.threshold - y.threshold) > 1e-9):
        print("FIRST STRUCTURAL DIFFERENCE at", path); print("  python:", desc(x) if x else None); print("  cpp   :", desc(y) if y else None); return True
    return walk(x.left, y.left, path + "/L") or walk(x.right, y.right, path + "/R")
def show(n, path="root", depth=0):
    if n is None: return
    print("  " * depth + path.split('/')[-1], desc(n)); show(n.left, path+"/L", depth+1); show(n.right, path+"/R", depth+1)
walk(a, b)
print("--- python tree"); show(a); print("--- cpp tree"); show(b)
