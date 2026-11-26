"""Compile the C++ tree (cpp/pilot_cls.cpp) into a shared library.

    python -m pilot_classification.build_cpp            # first compiler found
    python -m pilot_classification.build_cpp --compiler zig

Compilers tried in order (or the one given with --compiler):
  * g++   (Linux, or MinGW-w64 on Windows)
  * cl    (Microsoft Visual C++; run from a "x64 Native Tools" prompt)
  * zig   (`pip install ziglang`, a self-contained C++ compiler, no admin
           rights or Visual Studio needed)

The library is written next to this file (pilot_cls.dll on Windows,
libpilot_cls.so on Linux) and checked against the Python implementation.
No floating-point contraction (FMA) or fast-math flags are used, so results
do not depend on the compiler's optimisation choices.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = HERE / "cpp" / "pilot_cls.cpp"
WINDOWS = sys.platform.startswith("win")


def commands(target: pathlib.Path, build_dir: pathlib.Path) -> dict:
    src, out = str(SOURCE), str(target)
    gxx = ["g++", "-O3", "-std=c++17", "-ffp-contract=off", "-shared", "-o", out, src]
    if WINDOWS:
        gxx[1:1] = ["-static", "-static-libgcc", "-static-libstdc++"]
    else:
        gxx.insert(1, "-fPIC")
    return {
        "g++": gxx,
        "cl": ["cl", "/nologo", "/O2", "/EHsc", "/std:c++17", "/fp:precise", "/LD",
               src, "/Fe:" + out, "/Fo:" + str(build_dir) + os.sep],
        "zig": [sys.executable, "-m", "ziglang", "c++", "-O3", "-std=c++17",
                "-ffp-contract=off", "-shared", "-o", out, src]
               + ([] if WINDOWS else ["-fPIC"]),
    }


def compiler_available(name: str) -> bool:
    if name == "zig":
        try:
            import ziglang  # noqa: F401
            return True
        except ImportError:
            return False
    return shutil.which(name) is not None


def self_check() -> None:
    import numpy as np

    from pilot_classification import PILOTClassifier, _cpp

    _cpp._lib = None
    if not _cpp.available():
        raise SystemExit("library built but could not be loaded")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = (X[:, 0] + 0.6 * X[:, 1] ** 2 - 0.5 + rng.normal(size=300) > 0).astype(int)
    kw = dict(max_depth=4, min_samples_leaf=10, split_search="newton",
              forced_split_depth=2, random_state=2)
    py = PILOTClassifier(backend="python", **kw).fit(X, y).predict_proba(X)
    cpp = PILOTClassifier(backend="cpp", **kw).fit(X, y).predict_proba(X)
    diff = float(np.max(np.abs(py - cpp)))
    print(f"self-check: max |P_python - P_cpp| = {diff:.1e}",
          "OK" if diff < 1e-6 else "MISMATCH")
    if diff >= 1e-6:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compiler", choices=["g++", "cl", "zig"])
    args = ap.parse_args()

    from pilot_classification import _cpp

    target = _cpp.LIBRARY_PATH
    with tempfile.TemporaryDirectory() as build_dir:
        options = commands(target, pathlib.Path(build_dir))
        order = [args.compiler] if args.compiler else ["g++", "cl", "zig"]
        for name in order:
            if not compiler_available(name):
                print(f"{name}: not found")
                continue
            print("compiling with", name, "...")
            result = subprocess.run(options[name], capture_output=True, text=True)
            if result.returncode == 0 and target.exists():
                print("built", target)
                break
            print(result.stdout[-2000:], result.stderr[-2000:])
        else:
            raise SystemExit(
                "no working C++ compiler found. Easiest fix: `pip install ziglang` "
                "and rerun `python -m pilot_classification.build_cpp --compiler zig`"
            )
    self_check()


if __name__ == "__main__":
    main()
