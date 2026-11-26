"""ctypes bridge to the compiled tree (cpp/pilot_cls.cpp).

The shared library is looked up next to this file:
``pilot_cls.dll`` (Windows), ``libpilot_cls.so`` (Linux) or
``libpilot_cls.dylib`` (macOS). Build it with
``python -m pilot_classification.build_cpp``.
"""

from __future__ import annotations

import ctypes
import pathlib
import sys
from typing import Callable, Optional

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_ABI_VERSION = 1

if sys.platform.startswith("win"):
    LIBRARY_NAME = "pilot_cls.dll"
elif sys.platform == "darwin":
    LIBRARY_NAME = "libpilot_cls.dylib"
else:
    LIBRARY_NAME = "libpilot_cls.so"

LIBRARY_PATH = _HERE / LIBRARY_NAME

_i32, _i64, _f64 = ctypes.c_int32, ctypes.c_int64, ctypes.c_double
_p_i32 = ctypes.POINTER(_i32)
_p_i64 = ctypes.POINTER(_i64)
_p_f64 = ctypes.POINTER(_f64)
CHOOSE_CALLBACK = ctypes.CFUNCTYPE(None, _i64, _p_i64, _i64, _p_i64)

_lib: Optional[ctypes.CDLL] = None


def available() -> bool:
    try:
        load()
        return True
    except ImportError:
        return False


def load() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    if not LIBRARY_PATH.exists():
        raise ImportError(
            f"compiled tree not found at {LIBRARY_PATH}; build it with "
            "`python -m pilot_classification.build_cpp`"
        )
    lib = ctypes.CDLL(str(LIBRARY_PATH))
    lib.pilot_cls_abi_version.restype = _i32
    if lib.pilot_cls_abi_version() != _ABI_VERSION:
        raise ImportError(
            f"{LIBRARY_PATH.name} is out of date; rebuild it with "
            "`python -m pilot_classification.build_cpp`"
        )
    lib.pilot_cls_fit.restype = ctypes.c_void_p
    lib.pilot_cls_fit.argtypes = [
        _p_f64, _p_f64, _i64, _i64,
        _f64, _f64, _f64, _i64, _i64, _i64, _i64, _i64,
        _i32, _i64, _i64, _f64, CHOOSE_CALLBACK,
    ]
    if hasattr(lib, "pilot_cls_fit_masked"):  # node-type ablation (absent in older builds)
        lib.pilot_cls_fit_masked.restype = ctypes.c_void_p
        lib.pilot_cls_fit_masked.argtypes = lib.pilot_cls_fit.argtypes + [_i32]
    if hasattr(lib, "pilot_cls_fit_v2"):      # + tie tolerance (absent in older builds)
        lib.pilot_cls_fit_v2.restype = ctypes.c_void_p
        lib.pilot_cls_fit_v2.argtypes = lib.pilot_cls_fit.argtypes + [_i32, _f64]
    lib.pilot_cls_n_nodes.restype = _i64
    lib.pilot_cls_n_nodes.argtypes = [ctypes.c_void_p]
    lib.pilot_cls_export.restype = None
    lib.pilot_cls_export.argtypes = [
        ctypes.c_void_p, _p_i32, _p_i64, _p_f64, _p_f64, _p_f64, _p_f64,
        _p_i64, _p_i64, _p_f64, _p_i64,
    ]
    lib.pilot_cls_free.restype = None
    lib.pilot_cls_free.argtypes = [ctypes.c_void_p]
    lib.pilot_cls_predict.restype = None
    lib.pilot_cls_predict.argtypes = [
        _p_i32, _p_i64, _p_f64, _p_f64, _p_f64, _p_f64, _p_i64, _p_i64,
        _p_f64, _i64, _i64, _f64, _p_f64,
    ]
    _lib = lib
    return lib


def _ptr(array: np.ndarray, kind):
    return array.ctypes.data_as(kind)


def fit_tree(
    X: np.ndarray,
    y01: np.ndarray,
    params: dict,
    initial_score: float,
    choose: Callable[[np.ndarray, int], np.ndarray],
) -> dict:
    """Grow one tree in C++. ``choose(usable, k)`` returns k features."""
    lib = load()
    X_f = np.asfortranarray(X, dtype=np.float64)
    y_c = np.ascontiguousarray(y01, dtype=np.float64)
    n, p = X_f.shape
    errors: list[BaseException] = []

    def _callback(n_usable, usable_ptr, k, out_ptr):
        try:
            usable = np.ctypeslib.as_array(usable_ptr, shape=(n_usable,)).copy()
            chosen = np.asarray(choose(usable, int(k)), dtype=np.int64)
            out = np.ctypeslib.as_array(out_ptr, shape=(k,))
            out[:] = chosen
        except BaseException as exc:  # never let an exception cross into C++
            errors.append(exc)
            out = np.ctypeslib.as_array(out_ptr, shape=(k,))
            out[:] = np.ctypeslib.as_array(usable_ptr, shape=(n_usable,))[:k]

    callback = CHOOSE_CALLBACK(_callback)
    max_features_node = params["max_features_node"]
    args = (
        _ptr(X_f, _p_f64), _ptr(y_c, _p_f64), n, p,
        float(params["lambda_0"]), float(params["lambda_1"]), float(params["alpha"]),
        int(params["max_depth"]), int(params["max_model_depth"]),
        int(params["min_samples_fit"]), int(params["min_samples_leaf"]),
        -1 if max_features_node is None else int(max_features_node),
        1 if params["split_search"] == "newton" else 0,
        int(params["newton_top_k"]), int(params["forced_split_depth"]),
        float(initial_score), callback,
    )
    node_types = params.get("node_types")
    if params.get("tie_break") is not None:
        if not hasattr(lib, "pilot_cls_fit_v2"):
            raise ImportError("this build has no tie-break option; rebuild it with "
                              "`python -m pilot_classification.build_cpp`")
        bits = {"lin": 2, "pcon": 3, "plogit": 4}
        kinds = set(bits) if node_types is None else set(node_types)
        mask = (1 << 1) | sum(1 << bits[k] for k in kinds)
        from .tree import _TIE_TOL
        handle = lib.pilot_cls_fit_v2(*args, mask, _TIE_TOL)
    elif node_types is None:
        handle = lib.pilot_cls_fit(*args)
    else:
        if not hasattr(lib, "pilot_cls_fit_masked"):
            raise ImportError("this build has no node-type switch; rebuild it with "
                              "`python -m pilot_classification.build_cpp`")
        bits = {"lin": 2, "pcon": 3, "plogit": 4}       # Kind enum in pilot_cls.cpp
        mask = (1 << 1) | sum(1 << bits[k] for k in set(node_types))
        handle = lib.pilot_cls_fit_masked(*args, mask)
    if not handle:
        raise RuntimeError("the compiled tree failed to fit")
    try:
        if errors:
            raise errors[0]
        count = lib.pilot_cls_n_nodes(handle)
        nodes = {
            "kind": np.empty(count, dtype=np.int32),
            "feature": np.empty(count, dtype=np.int64),
            "threshold": np.empty(count, dtype=np.float64),
            "mean": np.empty(count, dtype=np.float64),
            "scale": np.empty(count, dtype=np.float64),
            "coef": np.empty((count, 4), dtype=np.float64),
            "left": np.empty(count, dtype=np.int64),
            "right": np.empty(count, dtype=np.int64),
        }
        scores = np.empty(n, dtype=np.float64)
        stats = np.empty(3, dtype=np.int64)
        lib.pilot_cls_export(
            handle, _ptr(nodes["kind"], _p_i32), _ptr(nodes["feature"], _p_i64),
            _ptr(nodes["threshold"], _p_f64), _ptr(nodes["mean"], _p_f64),
            _ptr(nodes["scale"], _p_f64), _ptr(nodes["coef"], _p_f64),
            _ptr(nodes["left"], _p_i64), _ptr(nodes["right"], _p_i64),
            _ptr(scores, _p_f64), _ptr(stats, _p_i64),
        )
    finally:
        lib.pilot_cls_free(handle)
    return {"nodes": nodes, "scores": scores, "stats": stats}


def predict_positive(nodes: dict, X: np.ndarray, initial_score: float) -> np.ndarray:
    lib = load()
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    n, p = X_c.shape
    out = np.empty(n, dtype=np.float64)
    lib.pilot_cls_predict(
        _ptr(nodes["kind"], _p_i32), _ptr(nodes["feature"], _p_i64),
        _ptr(nodes["threshold"], _p_f64), _ptr(nodes["mean"], _p_f64),
        _ptr(nodes["scale"], _p_f64), _ptr(nodes["coef"], _p_f64),
        _ptr(nodes["left"], _p_i64), _ptr(nodes["right"], _p_i64),
        _ptr(X_c, _p_f64), n, p, float(initial_score), _ptr(out, _p_f64),
    )
    return out
