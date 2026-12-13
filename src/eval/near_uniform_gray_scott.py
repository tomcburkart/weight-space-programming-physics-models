"""Near-uniform reference analysis from the saved predictions of src/eval/eval_gray_scott.py (no model is re-run).

For every (regime, trajectory) whose reference becomes near-uniform (spatial variance of A or B below 1e-4 at some
snapshot), compare prediction and reference at t = 1000 (and at the first near-uniform snapshot): spatial means,
spatial variances, RMSE, nRMSE, VRMSE per channel. This tells whether a large VRMSE is a small denominator with a
small error, or a real error (prediction keeps a pattern / sits at a different state).

Usage: uv run python -m src.eval.near_uniform_gray_scott [--split test]
Writes results/eval_gray_scott/near_uniform_{split}.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from src.build.gray_scott_wsp import REGIMES
from src.eval.eval_gray_scott import OUT, PRED, VAR_FLOOR, load_split, _TEST_UNLOCKED, MARKER

MODELS = ("1a", "3", "4", "5")


def stats(p: np.ndarray, r: np.ndarray) -> dict:
    """p, r: (2, N, N)."""
    with np.errstate(all="ignore"):
        mse = ((p - r) ** 2).mean((-2, -1))
        vr = r.var((-2, -1))
        return {"mean_pred_A_B": p.mean((-2, -1)).tolist(), "mean_ref_A_B": r.mean((-2, -1)).tolist(),
                "var_pred_A_B": p.var((-2, -1)).tolist(), "var_ref_A_B": vr.tolist(),
                "rmse_A_B": np.sqrt(mse).tolist(), "vrmse_A_B": np.sqrt(mse / (vr + 1e-7)).tolist(),
                "nrmse": float(np.sqrt(((p - r) ** 2).mean()) / np.sqrt((r ** 2).mean())),
                "rmse_of_mean_offset_A_B": np.abs(p.mean((-2, -1)) - r.mean((-2, -1))).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    if a.split == "test":
        if not MARKER.exists() or json.loads(MARKER.read_text()).get("status") != "done":
            raise SystemExit("test predictions not complete")
        _TEST_UNLOCKED[0] = True        # reads the stored reference again for analysis only; no model is run
    out = {}
    for regime in REGIMES:
        u, _ = load_split(a.split, regime)
        var = np.var(u, axis=(-2, -1)).min(-1)                # (n, 101)
        trajs = [i for i in range(u.shape[0]) if (var[i, 1:] < VAR_FLOOR).any()]
        if not trajs:
            continue
        out[regime] = {}
        for m in MODELS:
            path = PRED / a.split / f"{m}_{regime}.npz"
            if not path.exists():
                continue
            roll = np.load(path)["roll"].astype(np.float64)    # (n, 100, 2, N, N), snapshot j = t 10 (j + 1)
            for i in trajs:
                first = int(np.nonzero(var[i, 1:] < VAR_FLOOR)[0][0]) + 1
                out[regime].setdefault(str(i), {"first_near_uniform_snapshot": first,
                                                "near_uniform_at_t1000": bool(var[i, -1] < VAR_FLOOR)})
                out[regime][str(i)][m] = {"t1000": stats(roll[i, -1], u[i, -1]),
                                          f"t{10 * first}": stats(roll[i, first - 1], u[i, first])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"near_uniform_{a.split}.json").write_text(json.dumps(out, indent=1))
    for regime, d in out.items():
        for i, s in d.items():
            for m in MODELS:
                if m in s:
                    t = s[m]["t1000"]
                    print(regime, i, "first", s["first_near_uniform_snapshot"], m,
                          "mean p/r", np.round(t["mean_pred_A_B"], 4), np.round(t["mean_ref_A_B"], 4),
                          "var p/r", ["%.1e" % v for v in t["var_pred_A_B"]], ["%.1e" % v for v in t["var_ref_A_B"]],
                          "rmse", ["%.3g" % v for v in t["rmse_A_B"]], "nrmse %.3g" % t["nrmse"])


if __name__ == "__main__":
    main()
