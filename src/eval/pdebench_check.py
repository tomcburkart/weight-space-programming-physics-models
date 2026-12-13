"""Phase 0 gate: run PDEBench's released FNO and U-Net checkpoints (no training)
on the PDEBench 1D reaction-diffusion test split and compare our nRMSE with the
published numbers.

Matches PDEBench's evaluation protocol (fno/utils.py, unet/utils.py, metrics.py
at commit 4ff3e3a): test split = first 10% of samples, spatial downsampling 4
(1024 -> 256 points), all 201 time levels, 10 initial context steps, autoregressive
rollout for the remaining 191 steps, nRMSE over the predicted steps.

Usage: uv run python -m src.eval.pdebench_check --nu 0.5 --rho 1.0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from src.eval import metrics, records
from src.eval.pdebench_models import FNO1d, UNet1d

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "pdebench" / "raw"
CKPT = ROOT / "data" / "pdebench" / "models" / "unpacked"

INITIAL_STEP = 10
REDUCED_RES = 4
TEST_RATIO = 0.1
BATCH = 50


def load_test(nu: float, rho: float):
    path = RAW / f"ReacDiff_Nu{nu}_Rho{rho}.hdf5"
    with h5py.File(path, "r") as f:
        n = f["tensor"].shape[0]
        n_test = int(n * TEST_RATIO)
        u = np.array(f["tensor"][:n_test, :, ::REDUCED_RES], dtype=np.float32)  # (n, t, x)
        x = np.array(f["x-coordinate"], dtype=np.float32)[::REDUCED_RES]
        t = np.array(f["t-coordinate"], dtype=np.float32)
    return u, x, t, n


def n_params(model):
    tensors = list(model.state_dict().values())  # includes BatchNorm buffers
    total = sum(v.numel() for v in tensors)
    nonzero = sum(int(torch.count_nonzero(v)) for v in tensors)
    return total, nonzero


@torch.no_grad()
def rollout(model, kind, u, x):
    """u: (n, t, x) float32. Returns prediction of the same shape (first INITIAL_STEP copied)."""
    n, nt, nx = u.shape
    out = np.empty_like(u)
    out[:, :INITIAL_STEP] = u[:, :INITIAL_STEP]
    grid = torch.from_numpy(x)[None, :, None]
    for i in range(0, n, BATCH):
        win = torch.from_numpy(u[i:i + BATCH, :INITIAL_STEP]).permute(0, 2, 1)  # (b, x, t_init)
        b = win.shape[0]
        for k in range(INITIAL_STEP, nt):
            if kind == "fno":
                im = model(win, grid.expand(b, -1, -1))[..., 0, 0]  # (b, x)
            else:
                im = model(win.permute(0, 2, 1))[:, 0]  # (b, x)
            out[i:i + b, k] = im.numpy()
            win = torch.cat([win[..., 1:], im[..., None]], dim=-1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nu", type=float, default=0.5)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(8)

    u, x, t, n_total = load_test(args.nu, args.rho)
    tag = f"ReacDiff_Nu{args.nu}_Rho{args.rho}"
    target = u[:, INITIAL_STEP:]
    summary = {"file": tag + ".hdf5", "n_samples_file": n_total, "n_test": u.shape[0],
               "grid": int(u.shape[2]), "n_t": int(u.shape[1]), "dt": float(t[1] - t[0]),
               "x_range": [float(x[0]), float(x[-1])], "models": {}}

    for kind, fname in [("fno", f"{tag}_FNO.pt"), ("unet", f"{tag}_Unet-PF-20.pt")]:
        ck = torch.load(CKPT / fname, map_location="cpu", weights_only=True)
        if kind == "fno":
            model = FNO1d(num_channels=1, modes=12, width=20, initial_step=INITIAL_STEP)
        else:
            model = UNet1d(in_channels=INITIAL_STEP, out_channels=1)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        t0 = time.perf_counter()
        pred = rollout(model, kind, u, x)
        wall = time.perf_counter() - t0
        per_t = metrics.nrmse_per_time(pred[:, INITIAL_STEP:], target)
        total, nonzero = n_params(model)
        res = {
            "checkpoint": fname, "epoch": ck.get("epoch"),
            "nrmse": float(per_t.mean()),
            "nrmse_pdebench_aggregation": metrics.nrmse_pdebench_batched(per_t, BATCH),
            "nrmse_first_step": float(per_t[:, 0].mean()),
            "nrmse_last_step": float(per_t[:, -1].mean()),
            "rmse": float(metrics.rmse_per_time(pred[:, INITIAL_STEP:], target).mean()),
            "stable_horizon": metrics.stable_horizon(per_t.mean(axis=0)),
            "params_total": total, "params_nonzero": nonzero,
            "wallclock_s": wall,
        }
        summary["models"][kind] = res
        print(kind, json.dumps(res))

        if not args.no_record:
            sim_time = float(t[-1] - t[INITIAL_STEP])
            records.append({
                "approach": 6, "label": f"PDEBench pretrained {kind.upper()} (gate check, inference only)",
                "test_case": "fisher_kpp_1d", "params": {"nu": args.nu, "rho": args.rho},
                "grid": int(u.shape[2]), "dt": summary["dt"], "coarsening": None,
                "nrmse_step": res["nrmse_first_step"], "nrmse_rollout": res["nrmse"],
                "nrmse_rollout_pdebench_aggregation": res["nrmse_pdebench_aggregation"],
                "stable_horizon": res["stable_horizon"],
                "stable_horizon_threshold": metrics.STABLE_HORIZON_THRESHOLD,
                "params_total": total, "params_nonzero": nonzero,
                "flops_per_time_unit": None, "peak_memory_mb": None,
                "wallclock_s_per_time_unit": wall / u.shape[0] / sim_time,
                "wallclock_note": f"per trajectory, CPU torch {torch.__version__}, batch {BATCH}, {records.hardware()}",
                "build_cost": None, "training_cost": "not run by us (PDEBench released checkpoint)",
                "llm_settings": None,
                "provenance": {"seed": None, "config": "src/eval/pdebench_check.py",
                               "data": summary["file"] + " (DaRUS doi:10.18419/darus-2986), test = first 10%",
                               "checkpoint": fname + " (DaRUS doi:10.18419/darus-2987)"},
                "notes": "nrmse_step = mean nRMSE of the first predicted step from true context; "
                         "FLOPs and memory not yet measured for this check.",
            })

    out = ROOT / "results" / f"pdebench_check_{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
