"""Phase 5 D4: why does setup 4 (setup-3 shapes, PyTorch default init) fail? (brief: briefs/phase5_D4_check_setup4.md)

Short validation runs of phase5_pp_train.run_net (imported, same recipe) with other LR / readout factor, and the
fix reruns. Weights and summaries in data/models/phase5_pp_d4/ (gitignored); the test split is never opened.

Usage (repo root):
  uv run python -m src.train.phase5_setup4_check diag --ids S1_lr1e-3_f0.1 ...   # 10,000-step runs, N = 100
  uv run python -m src.train.phase5_setup4_check show                             # table of the diag runs
  uv run python -m src.train.phase5_setup4_check queue --lr LR --factor F --systems S1 S2   # 100,000-step reruns
  uv run python -m src.train.phase5_setup4_check record                           # runs.jsonl records of the reruns
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from src.train import phase5_budget_data as pbd
from src.train import phase5_pp_train as ppt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "models" / "phase5_pp_d4"
DIAG = ROOT / "results" / "phase5" / "D4_diag.jsonl"
SCHEDULE = ROOT / "results" / "phase5" / "schedule_d4.json"


def kernel_info(system: str, wpath: Path) -> dict:
    """Diffusion kernel of the selected checkpoint: taps, sum (acts as a linear reaction s u per step, i.e. s / dt
    in R), symmetric part against r = nu dt / dx^2, max amplification over wavenumbers."""
    import torch
    from src.build.reaction_wsp import make_net, read_reaction
    from src.reference.reactions import DT, DX, NU, SYSTEMS
    net = make_net(system, 4, seed=0)
    net.load_state_dict({k: v.double() for k, v in torch.load(wpath, map_location="cpu").items()})
    k = net.diffusion.weight.detach().flatten().numpy()
    th = np.linspace(0, np.pi, 257)
    amp = np.abs(1 + k[1] + k[0] * np.exp(-1j * th) + k[2] * np.exp(1j * th))
    u = np.linspace(0, 1, 201)
    total = read_reaction(net, "learned", u)[1] + k.sum() * u / DT          # effective reaction incl. kernel sum
    return {"kernel": k.tolist(), "kernel_sum": float(k.sum()), "kernel_offcentre_mean": float((k[0] + k[2]) / 2),
            "r_true": NU * DT / DX**2, "max_amplification": float(amp.max()),
            "effective_R_max_abs_err_[0,1]": float(np.abs(total - SYSTEMS[system].R_full(u)).max())}


def run(spec: dict) -> dict:
    ppt.OUT = OUT
    d = OUT / spec["id"]
    if (d / "DONE.json").exists():
        return json.loads((d / "summary.json").read_text())
    t0 = time.perf_counter()
    print(json.dumps({"start": spec["id"], "time": ppt.now()}), flush=True)
    s = ppt.run_net(spec, ppt.load_cfg())
    s["kernel_info"] = kernel_info(spec["system"], ROOT / s["weights"])
    s["wall_script_s_last_session"] = time.perf_counter() - t0
    pbd.atomic_json(d / "summary.json", s)
    pbd.atomic_json(d / "DONE.json", {"id": spec["id"], "finished": ppt.now(), "val_nrmse_rollout": s["val"]["nrmse_rollout"]})
    if (d / "ckpt.pt").exists():
        (d / "ckpt.pt").unlink()
    print(json.dumps({"done": spec["id"], "val_rollout": s["val"]["nrmse_rollout"], "selected_step": s["selected_step"],
                      "kernel": s["kernel_info"], "wall_train_s": round(s["wall_train_s"])}), flush=True)
    return s


def diag_spec(tag: str) -> dict:
    """tag = '{system}_lr{lr}_f{factor}' (N = 100, 10,000 steps)."""
    system, lr, f = tag.split("_")
    return {"id": f"diag_{tag}", "system": system, "setup": 4, "approach": 5, "variant": f"pp-setup4-diag-{tag}",
            "n_train": 100, "steps": 10_000, "lr": float(lr[2:]), "readout_lr_factor": float(f[1:])}


def cmd_diag(tags: list[str]) -> None:
    for t in tags:
        try:
            s = run(diag_spec(t))
            with DIAG.open("a") as fh:
                fh.write(json.dumps({"tag": t, "val_nrmse_rollout": s["val"]["nrmse_rollout"],
                                     "selected_step": s["selected_step"], "kernel_info": s["kernel_info"],
                                     "checkpoints": [[c["step"], c["val_nrmse_rollout"]] for c in s["checkpoints"]],
                                     "loss_every1000": [[h["step"], h["m"], h["loss"]] for h in s["loss_history_every100"][9::10]],
                                     "wall_train_s": s["wall_train_s"]}) + "\n")
        except Exception:
            print(json.dumps({"failed": t}), flush=True)
            traceback.print_exc()
    print(json.dumps({"queue_finished": "diag", "time": ppt.now()}), flush=True)


def cmd_show() -> None:
    for x in map(json.loads, DIAG.read_text().splitlines()):
        k = x["kernel_info"]
        ck = x["checkpoints"]
        first_finite = next((s for s, v in ck if v < 1e3), None)
        print(f"{x['tag']:22s} val {x['val_nrmse_rollout']:.3g} sel {x['selected_step']:6d} first<1e3 {first_finite} "
              f"ksum {k['kernel_sum']:.4f} koff {k['kernel_offcentre_mean']:.3f} (r {k['r_true']:.3f}) "
              f"amp {k['max_amplification']:.4f} Rerr {k['effective_R_max_abs_err_[0,1]']:.3g} "
              f"loss_end {x['loss_every1000'][-1][2]:.2e} wall {x['wall_train_s'] / 60:.1f} min")


def cmd_queue(lr: float, factor: float, systems: list[str], name: str) -> None:
    specs = [{"id": f"{s}_s4fix_N{n}", "system": s, "setup": 4, "approach": 5, "variant": f"pp-setup4-fix-N{n}",
              "n_train": n, "steps": ppt.load_cfg()["steps"], "lr": lr, "readout_lr_factor": factor}
             for s in systems for n in (1, 10, 100)]
    sch = json.loads(SCHEDULE.read_text()) if SCHEDULE.exists() else {"queues": {}}
    sch["queues"][name] = specs
    pbd.atomic_json(SCHEDULE, sch)
    for spec in specs:
        try:
            run(spec)
        except Exception:
            print(json.dumps({"failed": spec["id"], "time": ppt.now()}), flush=True)
            traceback.print_exc()
    print(json.dumps({"queue_finished": name, "time": ppt.now()}), flush=True)


def cmd_record() -> None:
    from src.eval.records import RUNS, append
    cfg = ppt.load_cfg()
    seen = {json.loads(x).get("run_id") for x in RUNS.read_text().splitlines()} if RUNS.exists() else set()
    sch = json.loads(SCHEDULE.read_text())
    for spec in [q for qs in sch["queues"].values() for q in qs]:
        d = OUT / spec["id"]
        if spec["id"] in seen or not (d / "DONE.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        rec = ppt.record_net(s, cfg)
        rec["training_cost"]["lr_sweep"] = ("D4 validation sweep, S1 N = 100, 10,000 steps (results/phase5/D4_diag.jsonl, "
                                            "docs/findings/2026-12-07_phase5_setup4_check.md)")
        rec["provenance"].update(script="src/train/phase5_setup4_check.py (run_net of phase5_pp_train)",
                                 schedule=pbd.rel(SCHEDULE), detail=pbd.rel(DIAG))
        rec["diffusion_kernel"] = s["kernel_info"]
        append(rec)
        print(json.dumps({"appended": spec["id"], "val_rollout": s["val"]["nrmse_rollout"]}), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("diag").add_argument("--ids", nargs="+", required=True)
    sub.add_parser("show")
    q = sub.add_parser("queue")
    q.add_argument("--lr", type=float, required=True)
    q.add_argument("--factor", type=float, required=True)
    q.add_argument("--systems", nargs="+", required=True)
    q.add_argument("--name", default="fix")
    sub.add_parser("record")
    a = p.parse_args()
    if a.cmd == "diag":
        cmd_diag(a.ids)
    elif a.cmd == "show":
        cmd_show()
    elif a.cmd == "queue":
        cmd_queue(a.lr, a.factor, a.systems, a.name)
    else:
        cmd_record()


if __name__ == "__main__":
    main()
