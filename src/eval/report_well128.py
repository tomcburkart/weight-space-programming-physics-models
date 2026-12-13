"""Phase 4 report for the one-time Well 128 x 128 test evaluation (src/eval/eval_well128.py):
records in results/runs.jsonl (one per approach and regime, plus "pooled"), results/phase4_summary.md, figures in
results/phase4/. Reads results/phase4/eval_well128_test.json, eval_well128_timing.json and the build records.

Usage: uv run python -m src.eval.report_well128 [--no-runs]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.eval import records
from src.eval.eval_well128 import MARKER, N, OUT, REGIMES

ROOT = Path(__file__).resolve().parents[2]
RES = OUT / "eval_well128_test.json"
TIMING = OUT / "eval_well128_timing.json"
BT = chr(96)
PUB = {"v1": {"FNO": 0.1365, "TFNO": 0.3633, "U-Net": 0.2252, "CNextU-net": 0.1761},
       "v3": {"FNO": 0.0302, "TFNO": 0.0852, "U-Net": 0.0468, "CNextU-net": 0.0311}}
PUB_NOTE = ("The Well (arXiv 2412.00568), pooled one-step test VRMSE on all six regimes; v1 (2024-11-30, test loader "
            "without normalisation, FNO/TFNO Fourier blocks not applied) and v3 (2026-11-20). Models scaled to about "
            "15-20 million parameters (App. E.1-E.2: FNO/TFNO 16 modes, width 128, 4 blocks; U-Net initial dim 48; "
            "CNextU-net initial dim 42), training time-boxed to 12 h on one NVIDIA H100, float32, AdamW, LR chosen on "
            "valid; FLOPs not stated. See docs/findings/2026-12-04_the_well_gray_scott_check.md.")
# our order-of-magnitude estimate of FNO inference FLOPs from App. E.2 (neuralop defaults assumed: lifting 8->256->128,
# projection 128->256->2, 1x1 skip and channel MLP 128->64->128 per block, rfft2 5 N log2 N per channel pair)
FNO_FLOPS_PER_SNAPSHOT_EST = 7.4e9
LABEL = {"persistence": "persistence (copy last input)", "1a": "1a: explicit Euler, NumPy",
         "3": "3: weight-space programmed net"}
APPROACH = {"persistence": 0, "1a": 1, "3": 3}
COLORS = {"1a": "#2a78d6", "3": "#eb6834", "persistence": "#1baf7a"}
LLM = {"model_id": "claude-opus-5-5", "effort_or_thinking": "Claude Code default (not set)",
       "max_tokens": "Claude Code default (not exposed)", "claude_code_version": "2.1.326",
       "plan": "subscription (ANTHROPIC_API_KEY not set)", "tools": "enabled (shell, file read/write)",
       "date": "2026-12-05", "role": "phase 4 evaluation session (briefs/phase4_eval_well128.md); no LLM call at inference"}


def build_records() -> dict:
    recs = {}
    for line in (ROOT / "results" / "runs.jsonl").read_text().splitlines():
        r = json.loads(line) if line.strip() else {}
        if r.get("variant") == "well128" and r.get("approach") == 3 and r.get("nrmse_step") is None \
                and "build verification" in r.get("note", ""):
            recs[r["params"]["regime"]] = r
    return recs


def cost(m: str, b3: dict, tm: dict) -> dict:
    if m == "persistence":
        return {"params_total": 0, "params_nonzero": 0, "flops_per_time_unit": 0,
                "flops_method": "no arithmetic (copy)", "peak_memory_mb": 2 * N * N * 4 / 2**20,
                "peak_memory_method": "one float32 state", "wallclock_s_per_time_unit": None,
                "wallclock_note": "copy; not timed"}
    if m == "1a":
        return {"params_total": 6, "params_nonzero": 6,
                "params_note": "stored numbers: d_A, d_B, f, k, dx, dt (the 5-point stencil is derived from them)",
                "flops_per_time_unit": 27 * N * N,
                "flops_method": "analytic, 27 FLOPs per point per sub-step (as phase 2) x 16384 points x 1 sub-step "
                                "per time unit",
                "peak_memory_mb": 16 * N * N * 8 / 2**20, "peak_memory_method": "analytic, batch 1, float64, 16 arrays",
                "wallclock_s_per_time_unit": {"cpu_float64_batch1": tm["1a_cpu_float64_batch1"],
                                              "cpu_float64_batch4": tm["1a_cpu_float64_batch4"]},
                "wallclock_note": "NumPy on CPU (Apple M2 Pro, 9 threads via scripts/run_limited.sh); no MPS backend"}
    w = dict(b3["wallclock_s_per_time_unit"])
    w |= {"mps_fused_float32_batch1": tm["3_mps_fused_float32_batch1"],
          "mps_fused_float32_batch4": tm["3_mps_fused_float32_batch4"]}
    return {k: b3[k] for k in ("params_total", "params_nonzero", "flops_per_time_unit", "flops_method",
                               "peak_memory_mb", "peak_memory_method")} | {
        "flops_per_time_unit_nonzero_only": b3.get("flops_per_time_unit_nonzero_only"),
        "wallclock_s_per_time_unit": w,
        "wallclock_note": "cpu_* and mps_float32_*: plain PyTorch module, from the build record; mps_fused_*: the "
                          "same network with src.train.hinge_mps fused kernels (used for this evaluation), measured "
                          "here; Apple M2 Pro",
        "build_cost": b3["build_cost"]}


def acc(r: dict, det: dict | None) -> dict:
    o = {"vrmse": r["vrmse_onestep"], "vrmse_onestep_A": r["vrmse_onestep_A"], "vrmse_onestep_B": r["vrmse_onestep_B"],
         "vrmse_onestep_t_le_1000": r["vrmse_onestep_t_le_1000"],
         "vrmse_onestep_no_eps_dominated": r["vrmse_onestep_no_eps_dominated"],
         "vrmse_onestep_median": r["vrmse_onestep_median"], "n_windows": r["n_windows"],
         "n_eps_dominated_windows": r["n_eps_dominated_windows"],
         "nrmse_step": r["nrmse_step"], "nrmse_rollout": r["nrmse_rollout"], "vrmse_rollout": r["vrmse_rollout"],
         "vrmse_1_5": r["vrmse_1_5"], "vrmse_6_12": r["vrmse_6_12"], "vrmse_13_30": r["vrmse_13_30"],
         "vrmse_at_snapshot": r["vrmse_at"], "vrmse_t1000": r["vrmse_at"]["100"],
         "stable_horizon": r["stable_horizon"], "vrmse_horizon": r["vrmse_horizon"]}
    if det is not None:
        o["stability_100"] = det
    return o


def make_records(res: dict, tm: dict) -> list:
    b3 = build_records()
    common = {"test_case": "gray_scott_2d", "grid": N, "dt": 1.0, "coarsening": None, "variant": "well128",
              "phase": 4, "substeps_per_snapshot": 10, "training_cost": None, "llm_settings": LLM,
              "metric_definition": "The Well test split (all 6 regimes x 20 trajectories, 128 x 128). vrmse = The "
                                   "Well's one-step VRMSE (per field, ddof 1, eps 1e-7, physical units, mean over A "
                                   "and B) over all 997 windows per trajectory (targets snapshots 4..1000; models use "
                                   "only the last input snapshot); *_t_le_1000: targets 4..100; *_no_eps_dominated: "
                                   "without windows with var(target) < 1e-5 in A or B; nrmse_step: same windows. "
                                   "Rollout from snapshot 0 over 30 snapshots (vrmse_rollout, nrmse_rollout, windows "
                                   "1-5 / 6-12 / 13-30), stable_horizon: snapshots until mean nRMSE > 0.1, "
                                   "vrmse_horizon: until mean VRMSE > 1; stability_100: 100-snapshot rollout, range "
                                   "over every sub-step, hinge box A [-0.5, 1.7], B [-0.7, 2.2] for approach 3",
              "evaluation": {"split": "test", "test_evaluations": 1, "code": "src/eval/eval_well128.py",
                             "marker": "results/phase4/TEST_EVALUATED.json",
                             "detail": "results/phase4/eval_well128_test.json",
                             "predictions": "data/eval_phase4/test/ (gitignored)"},
              "published_context": PUB, "published_note": PUB_NOTE}
    out = []
    for regime in list(REGIMES) + ["pooled"]:
        r = res["pooled"] if regime == "pooled" else res["regimes"][regime]
        prm = ({"regime": "pooled", "regimes": list(REGIMES), "d_A": 2e-5, "d_B": 1e-5} if regime == "pooled" else
               {"regime": regime, "f": REGIMES[regime][0], "k": REGIMES[regime][1], "d_A": 2e-5, "d_B": 1e-5})
        for m in ("persistence", "1a", "3"):
            if regime == "pooled":
                dets = [res["detail"][g] for g in REGIMES]
                det = None if m == "persistence" else {
                    "finite": all(d["range_rollout100"][m]["finite"] for d in dets),
                    "A": [min(d["range_rollout100"][m]["A"][0] for d in dets), max(d["range_rollout100"][m]["A"][1] for d in dets)],
                    "B": [min(d["range_rollout100"][m]["B"][0] for d in dets), max(d["range_rollout100"][m]["B"][1] for d in dets)],
                    "n_out_of_box": None if m == "1a" else sum(d["range_rollout100"][m]["n_out_of_box"] for d in dets)}
            else:
                d = res["detail"][regime]
                det = None if m == "persistence" else d["range_rollout100"][m]
            rec = {"approach": APPROACH[m], "label": LABEL[m], **common, "params": prm, **acc(r[m], det)}
            if m == "persistence":
                rec["approach_note"] = "baseline, not a numbered approach (0 = copy the last input snapshot)"
            if m == "3":
                rec["maxabs_3_minus_1a_onestep"] = r["3"]["maxabs_3_minus_1a_onestep"]
                if regime != "pooled":
                    rec["onestep_range_3"] = res["detail"][regime]["range_onestep_3"]
                    rec["fused_check"] = res["detail"][regime]["fused_check"]
                rec["float_precision"] = "float32 on MPS, fused kernels (src.train.hinge_mps.fused_step)"
            rec |= cost(m, b3.get(regime, next(iter(b3.values()))) if m == "3" else None, tm)
            rec.setdefault("build_cost", None)
            rec["provenance"] = {"seed": None, "data": "The Well gray_scott_reaction_diffusion test split, sha256 "
                                 "checked (data/the_well/gray_scott_reaction_diffusion/test/SHA256SUMS)",
                                 "config": "src/eval/eval_well128.py, src/eval/report_well128.py",
                                 "hardware": "Apple M2 Pro"}
            out.append(rec)
    return out


def fmt(x, n=4):
    return "n/a" if x is None else (f"{x:.{n}f}" if abs(x) >= 10 ** -n else f"{x:.1e}")


def figures(res: dict, tm: dict, recs: list):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = res["pooled"]
    fig, ax = plt.subplots(figsize=(8, 5.4))
    for m in ("1a", "3"):
        fl = 27 * N * N if m == "1a" else next(r for r in recs if r["approach"] == 3)["flops_per_time_unit"]
        ax.scatter([fl], [P[m]["vrmse_onestep"]], s=70 if m == "1a" else 40, color=COLORS[m], zorder=3,
                   marker="o" if m == "1a" else "s", label=LABEL[m], edgecolor="white", linewidth=1.5)
    ax.axhline(P["persistence"]["vrmse_onestep"], color=COLORS["persistence"], lw=2, label=LABEL["persistence"] + " (0 FLOPs)")
    for v, ls in (("v1", ":"), ("v3", "--")):
        for name, val in PUB[v].items():
            ax.axhline(val, color="#888780", lw=1, ls=ls)
            ax.text(1.5e11, val, f"{name} {v}", fontsize=7, color="#5f5e5a",
                    va={"FNO": "top", "CNextU-net": "bottom"}.get(name, "center") if v == "v3" else "center")
    ax.scatter([FNO_FLOPS_PER_SNAPSHOT_EST / 10] * 2, [PUB["v1"]["FNO"], PUB["v3"]["FNO"]], marker="D", s=40,
               facecolor="none", edgecolor="#5f5e5a", zorder=3, label="FNO, FLOPs estimated by us (not published)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e5, 1e11); ax.set_ylim(0.015, 0.5)
    ax.set_xlabel("FLOPs per time unit (inference, one 128 x 128 sample)")
    ax.set_ylabel("one-step VRMSE, pooled test (lower is better)")
    ax.set_title("The Well gray_scott test, one-step VRMSE vs inference cost\n(published models: dotted v1, dashed v3; FLOPs unpublished)", fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "onestep_vrmse_vs_flops.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(2, 4, figsize=(13, 6), sharex=True)
    t = np.arange(1, 101)
    for ax, g in zip(axs.flat, list(REGIMES) + ["pooled"]):
        r = P if g == "pooled" else res["regimes"][g]
        for m, ls in (("persistence", "-"), ("1a", "-"), ("3", "--")):
            ax.plot(t, r[m]["roll_vrmse_mean_curve"], color=COLORS[m], lw=2, ls=ls, label=LABEL[m])
        ax.axhline(1, color="#888780", lw=0.8, ls=":")
        ax.set_yscale("log"); ax.set_title(g, fontsize=9); ax.grid(alpha=0.25, lw=0.5)
    axs.flat[-1].axis("off")
    axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(), fontsize=8, frameon=False, loc="center")
    for ax in axs[1]:
        ax.set_xlabel("snapshot (10 time units), from t = 0")
    for ax in axs[:, 0]:
        ax.set_ylabel("mean VRMSE")
    fig.suptitle("Rollout VRMSE vs time on The Well test (20 trajectories per regime); 3 (dashed) lies on 1a; "
                 "dotted line: VRMSE = 1", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "rollout_vrmse_vs_time.png", dpi=150); plt.close(fig)


def summary(res: dict, tm: dict, recs: list) -> str:
    P = res["pooled"]
    R3 = next(r for r in recs if r["approach"] == 3 and r["params"]["regime"] == "pooled")
    mk = json.loads(MARKER.read_text())
    c = lambda s: BT + s + BT
    L = ["# Phase 4: one-time evaluation on The Well's Gray-Scott test split at 128 x 128", "",
         f"Brief {c('briefs/phase4_eval_well128.md')}. Code {c('src/eval/eval_well128.py')} (run), "
         f"{c('src/eval/report_well128.py')} (records, this file, figures). Test split: 6 regimes x 20 trajectories, "
         f"sha256 checked, evaluated once ({mk['started']} to {mk.get('finished')}, {mk.get('wallclock_s', 0) / 60:.0f} "
         f"min; marker {c('results/phase4/TEST_EVALUATED.json')}). Valid dry run {c('results/phase4/val_dry.json')} "
         f"reproduced the data check exactly (persistence 0.0375, 1a 0.0199). Per-window errors and rollout "
         f"predictions: {c('data/eval_phase4/test/')}.", "",
         "Models use only the last of The Well's 4 input snapshots. Approach 3 ran in float32 on MPS through the fused "
         f"kernels of {c('src.train.hinge_mps')} (same weights and function as the module; fused vs module max |diff| "
         f"{max(d['fused_check']['max_abs_diff_10_substeps'] for d in res['detail'].values()):.1e} after 10 sub-steps). "
         "Approaches 4 and 5 were skipped (PLAN.md, phase 4).", "",
         "## Headline: pooled one-step VRMSE (The Well protocol, 119,640 windows) and cost", "",
         "| Model | one-step VRMSE | t <= 1000 | without eps-dominated | params (nonzero) | FLOPs / time unit | wall-clock s / time unit (batch 1) | peak memory MB | setup cost |",
         "|---|---|---|---|---|---|---|---|---|"]
    w3 = R3["wallclock_s_per_time_unit"]
    rows = [("persistence", "0", "0", "-", "0.1", "none"),
            ("1a", "6 (6)", f"{27 * N * N:.2e}", f"CPU {tm['1a_cpu_float64_batch1']:.1e}", f"{16 * N * N * 8 / 2**20:.1f}", "none (scheme)"),
            ("3", f"{R3['params_total']:,} ({R3['params_nonzero']:,})", f"{R3['flops_per_time_unit']:.2e}",
             f"CPU {w3['cpu_float32_batch1']:.2f}, MPS {w3['mps_float32_batch1']:.3f}, MPS fused {w3['mps_fused_float32_batch1']:.4f}",
             f"{R3['peak_memory_mb']:.0f}", "build session tokens (results/session_tokens.jsonl)")]
    for m, p, fl, wc, mem, setup in rows:
        r = P[m]
        L.append(f"| {LABEL[m]} | **{r['vrmse_onestep']:.4f}** | {r['vrmse_onestep_t_le_1000']:.4f} | "
                 f"{r['vrmse_onestep_no_eps_dominated']:.4f} | {p} | {fl} | {wc} | {mem} | {setup} |")
    for v in ("v1", "v3"):
        for name, val in PUB[v].items():
            L.append(f"| The Well {name} ({v}, published) | {val:.4f} | n/a | n/a | about 15-20 M | not published | "
                     f"not published | not published | <= 12 h on one H100 (training) |")
    L += ["", f"Published context: {PUB_NOTE} Our rough FNO estimate from those hyperparameters: about "
          f"{FNO_FLOPS_PER_SNAPSHOT_EST:.1e} FLOPs per snapshot ({FNO_FLOPS_PER_SNAPSHOT_EST / 10:.1e} per time unit); "
          "it is not a published number.", "",
          "## Per regime, one-step VRMSE (all windows / t <= 1000 / without eps-dominated)", "",
          "| Regime | persistence | 1a | 3 | eps-dominated windows |", "|---|---|---|---|---|"]
    for g in list(REGIMES) + ["pooled"]:
        r = P if g == "pooled" else res["regimes"][g]
        cells = [" / ".join(fmt(r[m][k]) for k in ("vrmse_onestep", "vrmse_onestep_t_le_1000", "vrmse_onestep_no_eps_dominated"))
                 for m in ("persistence", "1a", "3")]
        L.append(f"| {g} | {' | '.join(cells)} | {r['1a']['n_eps_dominated_windows']} of {r['1a']['n_windows']} |")
    L += ["", "## Rollouts from t = 0 (mean over trajectories)", "",
          "| Regime | model | VRMSE 1-30 | 1-5 | 6-12 | 13-30 | at 100 | vrmse_horizon | stable_horizon (nRMSE) | 100-snapshot stability |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for g in list(REGIMES) + ["pooled"]:
        r = P if g == "pooled" else res["regimes"][g]
        for m in ("persistence", "1a", "3"):
            if g == "pooled":
                st = next(x for x in recs if x["params"]["regime"] == "pooled" and x["label"] == LABEL[m]).get("stability_100")
            else:
                st = None if m == "persistence" else res["detail"][g]["range_rollout100"][m]
            sts = "-" if st is None else (f"finite {st['finite']}, A [{st['A'][0]:.2f}, {st['A'][1]:.2f}], "
                                          f"B [{st['B'][0]:.2f}, {st['B'][1]:.2f}]"
                                          + ("" if st["n_out_of_box"] is None else f", outside box {st['n_out_of_box']}"))
            q = r[m]
            L.append(f"| {g} | {m} | {q['vrmse_rollout']:.3f} | {q['vrmse_1_5']:.3f} | {q['vrmse_6_12']:.3f} | "
                     f"{q['vrmse_13_30']:.3f} | {q['vrmse_at']['100']:.3g} | {q['vrmse_horizon']} | {q['stable_horizon']} | {sts} |")
    L += ["", f"Figures: {c('results/phase4/onestep_vrmse_vs_flops.png')}, {c('results/phase4/rollout_vrmse_vs_time.png')}.", "",
          "## Observations", "", "OBSERVATIONS_PLACEHOLDER", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-runs", action="store_true")
    args = ap.parse_args()
    res, tm = json.loads(RES.read_text()), json.loads(TIMING.read_text())
    recs = make_records(res, tm)
    if not args.no_runs:
        for r in recs:
            records.append(r)
    figures(res, tm, recs)
    p = ROOT / "results" / "phase4_summary.md"
    p.write_text(summary(res, tm, recs))
    print(f"{len(recs)} records; summary {p}")


if __name__ == "__main__":
    main()
