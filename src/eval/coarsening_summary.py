"""Phase 3 summary tables and gate figures (briefs/phase3_eval_coarsening.md), from results/runs.jsonl:
k = 1 from the phase 1 / phase 2 test records, k = 2, 4, 8 from this session's phase 3 test records.

  uv run python -m src.eval.eval_coarsening summary
writes results/eval_coarsening/summary_tables.md (pasted into results/coarsening_summary.md) and the figures in
results/coarsening/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs.jsonl"
OUT = ROOT / "results" / "eval_coarsening"
FIG = ROOT / "results" / "coarsening"
KALL = (1, 2, 4, 8)
PAIRS = [(0.00025, 1.0), (0.00025, 10.0), (0.001, 1.0), (0.001, 10.0)]
REGIMES = ["gliders", "bubbles", "maze", "worms", "spirals", "spots"]
VARIANTS = ("grid-and-time", "grid-only")
APS = [("1a", "1a coarse FD (NumPy)"), ("3", "3 WSP (hand-built)"), ("4", "4 WSP + GD"), ("5", "5 random init + GD"),
       ("6F", "6 FNO"), ("6U", "6 U-Net")]
COLORS = {"1a": "#2a78d6", "3": "#eb6834", "4": "#1baf7a", "5": "#eda100", "6F": "#e87ba4", "6U": "#008300"}
MARKERS = {"1a": "o", "3": "s", "4": "D", "5": "v", "6F": "^", "6U": "P"}
VAR45 = {"fk": "v2-rollout", "grid-and-time": "gs-rollout", "grid-only": "gs-rollout-grid-only"}
CLIP = 1e3


def load():
    return [json.loads(line) for line in RUNS.read_text().splitlines() if line.strip()]


def val(r, key):
    """Metric with non-finite (stored as null) read back as inf."""
    if r is None:
        return None
    v = r.get(key)
    if v is None:
        lr = r.get("long_rollout") or {}
        if key in lr:
            return lr[key]
        nf = r.get("nonfinite_note") or ""
        fields = {d["field"] for d in (r.get("nonfinite_fields") or {}).get("fields", [])} if isinstance(
            r.get("nonfinite_fields"), dict) else set()
        if key in nf or key in fields or (nf and key in ("nrmse_rollout", "vrmse_rollout")):
            return float("inf")
    return v


def same(a, b):
    return a is not None and abs(float(a) - float(b)) < 1e-12


def is_test(r):
    ev = r.get("evaluation") or {}
    return ev.get("split") == "test" or (r.get("approach") == 6 and r.get("coarsening") == 1
                                          and r.get("nrmse_rollout") is not None)


def find(recs, case, ap, k, key, variant=None):
    """One test record: ap in 1a, 3, 4, 5, 6F, 6U; key = (nu, rho) or regime; variant for Gray-Scott 1a/3/4/5."""
    out = None
    for r in recs:
        if r.get("test_case") != case or r.get("coarsening") != k or not is_test(r):
            continue
        p = r.get("params") or {}
        if case == "fisher_kpp_1d":
            if not (same(p.get("nu"), key[0]) and same(p.get("rho"), key[1])):
                continue
        elif p.get("regime") != key:
            continue
        a = r.get("approach")
        if k > 1 and r.get("phase") != 3:
            continue
        if k > 1 and case == "gray_scott_2d" and ap not in ("6F", "6U") and r.get("scheme_variant") != variant:
            continue
        if ap == "1a":
            ok = a == 1 and r.get("variant") == "1a-coarse-numpy"
        elif ap == "3":
            ok = a == 3
        elif ap in ("4", "5"):
            want = VAR45["fk"] if case == "fisher_kpp_1d" else (VAR45[variant] if k > 1 else "gs-rollout")
            ok = a == int(ap) and r.get("variant") == want
        else:
            lab = r.get("model") or r.get("label") or ""
            ok = a == 6 and (lab.startswith("FNO") if ap == "6F" else (lab.startswith("U-Net") or lab.startswith("UNet")))
        if ok:
            out = r
    return out


def step_metric(r, ap, k, case):
    if r is None:
        return None
    if case == "fisher_kpp_1d" and ap in ("6F", "6U") and k == 1:
        return r.get("nrmse_step_all_levels")
    return val(r, "nrmse_step" if case == "fisher_kpp_1d" else "vrmse_step")


def train_flops(r):
    tc = (r or {}).get("training_cost") or {}
    return tc.get("flops_total") or tc.get("flops_total_xla")


def fmt(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, str):
        return x
    if isinstance(x, int) and not isinstance(x, bool):
        return str(x) if abs(x) < 1e6 else f"{x:.{nd}e}"
    if isinstance(x, float) and math.isnan(x):
        return "-"
    if not math.isfinite(x):
        return "inf"
    if x == 0:
        return "0"
    if 1e-2 <= abs(x) < 1e3:
        return f"{x:.3g}"
    return f"{x:.{nd}e}"


def wall(r, dev):
    w = (r or {}).get("wallclock_s_per_time_unit")
    if isinstance(w, (int, float)):
        return w if dev == "cpu" else None
    if not isinstance(w, dict):
        return None
    if dev == "cpu":
        return (w.get("cpu_float32_batch1") or w.get("cpu_numpy_float64_batch1") or w.get("cpu_jax_float32_batch1")
                or w.get("cpu_float64_batch1"))
    return w.get("mps_float32_batch1")


def med(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return float(np.median(np.array(xs, dtype=float)))


# ---------------------------------------------------------------- tables
def fk_tables(recs) -> str:
    case = "fisher_kpp_1d"
    L = ["### Fisher-KPP 1D: error vs k (test, 100 trajectories per pair)", "",
         "Rollout: nRMSE of the rollout from t = 0 to t = 1 (200 / k steps), mean over steps and trajectories. "
         "One-step: teacher-forced nRMSE from every level. k = 1 from the phase 1 test records (approaches 4 / 5: "
         "v2-rollout). Grid 256 / k, dt = 0.005 k.", "",
         "| (nu, rho) | approach | rollout k=1 | k=2 | k=4 | k=8 | one-step k=1 | k=2 | k=4 | k=8 | stable horizon k=1 / 2 / 4 / 8 (of 200 / k) |",
         "|" + "---|" * 11]
    for key in PAIRS:
        for ap, name in APS:
            rs = [find(recs, case, ap, k, key) for k in KALL]
            ro = [fmt(val(r, "nrmse_rollout")) if r else "missing" for r in rs]
            st = [fmt(step_metric(r, ap, k, case)) if r else "missing" for r, k in zip(rs, KALL)]
            hz = " / ".join(str(r.get("stable_horizon")) if r else "-" for r in rs)
            L.append(f"| {key[0]:g}, {key[1]:g} | {name} | " + " | ".join(ro) + " | " + " | ".join(st) + f" | {hz} |")
    L += ["", "### Fisher-KPP 1D: cost vs k", "",
          "FLOPs and parameters for rho = 1 / rho = 10 where they differ (the hinge count depends on rho dt; nu does "
          "not change the architecture). Training FLOPs: per model, from the training records (approaches 4 / 5: "
          "analytic; 6: XLA). Wall-clock: s per time unit, batch 1, CPU (approach 6: JAX CPU) / MPS, this session's "
          "timing for k > 1 (k = 1: phase 1 evaluation).", "",
          "| approach | FLOPs / t.u. k=1 | k=2 | k=4 | k=8 | params (all) k=1 | k=2 | k=4 | k=8 | training FLOPs k=1 | k=2 | k=4 | k=8 | wall CPU b1 k=1 / 2 / 4 / 8 | wall MPS b1 k=1 / 2 / 4 / 8 |",
          "|" + "---|" * 15]
    for ap, name in APS:
        cells = {q: [] for q in ("fl", "pa", "tf", "wc", "wm")}
        for k in KALL:
            r1, r10 = find(recs, case, ap, k, (0.001, 1.0)), find(recs, case, ap, k, (0.001, 10.0))

            def two(f):
                a, b = f(r1), f(r10)
                return fmt(a) if a == b or b is None else f"{fmt(a)} / {fmt(b)}"
            cells["fl"].append(two(lambda r: (r or {}).get("flops_per_time_unit")))
            cells["pa"].append(two(lambda r: (r or {}).get("params_total")))
            cells["tf"].append(two(train_flops))
            cells["wc"].append(fmt(wall(r1, "cpu")))
            cells["wm"].append(fmt(wall(r1, "mps")))
        L.append(f"| {name} | " + " | ".join(cells["fl"]) + " | " + " | ".join(cells["pa"]) + " | "
                 + " | ".join(cells["tf"]) + " | " + " / ".join(cells["wc"]) + " | " + " / ".join(cells["wm"]) + " |")
    return "\n".join(L)


def gs_tables(recs, variant) -> str:
    case = "gray_scott_2d"
    dts = {"grid-and-time": "dt = 1, 2, 5, 10 (10, 5, 2, 1 sub-steps per snapshot)",
           "grid-only": "dt = 1 at every k (10 sub-steps per snapshot)"}[variant]
    L = [f"### Gray-Scott 2D, {variant}: error vs k (test, 10 trajectories per regime)", "",
         f"Grid 64 / k, {dts} for approaches 1a / 3 / 4 / 5; approach 6 maps snapshot to snapshot (grid only, the same "
         "models in both variant tables). One-step: teacher-forced VRMSE from levels 0..99. Rollout: VRMSE over 30 "
         "snapshots from t = 0 (inf = non-finite). Horizon: snapshots until the mean VRMSE exceeds 1 (max 30). "
         "Box: 100-snapshot rollout inside the hinge box at every sub-step (3 / 4 / 5). k = 1 from the phase 2 test "
         "records (the same for both variants).", "",
         "| regime | approach | one-step k=1 | k=2 | k=4 | k=8 | rollout k=1 | k=2 | k=4 | k=8 | VRMSE horizon k=1 / 2 / 4 / 8 | in box (100 snap.) k=2 / 4 / 8 |",
         "|" + "---|" * 12]
    meds = {}
    for regime in REGIMES:
        for ap, name in APS:
            rs = [find(recs, case, ap, k, regime, variant) for k in KALL]
            st = [step_metric(r, ap, k, case) if r else None for r, k in zip(rs, KALL)]
            ro = [val(r, "vrmse_rollout") if r else None for r in rs]
            for i, k in enumerate(KALL):
                meds.setdefault((ap, k), {"st": [], "ro": []})
                meds[(ap, k)]["st"].append(st[i])
                meds[(ap, k)]["ro"].append(ro[i])
            hz = " / ".join(str(r.get("vrmse_horizon")) if r else "-" for r in rs)
            box = " / ".join(fmt(((r or {}).get("box_rollout_100") or {}).get("inside_box")) if r and ap in ("3", "4", "5")
                             else "-" for r in rs[1:])
            L.append(f"| {regime} | {name} | " + " | ".join(fmt(x) if r else "missing" for x, r in zip(st, rs)) + " | "
                     + " | ".join(fmt(x) if r else "missing" for x, r in zip(ro, rs)) + f" | {hz} | {box} |")
    L += ["", f"Median over the 6 regimes ({variant}):", "",
          "| approach | one-step k=1 | k=2 | k=4 | k=8 | rollout k=1 | k=2 | k=4 | k=8 |", "|" + "---|" * 9]
    for ap, name in APS:
        L.append(f"| {name} | " + " | ".join(fmt(med(meds[(ap, k)]["st"])) for k in KALL) + " | "
                 + " | ".join(fmt(med(meds[(ap, k)]["ro"])) for k in KALL) + " |")
    L += ["", f"### Gray-Scott 2D, {variant}: cost vs k", "",
          "Per model (the same for every regime for 1a / 3 / 4 / 5; approach 6: maze). Training FLOPs: median over "
          "regimes. Wall-clock: s per time unit, batch 1 (approach 6: JAX CPU).", "",
          "| approach | FLOPs / t.u. k=1 | k=2 | k=4 | k=8 | params (all / nonzero) k=1 | k=2 | k=4 | k=8 | training FLOPs k=1 | k=2 | k=4 | k=8 | wall CPU b1 k=1 / 2 / 4 / 8 | wall MPS b1 k=1 / 2 / 4 / 8 |",
          "|" + "---|" * 15]
    for ap, name in APS:
        rs = [find(recs, case, ap, k, "maze", variant) for k in KALL]
        tf = [med([train_flops(find(recs, case, ap, k, g, variant)) for g in REGIMES]) for k in KALL]
        L.append(f"| {name} | " + " | ".join(fmt((r or {}).get("flops_per_time_unit")) for r in rs) + " | "
                 + " | ".join(f"{(r or {}).get('params_total')} / {(r or {}).get('params_nonzero')}" if r else "-"
                              for r in rs) + " | "
                 + " | ".join(fmt(x) for x in tf) + " | " + " / ".join(fmt(wall(r, "cpu")) for r in rs) + " | "
                 + " / ".join(fmt(wall(r, "mps")) for r in rs) + " |")
    return "\n".join(L)


def tokens_table() -> str:
    rows = [json.loads(line) for line in (ROOT / "results" / "session_tokens.jsonl").read_text().splitlines()]
    L = ["### Session tokens (setup cost next to training FLOPs)", "",
         "| session | role | phase | tokens | API list-price equivalent (USD) | wall-clock (min) |", "|---|---|---|---|---|---|"]
    for s in rows:
        if s.get("role") in ("build", "train") and s.get("phase") in ("phase 1", "phase 2", "phase 3"):
            L.append(f"| {s['description']} | {s['role']} | {s['phase']} | {s['tokens_total']:,} | "
                     f"{s['api_list_usd_equivalent']} | {s['wallclock_min']} |")
    return "\n".join(L)


# ---------------------------------------------------------------- figures
def _plot_lines(ax, pts_by_ap, ylab, clip=CLIP):
    for ap, name in APS:
        pts = [(x, y, k) for x, y, k in pts_by_ap.get(ap, []) if x is not None and y is not None]
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [min(p[1], clip) if math.isfinite(p[1]) else clip for p in pts]
        ax.plot(xs, ys, color=COLORS[ap], lw=2, marker=MARKERS[ap], ms=7, label=name, zorder=3,
                markeredgecolor="white", markeredgewidth=1)
        for (x, y, k), yc in zip(pts, ys):
            if not math.isfinite(y) or y > clip:
                ax.plot([x], [clip], marker=MARKERS[ap], ms=10, mfc="none", mec=COLORS[ap], zorder=4)
            if ap in ("3", "6U"):
                ax.annotate(f"k={k}", (x, yc), textcoords="offset points", xytext=(4, 4), fontsize=7, color="#52514e")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="major", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylabel(ylab)


def figures(recs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    made = []
    # Fisher-KPP
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3), constrained_layout=True)
    for ax, key in zip(axes, PAIRS):
        pts = {}
        for ap, _ in APS:
            for k in KALL:
                r = find(recs, "fisher_kpp_1d", ap, k, key)
                if r:
                    pts.setdefault(ap, []).append((r.get("flops_per_time_unit"), val(r, "nrmse_rollout"), k))
        _plot_lines(ax, pts, "rollout nRMSE (t = 0 to 1)")
        ax.set_title(f"nu = {key[0]:g}, rho = {key[1]:g}", fontsize=10)
        ax.set_xlabel("FLOPs per time unit (inference)")
    axes[-1].legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle("Fisher-KPP 1D, test: rollout error vs inference cost, k = 1, 2, 4, 8 (k = 1 at the right of each "
                 "line)", fontsize=11)
    p = FIG / "fisher_kpp_error_vs_flops.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    made.append(p)
    # Gray-Scott, one figure per variant
    for variant in VARIANTS:
        fig, axes = plt.subplots(2, 6, figsize=(24, 8), constrained_layout=True)
        for j, regime in enumerate(REGIMES):
            for i, (metric, lab) in enumerate((("vrmse_step", "one-step VRMSE"),
                                               ("vrmse_rollout", "rollout VRMSE (30 snapshots)"))):
                pts = {}
                for ap, _ in APS:
                    for k in KALL:
                        r = find(recs, "gray_scott_2d", ap, k, regime, variant)
                        if r:
                            y = step_metric(r, ap, k, "gray_scott_2d") if i == 0 else val(r, metric)
                            pts.setdefault(ap, []).append((r.get("flops_per_time_unit"), y, k))
                ax = axes[i, j]
                _plot_lines(ax, pts, lab)
                ax.axhline(1.0, color="#8d8b85", lw=1, ls="--", zorder=1)
                if i == 0:
                    ax.set_title(regime, fontsize=11)
                else:
                    ax.set_xlabel("FLOPs per time unit (inference)")
        axes[0, -1].legend(fontsize=8, frameon=False, loc="best")
        fig.suptitle(f"Gray-Scott 2D ({variant} for 1a / 3 / 4 / 5; approach 6 grid only), test: error vs inference "
                     f"cost, k = 1, 2, 4, 8. Dashed: VRMSE 1 (field-mean level). Open markers at {CLIP:g}: "
                     "non-finite or clipped.", fontsize=11)
        p = FIG / f"gray_scott_error_vs_flops_{variant}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        made.append(p)
    # cost vs k
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
    cases = [("fisher_kpp_1d", None, "Fisher-KPP (nu = 1e-3, rho = 1)", (0.001, 1.0)),
             ("gray_scott_2d", "grid-and-time", "Gray-Scott grid-and-time (maze)", "maze"),
             ("gray_scott_2d", "grid-only", "Gray-Scott grid-only (maze)", "maze")]
    for i, (case, variant, title, key) in enumerate(cases):
        for j, (lab, f) in enumerate((("FLOPs per time unit", lambda r: r.get("flops_per_time_unit")),
                                      ("parameters (all stored numbers)", lambda r: r.get("params_total")),
                                      ("training FLOPs (setup)", train_flops))):
            ax = axes[i, j]
            for ap, name in APS:
                pts = [(k, f(r)) for k in KALL if (r := find(recs, case, ap, k, key, variant)) and f(r)]
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[ap], marker=MARKERS[ap], lw=2,
                            ms=7, label=name, markeredgecolor="white", markeredgewidth=1)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(KALL, [str(k) for k in KALL])
            ax.grid(True, color="#e4e3df", lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"{title}: {lab}", fontsize=9)
            if i == 2:
                ax.set_xlabel("coarsening factor k")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Cost vs coarsening factor (inference FLOPs, model size, training FLOPs; approach 3 has no training "
                 "FLOPs, its setup cost is the build session's tokens)", fontsize=11)
    p = FIG / "cost_vs_k.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    made.append(p)
    return made


def cmd_summary():
    recs = load()
    text = "\n\n".join([fk_tables(recs), gs_tables(recs, "grid-and-time"), gs_tables(recs, "grid-only"),
                        tokens_table()]) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary_tables.md").write_text(text)
    made = figures(recs)
    print(text)
    print("figures:", [str(p.relative_to(ROOT)) for p in made])
