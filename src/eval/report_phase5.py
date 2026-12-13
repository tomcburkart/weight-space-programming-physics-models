"""Phase 5 test report (briefs/phase5_eval.md): results/phase5_summary.md and the two blog figures (light/dark).

Reads only results/runs.jsonl (records filled by src.eval.eval_phase5 test and, round 2, src.eval.eval_phase5_r2 test)
and results/phase5/test_results.json (+ test_results_r2.json: exact-reaction context rows).
  uv run python -m src.eval.eval_phase5 report
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs.jsonl"
RES = ROOT / "results" / "phase5" / "test_results.json"
RES2 = ROOT / "results" / "phase5" / "test_results_r2.json"
SUMMARY = ROOT / "results" / "phase5_summary.md"
FIGDIR = ROOT / "docs" / "findings" / "figures"
PAIRS = [(0.001, 1.0), (0.00025, 1.0), (0.001, 10.0), (0.00025, 10.0)]
NS = (1, 10, 100, 1000)
COLORS = {"4": "#2a78d6", "5": "#eb6834", "FNO": "#1baf7a", "U-Net": "#eda100", "s2": "#2a78d6", "s3": "#8a5bd6",
          "s4": "#eb6834"}
MARKERS = {"4": "o", "5": "s", "FNO": "^", "U-Net": "D", "s2": "o", "s3": "v", "s4": "s"}


def f(x, nd=2):
    return "–" if x is None else f"{x:.{nd}e}"


def same(p, nu, rho):
    return abs(float(p["nu"]) - nu) < 1e-12 and abs(float(p["rho"]) - rho) < 1e-12


def series(r) -> str:
    return str(r["approach"]) if r["approach"] in (4, 5) else r.get("model") or ("FNO" if "FNO" in r.get("label", "") else "U-Net")


def tcost(r) -> tuple:
    tc = r.get("training_cost") or {}
    fl = tc.get("flops_total") or tc.get("flops")
    w = next((tc[k] for k in ("wallclock_s_train", "wallclock_s", "wall_train_s") if k in tc), None)
    return fl, w


def flag(r) -> str:
    q = r.get("test_over_val_rollout")
    return " (!)" if q and (q > 2 or q < 0.5) else ""


def load():
    recs = [json.loads(x) for x in RUNS.read_text().splitlines()]
    p5 = [r for r in recs if r.get("phase") == 5 and r.get("nrmse_rollout") is not None]
    p1_6 = [r for r in recs if r["approach"] == 6 and r.get("phase") is None and r.get("test_case") == "fisher_kpp_1d"
            and r.get("nrmse_rollout") is not None and "trained by us" in r.get("label", "") and r.get("coarsening") in (1, None)]
    res = json.loads(RES.read_text())
    res["r2"] = json.loads(RES2.read_text())["context_exact_reaction"] if RES2.exists() else {}
    res["p1_a3"] = [r for r in recs if r["approach"] == 3 and r.get("phase") is None and r.get("test_case") == "fisher_kpp_1d"
                    and r.get("nrmse_rollout") is not None and r.get("coarsening") in (1, None)]
    return p5, p1_6, res


def ctx(res, kind, key) -> dict:
    return res["context"][f"{kind}_{key}"]


def table_a(p5, res) -> list[str]:
    L = ["## A: size sweep of the hand-built network (approach 3, no training)", "",
         "Test rollout nRMSE against the fine reference, float32 on CPU. `*` = smallest K meeting the 1e-6 per-step "
         "criterion against the coarse scheme (build session). The coarse scheme row is the floor the build aims at.", ""]
    for nu, rho in PAIRS:
        rows = sorted((r for r in p5 if r.get("variant") == "k-sweep" and same(r["params"], nu, rho)),
                      key=lambda r: r["approximation"]["n_intervals"])
        kmin = min((r["approximation"]["n_intervals"] for r in rows if r.get("meets_1e-6_per_step")), default=None)
        c = ctx(res, "coarse", str(("FK", nu, rho)))
        L += [f"**(nu, rho) = ({nu}, {rho:g})**, coarse scheme: step {f(c['nrmse_step'])}, rollout {f(c['nrmse_rollout'])}", "",
              "| K | params (nonzero) | MFLOP / time unit | test step nRMSE | test rollout nRMSE | rollout / coarse | step vs coarse (build, max) |",
              "|---|---|---|---|---|---|---|"]
        for r in rows:
            k = r["approximation"]["n_intervals"]
            L.append(f"| {k}{'*' if k == kmin else ''} | {r['params_total']} ({r['params_nonzero']}) | "
                     f"{r['flops_per_time_unit'] / 1e6:.1f} | {f(r['nrmse_step'])} | {f(r['nrmse_rollout'])} | "
                     f"{r['nrmse_rollout'] / c['nrmse_rollout']:.3g} | {f(r.get('nrmse_step_vs_coarse_max'), 1)} |")
        L.append("")
    return L


def table_b(p5) -> list[str]:
    L = ["## B: approaches 4 and 5 at 100,000 steps, 1,000 trajectories (v2-100k)", "",
         "`(!)` = test and validation differ by more than 2x.", "",
         "| (nu, rho) | approach | test rollout | val rollout | test step | params | train FLOPs | train wall-clock (h) |",
         "|---|---|---|---|---|---|---|---|"]
    for nu, rho in PAIRS:
        for ap in (4, 5):
            r = next((r for r in p5 if r.get("variant") == "v2-100k" and r["approach"] == ap and same(r["params"], nu, rho)), None)
            if r:
                fl, w = tcost(r)
                L.append(f"| ({nu}, {rho:g}) | {ap} | {f(r['nrmse_rollout'])}{flag(r)} | {f(r.get('val_nrmse_rollout'))} | "
                         f"{f(r['nrmse_step'])} | {r['params_total']} | {f(fl, 1)} | {'–' if w is None else f'{w / 3600:.2f}'} |")
    return L + [""]


def p1_6_rec(p1_6, s, nu, rho):
    return next((r for r in p1_6 if same(r["params"], nu, rho)
                 and s.replace("-", "").lower() in r["label"].replace("-", "").lower()), None)


def table_c(p5, p1_6) -> list[str]:
    L = ["## C: data efficiency (approaches 4, 5, 6 on N training trajectories, 100,000 steps)", "",
         "Cells: test rollout nRMSE (validation). N = 1,000: approaches 4/5 from B, approach 6 from phase 1 (test, final "
         "checkpoint, no validation selection). – = run skipped at the training deadline. `(!)` = test/val > 2x.", "",
         "| (nu, rho) | series | params | N = 1 | N = 10 | N = 100 | N = 1,000 | train FLOPs per run | train wall-clock per run (h) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for nu, rho in PAIRS:
        for s in ("4", "5", "FNO", "U-Net"):
            cells, cost, prm = [], None, None
            for n in NS:
                if n == 1000 and s in ("FNO", "U-Net"):
                    r = p1_6_rec(p1_6, s, nu, rho)
                    cells.append(f(r["nrmse_rollout"]) if r else "–")
                    continue
                v = "v2-100k" if n == 1000 else f"data-N{n}"
                r = next((r for r in p5 if r.get("variant") == v and series(r) == s and same(r["params"], nu, rho)), None)
                if r is None:
                    cells.append("–")
                    continue
                cells.append(f"{f(r['nrmse_rollout'])} ({f(r.get('val_nrmse_rollout'))}){flag(r)}")
                if n < 1000:
                    cost, prm = tcost(r), r["params_total"]
            fl, w = cost or (None, None)
            L.append(f"| ({nu}, {rho:g}) | {s} | {prm or '–'} | " + " | ".join(cells) +
                     f" | {f(fl, 1)} | {'–' if w is None else f'{w / 3600:.2f}'} |")
    return L + [""]


def d_rows(p5):
    out = {}
    for r in p5:
        tc = r.get("test_case", "")
        v = r.get("variant", "")
        if tc.startswith("partial_physics") and v.startswith("pp-setup"):
            s = tc.rsplit("_", 1)[1]
            st = v.split("-")[1].replace("setup", "s")
            if st == "s5":
                st = r.get("model")
            if st == "s4" and "-fix-" not in v:   # round 1 setup 4 (superseded by the fix) and the LR sweep
                if v == "pp-setup4-lr1e-2":       # chosen LR: also the fixed setup-4 point S1 N = 100
                    out[(s, "s4", 100)] = r
                if "-lr" in v:
                    continue
                st = "s4r1"
            n = int(v.split("-N")[1]) if "-N" in v else None
            out[(s, st, n)] = r
    for r in p5:   # S0 setup 5 = the C runs at (1e-3, 1); S0 setup 4 round 1 = C approach 5
        if r.get("variant", "").startswith("data-N") and same(r["params"], 0.001, 1.0) and r["approach"] in (5, 6):
            st = "s4r1" if r["approach"] == 5 else series(r)
            out[("S0", st, int(r["variant"].split("N")[1]))] = r
    return out


def dkey(s):
    return str(("FK", 0.001, 1.0)) if s == "S0" else str(("PP", s))


def table_d(p5, res) -> list[str]:
    D = d_rows(p5)
    L = ["## D: partly known physics (S0 Fisher-KPP, S1 spruce budworm, S2 sine variant)", "",
         "Setup 1 all programmed (no training), 2 known summand programmed + unknown learned, 3 whole reaction learned "
         "(diffusion programmed), 4 random init (setup 3 shapes; S0 = C approach 5), 5 FNO / U-Net (S0 = C approach 6). "
         "Cells: test rollout nRMSE (validation); `(!)` = test/val > 2x.", ""]
    for s in ("S0", "S1", "S2"):
        c, p = ctx(res, "coarse", dkey(s)), ctx(res, "persistence", dkey(s))
        s1 = D[(s, "s1", None)]
        L += [f"**{s}**: coarse scheme with exact reaction (floor) {f(c['nrmse_rollout'])}, persistence "
              f"{f(p['nrmse_rollout'])}, setup 1 {f(s1['nrmse_rollout'])} ({s1['params_total']} params, "
              f"{s1['flops_per_time_unit'] / 1e6:.0f} MFLOP / time unit, no training)", "",
              "| setup | params (trainable) | MFLOP / time unit | N = 1 | N = 10 | N = 100 | train FLOPs (N = 100) | train wall-clock h (N = 100) |",
              "|---|---|---|---|---|---|---|---|"]
        for st in ("s2", "s3", "s4", "s4r1", "FNO", "U-Net"):
            rs = [D.get((s, st, n)) for n in (1, 10, 100)]
            r0 = next((r for r in rs if r), None)
            if r0 is None:
                continue
            fl, w = tcost(rs[-1] or r0)
            cells = [f"{f(r['nrmse_rollout'])} ({f(r.get('val_nrmse_rollout'))}){flag(r)}" if r else "–" for r in rs]
            name = {"s4": "setup 4 (fixed)", "s4r1": "setup 4, round 1 (superseded)"}.get(st) or (
                f"setup {st[1]}" if st.startswith("s") else f"5 {st}")
            L.append(f"| {name} | {r0['params_total']} ({r0.get('params_trainable', r0['params_total'])}) | "
                     f"{r0['flops_per_time_unit'] / 1e6:.1f} | " + " | ".join(cells) +
                     f" | {f(fl, 1)} | {'–' if w is None else f'{w / 3600:.2f}'} |")
        L.append("")
    return L


def table_sweep(p5) -> list[str]:
    rs = sorted((r for r in p5 if r.get("variant", "").startswith("pp-setup4-lr")),
                key=lambda r: float(r["variant"].split("lr")[1]))
    L = ["**Setup 4 LR sweep (S1, N = 100, 100,000 steps; chosen by validation: lr 1e-2)**", "",
         "| lr | test rollout (val) | train wall-clock (h) |", "|---|---|---|"]
    for r in rs:
        L.append(f"| {r['variant'].split('lr')[1]} | {f(r['nrmse_rollout'])} ({f(r.get('val_nrmse_rollout'))}){flag(r)} | "
                 f"{'–' if tcost(r)[1] is None else f'{tcost(r)[1] / 3600:.2f}'} |")
    return L + [""]


def table_exact(p5, res) -> list[str]:
    from src.eval.eval_fisher_kpp import tag
    L = ["## Approach 3 with the exact logistic reaction step (a3-lie, a3-strang; built 2026-12-08, no training)", "",
         "Test rollout nRMSE (validation). Approach 3 (Euler) = phase 1 build (u^2 interpolant, explicit Euler), test from "
         "phase 1. Coarse rows: NumPy schemes with the exact reaction (Lie, Strang) and explicit Euler, test split.", "",
         "| (nu, rho) | model | params (nonzero) | MFLOP / time unit | test step | test rollout (val) |",
         "|---|---|---|---|---|---|"]
    for nu, rho in PAIRS:
        c = res["r2"].get(tag(nu, rho), {})
        e = next((r for r in res["p1_a3"] if same(r["params"], nu, rho)), None)
        if e:
            L.append(f"| ({nu}, {rho:g}) | approach 3 (Euler) | {e['params_total']} ({e['params_nonzero']}) | "
                     f"{e['flops_per_time_unit'] / 1e6:.1f} | {f(e['nrmse_step'])} | {f(e['nrmse_rollout'])} |")
        for v in ("a3-lie", "a3-strang"):
            r = next((r for r in p5 if r.get("variant") == v and same(r["params"], nu, rho)), None)
            if r:
                L.append(f"| ({nu}, {rho:g}) | {v} | {r['params_total']} ({r['params_nonzero']}) | "
                         f"{r['flops_per_time_unit'] / 1e6:.1f} | {f(r['nrmse_step'])} | "
                         f"{f(r['nrmse_rollout'])} ({f(r.get('val_nrmse_rollout'))}){flag(r)} |")
        for k, lab in (("coarse_euler", "coarse Euler"), ("coarse_lie", "coarse Lie"), ("coarse_strang", "coarse Strang")):
            if k in c:
                L.append(f"| ({nu}, {rho:g}) | {lab} (NumPy) | – | – | {f(c[k]['nrmse_step'])} | {f(c[k]['nrmse_rollout'])} |")
    return L + [""]


THEMES = {"light": {"bg": "#fbfaf7", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
                    "axis": "#c3c2b7"},
          "dark": {"bg": "#16181a", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
                   "axis": "#383835"}}


def _style(plt, th):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "text.color": th["ink"],
                         "axes.labelcolor": th["ink2"], "xtick.color": th["muted"], "ytick.color": th["muted"],
                         "axes.edgecolor": th["axis"]})


def _ax(ax, th):
    ax.set_facecolor(th["bg"])
    ax.grid(True, color=th["grid"], lw=0.6, which="major")
    ax.set_axisbelow(True)
    ax.set_xscale("log")
    ax.set_yscale("log")


def figures(p5, p1_6, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGDIR.mkdir(parents=True, exist_ok=True)
    D = d_rows(p5)
    labs1 = {"4": "4: hand-built + training", "5": "5: random init", "FNO": "6: FNO", "U-Net": "6: U-Net"}
    labs2 = {"s2": "2: known part programmed", "s3": "3: reaction learned", "s4": "4: random init",
             "FNO": "5: FNO", "U-Net": "5: U-Net"}
    for theme, th in THEMES.items():
        _style(plt, th)
        fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
        fig.patch.set_facecolor(th["bg"])
        for ax, (nu, rho) in zip(axs, PAIRS):
            _ax(ax, th)
            for s in ("4", "5", "FNO", "U-Net"):
                pts = []
                for n in NS:
                    if n == 1000 and s in ("FNO", "U-Net"):
                        r = p1_6_rec(p1_6, s, nu, rho)
                    else:
                        v = "v2-100k" if n == 1000 else f"data-N{n}"
                        r = next((r for r in p5 if r.get("variant") == v and series(r) == s and same(r["params"], nu, rho)), None)
                    if r:
                        pts.append((n, r["nrmse_rollout"]))
                ax.plot(*zip(*pts), marker=MARKERS[s], color=COLORS[s], lw=1.6, ms=5, label=labs1[s])
            c = ctx(res, "coarse", str(("FK", nu, rho)))["nrmse_rollout"]
            ax.axhline(c, color=th["muted"], ls="--", lw=1)
            ax.text(1.1, c * 1.3, "coarse scheme", color=th["muted"], fontsize=8)
            ax.set_title(f"nu = {nu:g}, rho = {rho:g}", color=th["ink"], fontsize=9)
            ax.set_xlabel("training trajectories N")
            ax.set_xticks(NS, ["1", "10", "100", "1000"])
        axs[0].set_ylabel("test rollout nRMSE (t ≤ 1)")
        fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper center", ncol=4)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(FIGDIR / f"phase5_test_vs_ntrain_{theme}.png", dpi=150, facecolor=th["bg"])
        plt.close(fig)
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
        fig.patch.set_facecolor(th["bg"])
        names = {"S0": "S0 Fisher-KPP", "S1": "S1 spruce budworm", "S2": "S2 sine variant"}
        for ax, s in zip(axs, ("S0", "S1", "S2")):
            _ax(ax, th)
            for st in ("s2", "s3", "s4", "FNO", "U-Net"):
                pts = [(n, D[(s, st, n)]["nrmse_rollout"]) for n in (1, 10, 100) if (s, st, n) in D]
                if pts:
                    ax.plot(*zip(*pts), marker=MARKERS[st], color=COLORS[st], lw=1.6, ms=5, label=labs2[st])
            c = ctx(res, "coarse", dkey(s))["nrmse_rollout"]
            ax.axhline(c, color=th["muted"], ls="--", lw=1)
            ax.text(1.05, c * 1.3, "coarse scheme, exact reaction", color=th["muted"], fontsize=8)
            ax.set_title(names[s], color=th["ink"], fontsize=9)
            ax.set_xlabel("training trajectories N")
            ax.set_xticks((1, 10, 100), ["1", "10", "100"])
        axs[0].set_ylabel("test rollout nRMSE (t ≤ 1)")
        fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper center", ncol=5)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(FIGDIR / f"phase5_pp_test_vs_ntrain_{theme}.png", dpi=150, facecolor=th["bg"])
        plt.close(fig)

# ---------------------------------------------------------------- round 3: phase 5 E (solver + learned correction)
RES3_TIMING = ROOT / "results" / "phase5" / "timing_r3.json"
E_MODELS = (("ude-unknown", "E-A ude-unknown"), ("ude-full", "E-B ude-full"), ("sitl", "E-C sitl"))


def e_rec(p5, s, m, n):
    rid = f"{s}_{m}-lr1e-2" if (s == "S1" and n == 100 and not m.startswith("euler")) else f"{s}_{m}-N{n}"
    return next((r for r in p5 if r.get("run_id") == rid), None)


def mflop(r) -> str:
    return f"{r['flops_per_time_unit'] / 1e6:.1f}"


def table_e(p5, res) -> list[str]:
    D = d_rows(p5)
    L = ["## E: differentiable solver + learned correction (UDE, Solver-in-the-Loop; round 3, 2026-12-09)", "",
         "S(u) = u + dt (nu L u + R_known(u)) by formula (no hinge banks), plus a learned term: E-A `ude-unknown` pointwise "
         "MLP 1-32-32-1 for R_unknown, E-B `ude-full` the same MLP for all of R, E-C `sitl` CNN 1-16-16-1 (kernel 5) "
         "correction. Training note `docs/findings/2026-12-08_phase5_ude.md` (lr 1e-2 chosen on S1 N = 100 validation; "
         "S1 N = 100 = the chosen sweep run). Setups 2/3 from D. Cells: test rollout nRMSE (validation); `(!)` = test/val > 2x.", ""]
    for s in ("S0", "S1", "S2"):
        c = ctx(res, "coarse", dkey(s))
        L += [f"**{s}**: coarse scheme with exact reaction (floor) {f(c['nrmse_rollout'])}", "",
              "| model | params (trainable) | MFLOP / time unit | N = 1 | N = 10 | N = 100 |", "|---|---|---|---|---|---|"]
        rows = [("setup 2", [D.get((s, "s2", n)) for n in (1, 10, 100)]),
                ("setup 3", [D.get((s, "s3", n)) for n in (1, 10, 100)])]
        rows += [(lab, [e_rec(p5, s, m, n) for n in (1, 10, 100)]) for m, lab in E_MODELS]
        for lab, rs in rows:
            r0 = next((r for r in rs if r), None)
            if r0 is None:
                continue
            cells = [f"{f(r['nrmse_rollout'])} ({f(r.get('val_nrmse_rollout'))}){flag(r)}" if r else "–" for r in rs]
            L.append(f"| {lab} | {r0['params_total']} ({r0.get('params_trainable', r0['params_total'])}) | {mflop(r0)} | "
                     + " | ".join(cells) + " |")
        L.append("")
    sw = sorted((r for r in p5 if r.get("experiment") in ("E-A", "E-B", "E-C") and "-lr" in r.get("variant", "")),
                key=lambda r: (r["experiment"], float(r["variant"].split("lr")[1])))
    L += ["**E LR sweep (S1, N = 100; chosen by validation: lr 1e-2 for all three)**", "",
          "| model | lr | test rollout (val) |", "|---|---|---|"]
    L += [f"| {r['experiment']} {r['variant'].split('-lr')[0]} | {r['variant'].split('lr')[1]} | "
          f"{f(r['nrmse_rollout'])} ({f(r.get('val_nrmse_rollout'))}){flag(r)} |" for r in sw]
    return L + [""]


def table_ed(p5, res) -> list[str]:
    nu, rho = 0.001, 10.0
    c = res["r2"].get("nu0.001_rho10.0", {}) if res["r2"] else {}
    L = ["## E-D: explicit Euler + learned correction at Fisher-KPP (nu, rho) = (1e-3, 10)", "",
         "Test rollout nRMSE (validation). Approach 3 (Euler) from phase 1; approach 5 and U-Net from C (N = 100).", "",
         "| model | params (trainable) | MFLOP / time unit | N = 1 | N = 10 | N = 100 |", "|---|---|---|---|---|---|"]
    e = next((r for r in res["p1_a3"] if same(r["params"], nu, rho)), None)
    if e:
        L.append(f"| approach 3 (Euler), no data | {e['params_total']} (0) | {mflop(e)} | – | – | {f(e['nrmse_rollout'])} |")
    for v in ("a3-lie", "a3-strang"):
        r = next((r for r in p5 if r.get("variant") == v and same(r["params"], nu, rho)), None)
        if r:
            L.append(f"| {v}, no data | {r['params_total']} (0) | {mflop(r)} | – | – | "
                     f"{f(r['nrmse_rollout'])} ({f(r.get('val_nrmse_rollout'))}) |")
    for s in ("5", "U-Net"):
        r = next((r for r in p5 if r.get("variant") == "data-N100" and series(r) == s and same(r["params"], nu, rho)), None)
        if r:
            L.append(f"| {'approach 5' if s == '5' else 'U-Net'} | {r['params_total']} ({r['params_total']}) | {mflop(r)} | "
                     f"– | – | {f(r['nrmse_rollout'])} ({f(r.get('val_nrmse_rollout'))}){flag(r)} |")
    for m in ("euler+mlp", "euler+cnn"):
        rs = [e_rec(p5, "FK10", m, n) for n in (1, 10, 100)]
        r0 = next((r for r in rs if r), None)
        if r0:
            cells = [f"{f(r['nrmse_rollout'])} ({f(r.get('val_nrmse_rollout'))}){flag(r)}" if r else "–" for r in rs]
            L.append(f"| E-D {m} | {r0['params_total']} ({r0.get('params_trainable')}) | {mflop(r0)} | " + " | ".join(cells) + " |")
    if c:
        L.append(f"| coarse Euler / Lie / Strang (NumPy) | – | – | – | – | {f(c['coarse_euler']['nrmse_rollout'])} / "
                 f"{f(c['coarse_lie']['nrmse_rollout'])} / {f(c['coarse_strang']['nrmse_rollout'])} |")
    return L + [""]


def table_timing() -> list[str]:
    if not RES3_TIMING.exists():
        return []
    t = json.loads(RES3_TIMING.read_text())
    L = ["## Inference wall-clock (S1, context only)", "", f"{t['protocol']}. {t['hardware']}.", "",
         "| model | params | MFLOP / time unit (per trajectory) | CPU (s) | MPS (s) |", "|---|---|---|---|---|"]
    for lab, m in t["models"].items():
        mp = m.get("mps", {}).get("median_s")
        mf = "–" if "flops_per_time_unit" not in m else f"{m['flops_per_time_unit'] / 1e6:.1f}"
        L.append(f"| {lab} | {m.get('params_total', '–')} | "
                 f"{mf} | "
                 f"{m['cpu']['median_s']:.3g} | {'–' if mp is None else f'{mp:.3g}'} |")
    return L + [""]


def figure_e(p5, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = d_rows(p5)
    col = {"s2": COLORS["s2"], "s3": COLORS["s3"], "ude-unknown": "#1baf7a", "ude-full": "#eda100", "sitl": "#eb6834"}
    mk = {"s2": "o", "s3": "v", "ude-unknown": "^", "ude-full": "D", "sitl": "s"}
    lab = {"s2": "setup 2: known part programmed", "s3": "setup 3: reaction learned", "ude-unknown": "E-A: solver + MLP (unknown)",
           "ude-full": "E-B: solver + MLP (all of R)", "sitl": "E-C: solver + CNN"}
    names = {"S0": "S0 Fisher-KPP", "S1": "S1 spruce budworm", "S2": "S2 sine variant"}
    for theme, th in THEMES.items():
        _style(plt, th)
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
        fig.patch.set_facecolor(th["bg"])
        for ax, s in zip(axs, ("S0", "S1", "S2")):
            _ax(ax, th)
            for k in ("s2", "s3", "ude-unknown", "ude-full", "sitl"):
                rs = [(n, D.get((s, k, n)) if k.startswith("s") and k[1:].isdigit() else e_rec(p5, s, k, n)) for n in (1, 10, 100)]
                pts = [(n, r["nrmse_rollout"]) for n, r in rs if r]
                ax.plot(*zip(*pts), marker=mk[k], color=col[k], lw=1.6, ms=5, label=lab[k])
            c = ctx(res, "coarse", dkey(s))["nrmse_rollout"]
            ax.axhline(c, color=th["muted"], ls="--", lw=1)
            ax.text(1.05, c * 1.04, "coarse scheme, exact reaction", color=th["muted"], fontsize=8)
            ax.set_title(names[s], color=th["ink"], fontsize=9)
            ax.set_xlabel("training trajectories N")
            ax.set_xticks((1, 10, 100), ["1", "10", "100"])
        axs[0].set_ylabel("test rollout nRMSE (t ≤ 1)")
        fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper center", ncol=5)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(FIGDIR / f"phase5_ude_test_vs_ntrain_{theme}.png", dpi=150, facecolor=th["bg"])
        plt.close(fig)


def main():
    p5, p1_6, res = load()
    L = ["# Phase 5 test results (one-time evaluations, 2026-12-07, round 2 2026-12-08, round 3 2026-12-09)", "",
         "Code `src/eval/eval_phase5.py` (metrics as phase 1, `src/eval/eval_fisher_kpp.py`: 200-step rollout from "
         "t = 0 to t = 1, nRMSE mean over 100 test trajectories and 200 steps; networks float32 on CPU). Records: test "
         "fields filled in place in `results/runs.jsonl` (`evaluation_test`); per-time errors in "
         "`results/phase5/test_results.json`. Costs are copied from the build/training records. Figures: "
         "`docs/findings/figures/phase5_test_vs_ntrain_{light,dark}.png`, `phase5_pp_test_vs_ntrain_{light,dark}.png`. "
         "Round 2 (`src/eval/eval_phase5_r2.py`, briefs/phase5_eval2.md): fixed setup 4, its LR sweep, the 12 remaining C "
         "runs and a3-lie / a3-strang, each test split run once; round 1 models were not re-run. Round 3 "
         "(`src/eval/eval_phase5_r3.py`, briefs/phase5_eval3.md, 2026-12-09): the 39 phase 5 E records (blocks E, E-D), "
         "test split run once; inference timing in `results/phase5/timing_r3.json`; figure "
         "`phase5_ude_test_vs_ntrain_{light,dark}.png` (separate: the E series lie on top of setups 2/3).", ""]
    L += table_a(p5, res) + table_b(p5) + table_c(p5, p1_6) + table_exact(p5, res) + table_d(p5, res) + table_sweep(p5)
    L += table_e(p5, res) + table_ed(p5, res) + table_timing()
    SUMMARY.write_text("\n".join(L) + "\n")
    figures(p5, p1_6, res)
    figure_e(p5, res)
    print(f"wrote {SUMMARY.relative_to(ROOT)} and figures")


if __name__ == "__main__":
    main()
