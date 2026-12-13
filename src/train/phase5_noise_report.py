"""Phase 5 F write-up (brief briefs/phase5_F_noise.md, Addendum 4): records, read-out errors, figures, tables.

Rerunnable: records are appended only for run ids not yet in results/runs.jsonl (repeats get added on the next run);
figures and tables are regenerated from all finished runs. CPU only (torch threads 1), reads summaries and weights.
Validation only: nothing here opens a test split.

  CPU_LIMIT_THREADS=1 scripts/run_limited.sh uv run python -m src.train.phase5_noise_report
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.reference.reactions import SYSTEMS
from src.train import phase5_budget_data as pbd
from src.train import phase5_noise as pn
from src.train import phase5_pp_train as ppt
from src.train import phase5_ude as ude

ROOT = Path(__file__).resolve().parents[2]
DETAIL = ROOT / "results" / "phase5" / "F_noise_train.jsonl"
TABLES = ROOT / "results" / "phase5" / "F_noise_tables.md"
READOUT = ROOT / "results" / "phase5" / "F_noise_readout.json"
FIGDIR = ROOT / "docs" / "findings" / "figures"
SERIES = ("setup2", "setup3", "ude-unknown", "ude-full", "sitl")
SERIES_LABEL = {"setup2": "WSPN setup 2 (known summand written)", "setup3": "WSPN setup 3 (whole reaction learned)",
                "ude-unknown": "UDE, unknown summand (E-A)", "ude-full": "UDE, whole reaction (E-B)",
                "sitl": "Solver-in-the-Loop CNN (E-C)"}
COLORS = {"light": {"setup2": "#1c5cab", "setup3": "#d9661f", "ude-unknown": "#2e8b57", "ude-full": "#8a56c9",
                    "sitl": "#7a7972"},
          "dark": {"setup2": "#6aa3f0", "setup3": "#f09a55", "ude-unknown": "#5cc287", "ude-full": "#b08be0",
                   "sitl": "#a9a8a0"}}
SIGMA0_X = 3e-5                       # x position of the noise-free (D3 / E) value on the log axis


def series_of(s: dict) -> str:
    return s["model"] if "model" in s else f"setup{s['setup']}"


def summaries() -> list[dict]:
    out = []
    for f in sorted(pn.OUT.glob("*/DONE.json")):
        if f.parent.name.startswith("_"):
            continue
        out.append(json.loads((f.parent / "summary.json").read_text()))
    return out


def function_errors(u: np.ndarray, learned: np.ndarray, target, lo: float, hi: float) -> dict:
    res = {}
    for name, m in (("[0,1]", (u >= 0) & (u <= 1)), ("visited", (u >= lo) & (u <= hi))):
        e = learned[m] - target(u[m])
        res[name] = {"rms": float(np.sqrt(np.mean(e**2))), "max_abs": float(np.abs(e).max())}
    return res


def readout_errors(s: dict) -> dict | None:
    """Learned pointwise function vs its true target (setup 2 / ude-unknown: R_unknown; setup 3 / ude-full: R_full)."""
    sysm = SYSTEMS[s["system"]]
    if "model" in s:
        rf = s["read_function"]
        if "learned" not in rf:
            return None                                   # sitl: CNN correction, no pointwise function
        target_name = "R_unknown" if s["model"] == "ude-unknown" else "R_full"
        u, f = np.asarray(rf["u"]), np.asarray(rf["learned"])
    else:
        rf = s["read_reaction"]
        target_name = rf["target_of_learned_bank"]
        u, f = np.asarray(rf["u"]), np.asarray(rf["learned"])
    target = sysm.R_unknown if target_name == "R_unknown" else sysm.R_full
    lo, hi = rf["train_u_range"]
    e = function_errors(u, f, target, lo, hi)
    i0, i1 = int(np.argmin(np.abs(u))), int(np.argmin(np.abs(u - 1)))
    return {"target": target_name, "grid_points": int(len(u)), "train_u_range_noisy": [lo, hi], **e,
            "learned_minus_true_at_u0": float(f[i0] - target(u[i0:i0 + 1])[0]),
            "learned_minus_true_at_u1": float(f[i1] - target(u[i1:i1 + 1])[0])}


# ---------------------------------------------------------------- records
def record(s: dict, cfg: dict, tags: dict) -> dict:
    from src.eval.records import hardware
    if "model" in s:
        r = ude.record({**s, "experiment": "F"}, tags)
    else:
        r = ppt.record_net(s, cfg)
        r["training_cost"]["device"] = f"{s['device']} ({hardware()}), torch threads 2, 4 processes sharing the GPU"
        r["training_cost"]["lr_sweep"] = "none (LR 1e-3, as D3)"
    rep = s.get("noise", {}).get("rep", 0)
    sig = pn.sig(s["sigma"])
    r.update({
        "experiment": "F", "variant": s["variant"], "sigma": s["sigma"], "rep": rep, "noise": s["noise"],
        "label": r["label"] + f", training/validation data with Gaussian noise sigma {sig}" + (f", repeat {rep}" if rep else ""),
        "note": "test fields null: validation only (training session); val_* on the NOISY validation split (selection), "
                "val_clean_* = selected checkpoint on the clean validation split; test pending (one clean test evaluation)",
        "val_clean_nrmse_rollout": s["val_clean"]["nrmse_rollout"],
        **{f"val_clean_{k}": v for k, v in pbd._val_fields(s["val_clean"]).items() if k != "nrmse_rollout"},
        "readout_error": readout_errors(s),
        "llm_settings": {**r["llm_settings"], "role": "phase 5 F training session (Claude Code subagent) wrote the "
                         "noisy-data driver and ran it; setups 2/3 start from the closed-form D2 build, UDE variants as E"},
    })
    r["provenance"].update(script="src/train/phase5_noise.py (+ src/train/phase5_noise_report.py)",
                           schedule=pbd.rel(pn.SCHEDULE), detail=pbd.rel(DETAIL))
    return r


def cmd_record(ss: list[dict]) -> int:
    from src.eval.records import RUNS, append
    cfg, tags = ppt.load_cfg(), ude.chosen_tags()
    seen = {json.loads(x).get("run_id") for x in RUNS.read_text().splitlines()} if RUNS.exists() else set()
    n = 0
    for s in ss:
        if s["id"] in seen:
            continue
        append(record(s, cfg, tags))
        slim = {k: v for k, v in s.items() if k not in ("loss_history_every100", "read_function", "read_reaction",
                                                         "train_indices", "checkpoints")}
        slim["checkpoints_best"] = min(s["checkpoints"], key=lambda c: c["val_nrmse_rollout"])
        with DETAIL.open("a") as fh:
            fh.write(json.dumps({"run_id": s["id"], "summary": slim}) + "\n")
        n += 1
    return n


# ---------------------------------------------------------------- noise-free references (D3, E), same clean val
def noise_free() -> dict:
    out = {}
    for sy in pn.SYSTEMS:
        for n in pn.NS:
            for k in (2, 3):
                f = ppt.OUT / f"{sy}_s{k}_N{n}" / "summary.json"
                if f.exists():
                    out[(sy, f"setup{k}", n)] = json.loads(f.read_text())["val"]["nrmse_rollout"]
    tags = ude.chosen_tags()
    for sy in pn.SYSTEMS:
        for v in pn.UDE_VARIANTS:
            for n in pn.NS:
                rid = f"S1_{v}-lr{tags[v]}" if (sy == "S1" and n == 100) else f"{sy}_{v}-N{n}"
                s = ude.summary(rid)
                if s is not None:
                    out[(sy, v, n)] = s["val"]["nrmse_rollout"]
    return out


def grid(ss: list[dict]) -> dict:
    """(system, series, sigma, N) -> {rep: clean val rollout nRMSE}."""
    g = defaultdict(dict)
    for s in ss:
        g[(s["system"], series_of(s), s["sigma"], s["n_train"])][s.get("noise", {}).get("rep", 0)] = \
            s["val_clean"]["nrmse_rollout"]
    return g


# ---------------------------------------------------------------- tables
def fmt(x) -> str:
    return "-" if x is None else f"{x:.2e}" if x < 1e-2 else f"{x:.3f}"


def cmd_tables(ss: list[dict], nf: dict) -> dict:
    g = grid(ss)
    sigmas = sorted({k[2] for k in g})
    lines = ["# Phase 5 F: clean-validation rollout nRMSE (selected on noisy validation), generated by "
             "src/train/phase5_noise_report.py", "",
             "Rep 0 values; where repeats exist the cell shows rep 0 [min-max over reps].", ""]
    for sy in pn.SYSTEMS:
        lines += [f"## {sy} {SYSTEMS[sy].label}", "",
                  "| series | N | sigma 0 | " + " | ".join(f"{x:g}" for x in sigmas) + " |",
                  "|---|---|---|" + "---|" * len(sigmas)]
        for se in SERIES:
            for n in pn.NS:
                cells = []
                for x in sigmas:
                    reps = g.get((sy, se, x, n))
                    if not reps:
                        cells.append("-")
                    elif len(reps) > 1:
                        v = list(reps.values())
                        cells.append(f"{fmt(reps.get(0))} [{fmt(min(v))}-{fmt(max(v))}]")
                    else:
                        cells.append(fmt(reps.get(0)))
                if any(c != "-" for c in cells):
                    lines.append(f"| {se} | {n} | {fmt(nf.get((sy, se, n)))} | " + " | ".join(cells) + " |")
        lines.append("")
    # setup 2 vs setup 3 gap (rep 0): (s3 - s2) / s3
    lines += ["## Setup-2 vs setup-3 gap, (setup3 - setup2) / setup3 of clean val rollout nRMSE (rep 0)", "",
              "| system | N | sigma 0 | " + " | ".join(f"{x:g}" for x in sigmas) + " |",
              "|---|---|---|" + "---|" * len(sigmas)]
    gap = {}
    for sy in pn.SYSTEMS:
        for n in pn.NS:
            row = []
            a0, b0 = nf.get((sy, "setup2", n)), nf.get((sy, "setup3", n))
            first = f"{(b0 - a0) / b0:+.0%}" if a0 and b0 else "-"
            for x in sigmas:
                a, b = g.get((sy, "setup2", x, n), {}).get(0), g.get((sy, "setup3", x, n), {}).get(0)
                if a is not None and b is not None:
                    gap[(sy, n, x)] = (b - a) / b
                    row.append(f"{(b - a) / b:+.0%}")
                else:
                    row.append("-")
            if any(c != "-" for c in row):
                lines.append(f"| {sy} | {n} | {first} | " + " | ".join(row) + " |")
    lines.append("")
    # read-out errors (rep 0)
    lines += ["## Read-out error of the learned pointwise function vs its true target (rep 0, N = 10)", "",
              "RMS on [0, 1] / learned - true at u = 0 / at u = 1.", "",
              "| system | series | sigma | RMS [0,1] | RMS visited | at u=0 | at u=1 |", "|---|---|---|---|---|---|---|"]
    for s in sorted(ss, key=lambda s: (s["system"], series_of(s), s["sigma"])):
        if s["n_train"] != 10 or s.get("noise", {}).get("rep", 0):
            continue
        e = readout_errors(s)
        if e:
            lines.append(f"| {s['system']} | {series_of(s)} | {s['sigma']:g} | {e['[0,1]']['rms']:.3g} | "
                         f"{e['visited']['rms']:.3g} | {e['learned_minus_true_at_u0']:+.3g} | "
                         f"{e['learned_minus_true_at_u1']:+.3g} |")
    TABLES.write_text("\n".join(lines) + "\n")
    return gap


# ---------------------------------------------------------------- figures
def style(plt, th):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": th["ink"], "axes.labelcolor": th["ink2"], "xtick.color": th["muted"],
                         "ytick.color": th["muted"], "axes.edgecolor": th["axis"]})


def axes(ax, th):
    ax.set_facecolor(th["bg"])
    ax.grid(True, color=th["grid"], lw=0.6)
    ax.set_axisbelow(True)


def fig_vs_sigma(ss: list[dict], nf: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    g = grid(ss)
    for theme, th in ppt.THEMES.items():
        style(plt, th)
        fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
        fig.patch.set_facecolor(th["bg"])
        for ax, sy in zip(axs, pn.SYSTEMS):
            axes(ax, th)
            for se in SERIES:
                c = COLORS[theme][se]
                mk = "o" if se.startswith("setup") else "s"
                for n in pn.NS:
                    pts = sorted((x, reps) for (a, b, x, nn), reps in g.items() if a == sy and b == se and nn == n)
                    if not pts or 0 not in pts[0][1]:
                        continue
                    xs = [x for x, _ in pts if 0 in _]
                    ys = [r[0] for _, r in pts if 0 in r]
                    main = n == 10
                    ax.plot(xs, ys, color=c, lw=1.8 if main else 0.9, alpha=1 if main else 0.3, marker=mk,
                            ms=4 if main else 2.5, zorder=3 if main else 2)
                    if main:
                        for x, reps in pts:
                            if len(reps) > 1:
                                v = list(reps.values())
                                ax.vlines(x, min(v), max(v), color=c, lw=2.2, alpha=0.6, zorder=4)
                        y0 = nf.get((sy, se, n))
                        if y0 is not None:
                            ax.plot([SIGMA0_X], [y0], marker=mk, mfc="none", mec=c, ms=6, mew=1.4, zorder=4)
                            ax.plot([SIGMA0_X, xs[0]], [y0, ys[0]], color=c, lw=0.8, ls=(0, (2, 2)), zorder=2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(SIGMA0_X / 1.8, 0.2)
            ticks = [SIGMA0_X, 1e-4, 1e-3, 1e-2, 1e-1]
            ax.set_xticks(ticks, ["0", "1e-4", "1e-3", "1e-2", "1e-1"])
            ax.minorticks_off()
            ax.axvline(np.sqrt(SIGMA0_X * 1e-4), color=th["axis"], lw=0.8)
            ax.set_title(f"{sy} {SYSTEMS[sy].label}", loc="left", color=th["ink"], fontsize=10)
            ax.set_xlabel("noise sigma (absolute, u in [0, 1])")
        axs[0].set_ylabel("clean-validation rollout nRMSE (200 steps)")
        hs = [Line2D([], [], color=COLORS[theme][se], lw=1.8, marker="o" if se.startswith("setup") else "s", ms=4,
                     label=SERIES_LABEL[se]) for se in SERIES]
        hs += [Line2D([], [], color=th["muted"], lw=1.8, label="N = 10"),
               Line2D([], [], color=th["muted"], lw=0.9, alpha=0.4, label="N = 1, 100"),
               Line2D([], [], color=th["muted"], lw=0, marker="o", mfc="none", label="noise-free (D3 / E), N = 10")]
        fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, fontsize=8, labelcolor=th["ink2"])
        fig.suptitle("Phase 5 F: accuracy on clean validation data vs training-noise level (selection on noisy "
                     "validation; bars: min-max over repeats where available)", x=0.01, ha="left", color=th["ink"],
                     fontsize=11)
        fig.tight_layout(rect=(0, 0.12, 1, 0.95))
        fig.savefig(FIGDIR / f"phase5_noise_vs_sigma_{theme}.png", dpi=150, facecolor=th["bg"])
        plt.close(fig)


def fig_readout(ss: list[dict]) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    by = {(s["system"], s["setup"], s["sigma"]): s for s in ss
          if "setup" in s and s["n_train"] == 10 and not s.get("noise", {}).get("rep", 0)}
    panels = []
    for sy in ("S1", "S0"):
        d3 = json.loads((ppt.OUT / f"{sy}_s2_N10" / "summary.json").read_text())["read_reaction"]
        cur = [(0.0, d3)] + sorted((x, s["read_reaction"]) for (a, k, x), s in by.items() if a == sy and k == 2)
        panels.append((sy, cur))
    summary = {}
    cmap = matplotlib.colormaps["viridis"]
    for theme, th in ppt.THEMES.items():
        style(plt, th)
        fig, axs = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
        fig.patch.set_facecolor(th["bg"])
        for j, (sy, cur) in enumerate(panels):
            top, bot = axs[0, j], axs[1, j]
            for ax in (top, bot):
                axes(ax, th)
            u = np.linspace(0, 1, 1001)
            sysm = SYSTEMS[sy]
            top.plot(u, sysm.R_unknown(u), color=th["ink"], lw=1.5, ls=(0, (4, 3)), zorder=5)
            bot.axhline(0, color=th["axis"], lw=1)
            sig_all = [x for x, _ in cur]
            hs = []
            for i, (x, rr) in enumerate(cur):
                ug, lg = np.asarray(rr["u"]), np.asarray(rr["learned"])
                m = (ug >= 0) & (ug <= 1)
                col = th["muted"] if x == 0 else cmap(0.1 + 0.8 * (i - 1) / max(1, len(cur) - 2))
                top.plot(ug[m], lg[m], color=col, lw=2, zorder=3)
                bot.plot(ug[m], lg[m] - sysm.R_unknown(ug[m]), color=col, lw=2, zorder=3)
                hs.append(Line2D([], [], color=col, lw=2, label="sigma 0 (D3)" if x == 0 else f"sigma {x:g}"))
                if theme == "light":
                    summary[f"{sy}_sigma{x:g}"] = {"at_u0": float(lg[np.argmin(np.abs(ug))]),
                                                   "minus_true_at_u1": float((lg - sysm.R_unknown(ug))[np.argmin(np.abs(ug - 1))])}
            hs.append(Line2D([], [], color=th["ink"], lw=1.5, ls=(0, (4, 3)), label=f"true {sysm.unknown_formula}"))
            top.legend(handles=hs, frameon=False, fontsize=7.5, labelcolor=th["ink2"], loc="best")
            top.set_title(f"{sy} {sysm.label}, setup 2, N = 10: learned unknown summand", loc="left",
                          color=th["ink"], fontsize=10)
            top.set_ylabel("R_unknown(u)")
            bot.set_ylabel("learned - true")
            bot.set_xlabel("u")
            bot.set_xlim(0, 1)
        fig.suptitle("Phase 5 F: the learned bank turns into a denoiser as training noise grows "
                     "(read from the weights, selected checkpoint)", x=0.01, ha="left", color=th["ink"], fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(FIGDIR / f"phase5_noise_readout_{theme}.png", dpi=150, facecolor=th["bg"])
        plt.close(fig)
    return summary


def main():
    import torch
    torch.set_num_threads(1)
    ss = summaries()
    n_new = cmd_record(ss)
    nf = noise_free()
    gap = cmd_tables(ss, nf)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig_vs_sigma(ss, nf)
    ro = fig_readout(ss)
    pbd.atomic_json(READOUT, {"S_setup2_N10_learned_R_unknown": ro,
                              "readout_errors": {s["id"]: readout_errors(s) for s in ss}})
    print(json.dumps({"runs": len(ss), "records_appended": n_new, "readout": ro,
                      "gap_N10": {f"{a}_{x:g}": round(v, 3) for (a, n, x), v in gap.items() if n == 10}}))


if __name__ == "__main__":
    main()
