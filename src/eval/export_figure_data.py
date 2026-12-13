"""Write the data behind every data figure of the post as CSV files (one file per figure).

Run in the original repository, where data/ (trajectories, trained models) exists:

  scripts/run_limited.sh uv run python -m src.eval.export_figure_data OUTDIR [name ...]

Sources: results/runs.jsonl, results/phase5_summary.md and results/phase5/F_noise_tables_test.md (both
generated from runs.jsonl by src/eval/report_phase5.py and src/eval/eval_phase5_r4.py),
results/phase5/rho10_dt_dx_check.json, the validation/test trajectories under data/, the trained models
under data/models/ and the LLM prediction under llm_runs/. Only validation data are rolled out again;
test data are read for figure 18 (an LLM answer already scored) and figure 19 (stored metrics).
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAIRS = [(0.001, 1.0), (0.00025, 1.0), (0.001, 10.0), (0.00025, 10.0)]
G = lambda x: "" if x is None else (f"{x:.6g}" if isinstance(x, float) else x)


def write(out, name, header, rows):
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([G(v) for v in r])
    print(name, len(rows))


def runs():
    return [json.loads(re.sub(r"-?Infinity|NaN", "null", l)) for l in (ROOT / "results/runs.jsonl").read_text().splitlines()]


R = runs()
P1 = [r for r in R if r.get("phase") is None and r.get("test_case") == "fisher_kpp_1d"]
P5 = [r for r in R if r.get("phase") == 5 and r.get("test_case", "fisher_kpp_1d") == "fisher_kpp_1d"]


def same(r, nu, rho):
    p = r.get("params") or {}
    return "nu" in p and abs(float(p["nu"]) - nu) < 1e-12 and abs(float(p["rho"]) - rho) < 1e-12


def pick(rows, nu, rho, **kw):
    for r in rows:
        if same(r, nu, rho) and all((r.get(k) == v if not callable(v) else v(r)) for k, v in kw.items()):
            return r
    return None


def euler(nu, rho):
    return pick(P1, nu, rho, variant="1a-coarse-numpy")


# ---------------------------------------------------------------- fig 2
def fig02(out):
    from src.eval.eval_fisher_kpp import load_split
    rows = []
    for nu, rho in PAIRS:
        u, _ = load_split("val", nu, rho)
        u = u[0, ::2, ::2]                                     # trajectory 0, every 2nd step and grid point
        for i, row in enumerate(u):
            for j, v in enumerate(row):
                rows.append((nu, rho, round(0.01 * i, 4), j / 128, float(v)))
    write(out, "fig02_fisher_kpp_spacetime", ["nu", "rho", "t", "x", "u"], rows)


# ---------------------------------------------------------------- fig 4
def fig04(out):
    def kmin(nu, rho):
        rs = [r for r in P5 if r.get("variant") == "k-sweep" and same(r, nu, rho) and r.get("meets_1e-6_per_step")]
        return min(rs, key=lambda r: r["approximation"]["n_intervals"])
    series = {
        "Euler": euler,
        "WSPN": kmin,
        "WSPN-PT": lambda nu, rho: pick(P5, nu, rho, approach=4, variant="v2-100k"),
        "WSPN-Lie": lambda nu, rho: pick(P5, nu, rho, variant="a3-lie"),
        "WSPN-Strang": lambda nu, rho: pick(P5, nu, rho, variant="a3-strang"),
        "CNN-RI": lambda nu, rho: pick(P5, nu, rho, approach=5, variant="v2-100k"),
        "DNN-FNO": lambda nu, rho: pick(P1, nu, rho, approach=6, params_total=32527),
        "DNN-U-Net": lambda nu, rho: pick(P1, nu, rho, approach=6, params_total=27193),
        "UDE": lambda nu, rho: pick(P5, nu, rho, run_id="FK10_euler+mlp-N100"),
        "UDE-CNN": lambda nu, rho: pick(P5, nu, rho, run_id="FK10_euler+cnn-N100"),
    }
    rows = []
    for name, f in series.items():
        for nu, rho in PAIRS:
            r = f(nu, rho)
            if r and r.get("nrmse_rollout"):
                rows.append((name, nu, rho, r["params_total"], r["nrmse_rollout"]))
    write(out, "fig04_accuracy_vs_parameters", ["model", "nu", "rho", "params_total", "test_nrmse"], rows)


# ---------------------------------------------------------------- fig 5
def fig05(out):
    rows = []
    for nu, rho in PAIRS:
        rs = sorted((r for r in P5 if r.get("variant") == "k-sweep" and same(r, nu, rho)),
                    key=lambda r: r["approximation"]["n_intervals"])
        for r in rs:
            rows.append((nu, rho, r["approximation"]["n_intervals"], r["params_total"], r["nrmse_step_vs_coarse_max"],
                         r["approximation"]["bound_step_nrmse"], r["nrmse_rollout"], int(bool(r.get("meets_1e-6_per_step"))),
                         euler(nu, rho)["nrmse_rollout"]))
    write(out, "fig05_size_sweep", ["nu", "rho", "K", "params_total", "step_deviation_max", "step_bound",
                                    "test_nrmse", "meets_criterion", "euler_test_nrmse"], rows)


# ---------------------------------------------------------------- fig 6
def fig06(out):
    rows = []
    for nu, rho in PAIRS:
        for ap, name in ((4, "WSPN-PT"), (5, "CNN-RI")):
            r15 = pick(P1, nu, rho, approach=ap, variant="v2-rollout", val_nrmse_rollout=lambda r: r.get("val_nrmse_rollout"))
            r100 = pick(P5, nu, rho, approach=ap, variant="v2-100k")
            rows += [(name, nu, rho, 15000, r15["val_nrmse_rollout"]), (name, nu, rho, 100000, r100["val_nrmse_rollout"])]
    write(out, "fig06_training_budget", ["model", "nu", "rho", "training_steps", "val_nrmse"], rows)


# ---------------------------------------------------------------- fig 7
def fig07(out):
    def rec(name, nu, rho, n):
        if name in ("DNN-FNO", "DNN-U-Net"):
            pt = 32527 if name == "DNN-FNO" else 27193
            if n == 1000:
                return pick(P1, nu, rho, approach=6, params_total=pt)
            return pick(P5, nu, rho, approach=6, variant=f"data-N{n}", params_total=pt)
        ap = 4 if name == "WSPN-PT" else 5
        return pick(P5, nu, rho, approach=ap, variant="v2-100k" if n == 1000 else f"data-N{n}")
    rows = []
    for name in ("WSPN-PT", "CNN-RI", "DNN-FNO", "DNN-U-Net"):
        for nu, rho in PAIRS:
            for n in (1, 10, 100, 1000):
                r = rec(name, nu, rho, n)
                if r and r.get("nrmse_rollout"):
                    rows.append((name, nu, rho, n, r["nrmse_rollout"]))
    write(out, "fig07_error_vs_training_data", ["model", "nu", "rho", "n_train", "test_nrmse"], rows)


# ---------------------------------------------------------------- fig 8
def fig08(out):
    rows = [r for r in json.loads((ROOT / "results/phase5/rho10_dt_dx_check.json").read_text())["rows"]
            if r["rho"] == 10.0 and r.get("stable")]
    names = {"euler": "Euler (= WSPN)", "lie_exact_reaction": "WSPN-Lie", "strang_exact_reaction": "WSPN-Strang",
             "rk4": "RK4"}
    out_rows = [(names.get(r["method"], r["method"]), r["dt"], r["nx"], r["nrmse_rollout"]) for r in rows]
    # trained models at dt = 0.005, nx = 256 (validation, 100 training trajectories; runs.jsonl val_nrmse_rollout)
    out_rows += [("CNN-RI (trained, N = 100)", 0.005, 256, 1.39e-3), ("DNN-U-Net (trained, N = 100)", 0.005, 256, 3.63e-3)]
    write(out, "fig08_error_vs_time_step", ["method", "dt", "nx", "val_nrmse"], out_rows)


# ---------------------------------------------------------------- fig 10
def fig10(out):
    import torch
    from src.build import fisher_kpp_exact_reaction as exr
    from src.build import fisher_kpp_wsp as wsp
    from src.eval import eval_phase5 as ep5
    from src.eval import metrics
    from src.eval.eval_fisher_kpp import load_split
    nu, rho = 1e-3, 10.0
    u, _ = load_split("val", nu, rho)
    rec = [r for r in R if r.get("run_id") == "a5_nu0.001_rho10.0_data-N100"][-1]
    nets = {"wspn_euler": wsp.make_net(nu, rho).float(), "wspn_strang": exr.make_net("strang", nu, rho).float(),
            "cnn_ri_n100": ep5.torch_net(rec)[0].float()}
    roll = {k: wsp.net_rollout(n, u[:, 0], 200, torch.float32) for k, n in nets.items()}
    err = metrics.nrmse_per_time(roll["wspn_euler"][:, 1:], u[:, 1:]).mean(1)
    i = int(np.argsort(err)[len(err) // 2])                    # trajectory with the median WSPN error
    print("fig10 trajectory", i)
    rows = [(j / 256, float(u[i, -1, j]), *(float(roll[k][i, -1, j]) for k in nets)) for j in range(256)]
    write(out, "fig10_front_t1", ["x", "baseline", *nets], rows)


# ---------------------------------------------------------------- fig 11
def fig11(out):
    from src.reference.reactions import SYSTEMS
    u = np.linspace(0, 1, 201)
    rows = []
    for s, name in (("S0", "Fisher-KPP"), ("S2", "sine variant"), ("S1", "spruce budworm")):
        m = SYSTEMS[s]
        rows += [(name, float(x), float(a), float(b), float(c))
                 for x, a, b, c in zip(u, m.R_known(u), m.R_unknown(u), m.R_full(u))]
    write(out, "fig11_reaction_terms", ["system", "u", "R_known", "R_unknown", "R"], rows)


SYS = {"S0": "Fisher-KPP", "S1": "spruce budworm", "S2": "sine variant"}


# ---------------------------------------------------------------- figs 12, 13
def fig12_13(out):
    names = {"setup 2": "WSPN-PT (unknown)", "setup 3": "WSPN-PT (reaction)", "setup 4 (fixed)": "CNN-RI",
             "5 FNO": "DNN-FNO", "5 U-Net": "DNN-U-Net", "E-A ude-unknown": "UDE (unknown)",
             "E-B ude-full": "UDE (reaction)", "E-C sitl": "UDE-CNN"}
    num = r"([0-9.]+e[+-][0-9]+)"
    md = (ROOT / "results/phase5_summary.md").read_text()
    rows, seen = [], set()
    for sec, end in (("## D:", "**Setup 4 LR sweep"), ("## E:", "**E LR sweep")):
        body = md[md.index(sec):md.index(end, md.index(sec))]
        for block in body.split("**S")[1:]:
            s = "S" + block[0]
            if (s, "floor") not in seen:
                seen.add((s, "floor"))
                rows.append((SYS[s], "Euler, exact reaction", "", "", float(re.search(r"floor\) " + num, block).group(1))))
            for line in block.splitlines():
                c = [x.strip() for x in line.strip().strip("|").split("|")]
                if c and c[0] in names and (s, c[0]) not in seen:
                    seen.add((s, c[0]))
                    vals = [float(re.match(num, x).group(1)) for x in c if re.match(num, x)]
                    p = int(re.match(r"([0-9]+)", c[1]).group(1))
                    rows += [(SYS[s], names[c[0]], p, n, v) for n, v in zip((1, 10, 100), vals[:3])]
    write(out, "fig12_13_partial_physics_vs_training_data", ["system", "model", "params_total", "n_train", "test_nrmse"], rows)


# ---------------------------------------------------------------- fig 14
def fig14(out):
    ser = {"setup2": "WSPN-PT (unknown)", "setup3": "WSPN-PT (reaction)", "ude-unknown": "UDE (unknown)",
           "ude-full": "UDE (reaction)", "sitl": "UDE-CNN"}
    f = r"([0-9.]+(?:e[+-][0-9]+)?)"
    md = (ROOT / "results/phase5/F_noise_tables_test.md").read_text()
    rows = []
    for sec in md.split("## ")[1:]:
        s = sec[:2]
        if s not in SYS:
            continue
        lines = [l for l in sec.splitlines() if l.startswith("|")]
        head = [c.strip() for c in lines[0].strip("|").split("|")]
        sig = [0.0 if h == "sigma 0" else float(h) for h in head[2:]]
        for l in lines[2:]:
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            if c[0] not in ser:
                continue
            for sg, v in zip(sig, c[2:]):
                m = re.match(f + r"(?: \[" + f + "-" + f + r"\])?$", v)
                if m and v != "-":
                    lo, hi = (m.group(2), m.group(3)) if m.group(2) else (None, None)
                    rows.append((SYS[s], ser[c[0]], int(c[1]), sg, float(m.group(1)),
                                 float(lo) if lo else None, float(hi) if hi else None))
    write(out, "fig14_error_vs_noise", ["system", "model", "n_train", "sigma", "test_nrmse", "repeat_min", "repeat_max"], rows)


# ---------------------------------------------------------------- figs 15-17
def fig15_17(out):
    from src.train import phase5_pp_train as ppt
    from src.train import phase5_ude as pu
    pp = {(s["system"], s["setup"], s["n_train"]): s["read_reaction"] for s in ppt.summaries() if s["setup"] in (2, 3)}
    ud = {}
    for s in pu.summaries():
        if s["model"] in ("ude-unknown", "ude-full") and (not s["sweep"] or s["lr_tag"] == "1e-2"):
            ud[(s["system"], 2 if s["model"] == "ude-unknown" else 3, s["n_train"])] = s["read_function"]
    rows = []
    for s in ("S0", "S2", "S1"):
        for setup in (2, 3):
            for src, model in ((pp, "WSPN-PT"), (ud, "UDE")):
                for n in (1, 100):
                    rf = src[(s, setup, n)]
                    ug, lg = np.asarray(rf["u"]), np.asarray(rf["learned"])
                    k = (ug >= 0) & (ug <= 1)
                    step = max(1, k.sum() // 200)
                    ug, lg = ug[k][::step], lg[k][::step]
                    tg, shift = ppt.modified_target(s, setup, ug)
                    term = "R_unknown" if setup == 2 else "R"
                    rows += [(SYS[s], term, model, n, float(a), float(b), float(c), float(d))
                             for a, b, c, d in zip(ug, lg, tg, shift)]
    write(out, "fig15_17_learned_reaction", ["system", "learned_term", "model", "n_train", "u", "learned", "true",
                                             "euler_shift"], rows)


# ---------------------------------------------------------------- fig 18
def fig18(out):
    case = "nu0.001_rho10.0_test00"
    pred = np.load(ROOT / "llm_runs/fisher_kpp" / case / "prediction.npy")
    ref = np.load(ROOT / "data/fisher_kpp/test/nu0.001_rho10.0.npz")["u"][0, :, ::2].astype(np.float64)
    rows = []
    for si, step in enumerate(range(20, 201, 20)):
        rows += [(round(0.1 * (si + 1), 2), j / 128, float(ref[step, j]), float(pred[si, j])) for j in range(128)]
    write(out, "fig18_llm_prediction", ["t", "x", "baseline", "llm"], rows)


# ---------------------------------------------------------------- fig 19
def fig19(out):
    pers, sch = [], []
    for r in ["gliders", "bubbles", "maze", "worms", "spirals", "spots"]:
        z = np.load(ROOT / f"data/eval_phase4/test/metrics_{r}.npz")
        pers.append(z["one_persistence"].mean(-1)); sch.append(z["one_3"].mean(-1))
    t = (np.arange(np.concatenate(pers).shape[1]) + 4) * 10
    rows = []
    for name, y in (("copy last frame", np.concatenate(pers)), ("numerical scheme = WSPN", np.concatenate(sch))):
        q25, med, q75 = np.percentile(y, [25, 50, 75], 0)
        rows += [(name, int(a), float(b), float(c), float(d)) for a, b, c, d in zip(t, med, q25, q75)]
    write(out, "fig19_well_one_step_error", ["method", "time", "median_vrmse", "q25_vrmse", "q75_vrmse"], rows)


# ---------------------------------------------------------------- fig 20
def fig20(out):
    import torch, jax, jax.numpy as jnp, equinox as eqx
    from src.build import gray_scott_wsp as gw
    from src.train import posttrain_gray_scott as pt
    from src.train import baselines_gray_scott as b6
    r, ns = "maze", 30
    f, k = gw.REGIMES[r]
    y = np.load(ROOT / "data/gray_scott/val" / f"{r}.npz")["u"][:1, :ns + 1, :, ::2, ::2].astype(np.float32)

    def roll(net, y0):
        net = net.float().eval(); res = []
        xs = torch.tensor(y0)
        with torch.no_grad():
            for _ in range(ns):
                for _ in range(10):
                    xs = net(xs)
                res.append(xs.numpy())
        return np.stack(res, 1)

    preds = {"WSPN": roll(gw.make_net(f, k, dtype=torch.float32), y[:, 0]), "WSPN-PT": roll(pt.load_trained(4, r), y[:, 0])}
    for m, name in [("unet", "DNN-U-Net"), ("fno", "DNN-FNO")]:
        cfg = b6.load_cfg(ROOT / "src/train/configs/gray_scott" / f"{m}_{r}.json")
        net = eqx.tree_deserialise_leaves(ROOT / "data/models/approach6_gs" / f"{m}_{r}.eqx",
                                          b6.make_net(cfg, jax.random.PRNGKey(0)))
        preds[name] = np.asarray(b6.rollout_fn(net, ns)(jnp.asarray(y[:, 0])))[:, -ns:]
    imgs = {"Baseline": y[0, [5, 15, 30], 1], **{n: p[0, [4, 14, 29], 1] for n, p in preds.items()}}
    rows = []
    for name, im in imgs.items():
        for tt, a in zip((50, 150, 300), im):
            rows += [(name, tt, i, j, round(float(a[i, j]), 5)) for i in range(a.shape[0]) for j in range(a.shape[1])]
    write(out, "fig20_gray_scott_maze", ["model", "t", "iy", "ix", "B"], rows)


ALL = {"fig02": fig02, "fig04": fig04, "fig05": fig05, "fig06": fig06, "fig07": fig07, "fig08": fig08, "fig10": fig10,
       "fig11": fig11, "fig12_13": fig12_13, "fig14": fig14, "fig15_17": fig15_17, "fig18": fig18, "fig19": fig19,
       "fig20": fig20}

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    for name in sys.argv[2:] or ALL:
        ALL[name](out)
