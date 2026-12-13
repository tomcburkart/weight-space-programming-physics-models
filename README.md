<h3 align="center">Weight-space programming for network-based physics modeling</h3>

<p align="center">Tom Burkart</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-5D5C57?style=flat-square" alt="MIT license"></a>
</p>

## Overview

Can an LLM write the weights of a neural network that *is* a numerical solver? This repository holds the code, results and figure data behind the [blog post](POST_URL).

Claude (Opus 5.5) writes the weights of a small looped convolutional network by hand: one pass through the network is one explicit Euler step of a reaction–diffusion equation. Linear terms map onto weights exactly; nonlinear terms become ReLU layers with fixed, evenly spaced breakpoints. No weight is fitted. We call this a weight-space programmed network (WSPN). The written network can then be post-trained with gradient descent (WSPN-PT), and parts of it that are unknown can be learned from data while the known parts stay written.

The main test case is the 1D Fisher–KPP equation with periodic boundaries. The WSPN is compared against the numerical scheme, the same architecture from random weights (CNN-RI), FNO and U-Net (APEBench), universal differential equations (UDEs) and direct LLM predictions. A 2D Gray–Scott outlook closes the post. All experiments were run by Claude Code sessions.

## Results

| Question | Result in the post |
| --- | --- |
| Can a written network match the solver? (Fig. 4, 5) | At ρ = 1 the WSPN has 331 parameters and a test nRMSE of 5.4 × 10⁻⁴, the same as the Euler scheme it encodes (5.1 × 10⁻⁴). FNO (32,527 parameters) and U-Net (27,193) trained on 1,000 trajectories reach 8.6 × 10⁻³ and 8.2 × 10⁻³. |
| Does post-training help? (Fig. 6, 7) | WSPN-PT reaches 3.9–4.5 × 10⁻⁴ at ρ = 1 with 806 parameters, below the scheme's own error. CNN-RI with the same architecture and budget stays at 0.6–2 × 10⁻². |
| Discretization artifacts (Fig. 8–10) | At ρ = 10 the Euler step dominates the error. Writing the exact reaction step (WSPN-Strang) lowers the test error from 1.2 × 10⁻² to 0.8–1.8 × 10⁻³. |
| Partially known mechanisms (Fig. 11–13) | With the known part written and the unknown part learned, 10 training trajectories give 4.0–5.1 × 10⁻⁴ on all three systems. CNN-RI, U-Net and FNO give 1.2 × 10⁻² to 0.46. Pointwise UDEs are on par with WSPN-PT; the UDE with a CNN correction is up to 40 % better. |
| Noisy training data (Fig. 14) | Noise of σ = 10⁻⁴ does not change the error; σ = 10⁻³ raises it by 30–80 %. Above about 3 × 10⁻³ the test error is about σ, and 10 times more data lowers it by at most about 20 % for WSPN-PT. |
| Reading the physics back out (Fig. 15–17) | The learned reaction terms can be read directly from the weights and lie close to the true terms. |
| Direct LLM predictions (Fig. 18) | Asked for the solution directly, the LLM gives plausible fronts: nRMSE 2.5 × 10⁻² in the example shown, against 0.65 for copying the initial state. |
| Gray–Scott 2D (Fig. 19, 20) | On The Well, the written network equals the numerical scheme (one-step error about 0.02, published FNO 0.030 and U-Net 0.047). |

## Quickstart

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tomcburkart/weight-space-programming-physics-models
cd weight-space-programming-physics-models
uv sync
```

Draw all figures of the post from the stored figure data:

```bash
uv run --with jupyter jupyter lab notebooks/figures.ipynb
```

Build the written Fisher–KPP network and check it against the NumPy Euler scheme (no data needed):

```bash
uv run python -m src.build.fisher_kpp_wsp
```

## Reproducing the experiments

Every module documents its command line in its docstring. The trajectories are not part of this repository; the `src/reference/generate_*.py` scripts regenerate them with Exponax. Training ran on an Apple M-series laptop (PyTorch MPS); timings in the records refer to that machine.

| Post section | Code | Figures |
| --- | --- | --- |
| 2 Toy model: Fisher–KPP | `src/reference/exponax_fisher_kpp.py`, `src/reference/generate_fisher_kpp.py` | 2 |
| 3 Writing the network | `src/build/fisher_kpp_wsp.py` (checks itself against `src/reference/coarse_scheme.py`) | 3 |
| 4.1 Direct writing | `src/build/fisher_kpp_sweep.py`, `src/eval/eval_fisher_kpp.py` | 4, 5 |
| 4.2 Post-training | `src/train/posttrain_fisher_kpp_v2.py`, `src/train/phase5_budget_data.py`, `src/train/baselines_fisher_kpp.py` | 6, 7 |
| 5 Discretization artifacts | `src/eval/rho10_dt_dx_check.py`, `src/build/fisher_kpp_exact_reaction.py` | 8–10 |
| 6.1–6.2 Partially known mechanisms | `src/reference/reactions.py`, `src/reference/generate_partial_physics.py`, `src/build/reaction_wsp.py`, `src/train/phase5_pp_train.py` | 11, 12 |
| 6.3 UDE comparison | `src/train/phase5_ude.py` | 13 |
| 6.4 Noisy training data | `src/train/phase5_noise.py`, `src/train/phase5_noise_report.py` | 14 |
| 6.5 Reading the physics back out | `src/train/phase5_pp_train.py`, `src/train/phase5_ude.py` (read-outs in the run summaries) | 15–17 |
| 7 Direct LLM predictions | `src/eval/llm_baseline.py`, raw material in `llm_runs/` | 18 |
| 8 Gray–Scott | `src/reference/generate_gray_scott.py`, `src/build/gray_scott_wsp.py`, `src/build/well128_wsp.py`, `src/train/posttrain_gray_scott.py`, `src/eval/eval_well128.py` | 19, 20 |
| Test evaluation (once per phase) | `src/eval/eval_phase5.py`, `src/eval/eval_phase5_r2.py` to `eval_phase5_r4.py` | |
| Figure data | `src/eval/export_figure_data.py` (needs the regenerated data and models) | all |

Section 8 also uses the Gray–Scott data of [The Well](https://polymathic-ai.org/the_well/), which has to be downloaded separately (see `src/eval/well_data_check.py`).

## Repository layout

```
src/
  reference/      Exponax reference data, the NumPy Euler scheme, the reaction systems of section 6
  build/          weight-space programmed networks (written weights, no fitting)
  train/          post-training, random init, APEBench baselines, UDEs, noisy data (configs/ holds the recipes)
  eval/           metrics, FLOP counting, test evaluation, LLM baseline, figure data export
results/          one JSON record per run, token use per session (see results/README.md)
figure_data/      one CSV file per figure of the post (see figure_data/README.md)
notebooks/        figures.ipynb draws every data figure from figure_data/
llm_runs/         prompts, raw answers and transcripts of the direct LLM predictions (section 7)
```

No trajectories or model weights are included. Every written network is rebuilt deterministically by its build script.

## Acknowledgements

The idea of weight-space programming follows [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).


## License

MIT, see [LICENSE](LICENSE).
