# Results

This folder contains the raw records behind the numbers in the post.

## runs.jsonl

- **Purpose:** Records every run of the post: builds, training runs, evaluations and LLM predictions.
- **Method:** Each session added one JSON record for each run. We evaluated test data one time for each phase, after model selection on validation data, and added the test values to the records. Records of a grid-coarsening study that is not part of the post are removed.
- **Contents:** One JSON object for each line. The most important fields are:
  - `approach`: 1 numerical scheme, 2 LLM without tools, 3 WSPN (written weights), 4 WSPN-PT (written, then trained), 5 CNN-RI (same architecture, random weights), 6 FNO or U-Net (APEBench).
  - `test_case`, `params` (PDE parameters), `phase`, `variant`, `run_id`, `setup` (section 6: 2 = known part written, unknown part learned; 3 = full reaction learned; 4 = random weights).
  - `nrmse_rollout` and `nrmse_step` (test data, full trajectory and one step); `val_*` (validation data).
  - `params_total`, `params_nonzero`, `params_trainable`, `flops_per_time_unit`, `peak_memory_mb`, `wallclock_s_per_time_unit`.
  - `training_cost`, `build_cost`, `llm_settings` (model and settings of each LLM call), `selection`, `note`.

Model names in the post and labels in the records:

| Name in the post | Label in the records |
| --- | --- |
| Baseline (ground truth) | reference data (`src/reference/exponax_*.py`) |
| Euler | approach 1, variant `1a-coarse-numpy` |
| LLM (direct prediction) | approach 2 |
| WSPN | approach 3 |
| WSPN-PT | approach 4 |
| CNN-RI | approach 5; section 6: setup 4 |
| DNN-FNO, DNN-U-Net | approach 6 |
| WSPN-Lie, WSPN-Strang | variants `a3-lie`, `a3-strang` |
| WSPN-PT (unknown), WSPN-PT (reaction) | variants `pp-setup2-*`, `pp-setup3-*` |
| UDE (unknown), UDE (reaction), UDE-CNN | models `ude-unknown`, `ude-full`, `sitl` |
| Noisy training data (section 6.4) | variants `*-noise{sigma}-*` |

## session_tokens.jsonl

- **Purpose:** Gives the LLM cost of the study (section 7).
- **Method:** We counted the tokens of each Claude Code session from its transcript and calculated the cost at API list prices.
- **Contents:** One JSON object for each session: `role` (build, train, evaluate, LLM baseline), `description`, `phase`, token counts by type, `tokens_total`, `api_list_usd_equivalent`, `models`.

## phase5/F_noise_readout.json

- **Purpose:** Shows what the learned reaction term becomes when the training data contain noise (section 6.4).
- **Method:** We read the learned term from each model of the noise experiment and compared it with the true term.
- **Contents:** `S_setup2_N10_learned_R_unknown`: for each system and noise level (10 training trajectories), the learned value at u = 0 (`at_u0`) and the learned minus the true value at u = 1 (`minus_true_at_u1`). `readout_errors`: for each noise run, the RMS and maximum error of the learned term on [0, 1] and on the range of the training data, and the errors at u = 0 and u = 1.
