# Figure data

This folder contains the data of the data figures in the post, one CSV file for each figure. `../notebooks/figures.ipynb` reads these files and draws the figures. `../src/eval/export_figure_data.py` writes them; it needs the regenerated trajectories and trained models.

Common terms:

- **nRMSE**: root-mean-square error, divided by the root-mean-square of the reference. "Full trajectory" means the mean over all 200 time steps of a rollout from t = 0 to t = 1.
- **Test data**: trajectories from fresh seeds. We used them one time only, after model selection on validation data.
- **Baseline**: the reference solution (Exponax ETDRK4, 1,024 grid points, downsampled to 256).
- **Euler**: the explicit Euler scheme on 256 grid points with Δt = 0.005. The WSPN encodes this scheme.
- **nu, rho**: diffusion coefficient ν and reaction rate ρ of the Fisher–KPP equation.
- **n_train**: the number of training trajectories.
- **params_total**: all stored numbers of a model (weights, biases, constants, buffers).

Empty cells mean "not applicable".

## fig02_fisher_kpp_spacetime.csv

- **Purpose:** Shows how the Fisher–KPP solution changes in time for the four parameter pairs (Fig. 2).
- **Method:** We took validation trajectory 0 of each pair. All four start from the same initial state. We kept every second time step and every second grid point.
- **Contents:** `nu`, `rho`, time `t` (0 to 1), position `x` (0 to 1, 128 points), concentration `u`.

## fig04_accuracy_vs_parameters.csv

- **Purpose:** Compares accuracy and model size of all models on Fisher–KPP (Fig. 4).
- **Method:** One test record for each model and parameter pair. For the WSPN, we used the smallest network that meets the build criterion (deviation from Euler below 10⁻⁶ per step). Trained models used 1,000 training trajectories; UDE and UDE-CNN used 100 and exist only for ν = 10⁻³, ρ = 10.
- **Contents:** `model`, `nu`, `rho`, `params_total`, `test_nrmse` (full trajectory).

## fig05_size_sweep.csv

- **Purpose:** Shows how the number of breakpoint intervals K controls size and accuracy of the WSPN (Fig. 5).
- **Method:** We built the WSPN for each K and each parameter pair. We compared one step against the NumPy Euler scheme and the full rollout against the Baseline (test data).
- **Contents:** `nu`, `rho`, `K`, `params_total`; `step_deviation_max` (maximum one-step deviation from Euler); `step_bound` (the closed-form bound h²/4 with h = 1/K, in the same units); `test_nrmse`; `meets_criterion` (1 if the step deviation is below 10⁻⁶); `euler_test_nrmse` (Euler against the Baseline).

## fig06_training_budget.csv

- **Purpose:** Shows the effect of a longer training on WSPN-PT and CNN-RI (Fig. 6).
- **Method:** Same models and data (1,000 training trajectories), trained for 15,000 and for 100,000 steps. Validation data.
- **Contents:** `model`, `nu`, `rho`, `training_steps`, `val_nrmse` (full trajectory).

## fig07_error_vs_training_data.csv

- **Purpose:** Shows how the test error changes with the quantity of training data (Fig. 7).
- **Method:** Each model was trained with 1, 10, 100 and 1,000 trajectories, then tested.
- **Contents:** `model`, `nu`, `rho`, `n_train`, `test_nrmse`.

## fig08_error_vs_time_step.csv

- **Purpose:** Shows that the time step Δt causes most of the Euler error at ρ = 10 (Fig. 8).
- **Method:** We ran the NumPy schemes at ν = 10⁻³, ρ = 10 for different Δt and grid sizes and compared them with the Baseline on validation data. Only stable runs are included. The two trained models are single values at Δt = 0.005 (100 training trajectories).
- **Contents:** `method`, `dt`, `nx` (grid points), `val_nrmse`.

## fig10_front_t1.csv

- **Purpose:** Shows the front lag of the Euler network and its removal by the exact reaction step (Fig. 10).
- **Method:** We rolled out the networks on all 100 validation trajectories at ν = 10⁻³, ρ = 10. We kept the trajectory with the median WSPN error (trajectory 37) at t = 1.
- **Contents:** position `x` (256 points) and `u` for `baseline`, `wspn_euler`, `wspn_strang` and `cnn_ri_n100` (CNN-RI, 100 training trajectories).

## fig11_reaction_terms.csv

- **Purpose:** Shows the reaction terms of the three test systems of section 6 (Fig. 11).
- **Method:** Closed-form functions from `src/reference/reactions.py`, on 201 points in [0, 1].
- **Contents:** `system`, `u`, `R_known` (the written part), `R_unknown` (the part to learn), `R` (their sum).

## fig12_13_partial_physics_vs_training_data.csv

- **Purpose:** Compares models on the three systems with partially known reaction (Fig. 12 and 13).
- **Method:** Each model was trained with 1, 10 and 100 trajectories and tested. "WSPN-PT (unknown)" learns only the unknown part; "WSPN-PT (reaction)" learns the full reaction term. The row "Euler, exact reaction" gives the error of the Euler scheme with the true reaction term, as a reference.
- **Contents:** `system`, `model`, `params_total`, `n_train`, `test_nrmse`.

## fig14_error_vs_noise.csv

- **Purpose:** Shows how noise in the training data changes the test error (Fig. 14).
- **Method:** We added Gaussian noise with standard deviation σ to all training and validation states. We selected the checkpoint on the noisy validation data and tested on clean test data. Some points have repeats with other noise and batch seeds. The UDE variants were not trained on noisy Fisher–KPP data.
- **Contents:** `system`, `model`, `n_train`, `sigma` (0 means no noise), `test_nrmse` (first run), `repeat_min` and `repeat_max` (range over all runs, where repeats exist).

## fig15_17_learned_reaction.csv

- **Purpose:** Compares the reaction terms that WSPN-PT and the UDEs learned with the true terms (Fig. 15–17).
- **Method:** We read the learned function from each trained model on [0, 1]. "R_unknown" rows come from the models that learn only the unknown part; "R" rows come from the models that learn the full reaction. `true` is the target, which includes the small shift that the Euler time step asks for. `euler_shift` is that shift alone.
- **Contents:** `system`, `learned_term`, `model`, `n_train` (1 or 100), `u`, `learned`, `true`, `euler_shift`.

## fig18_llm_prediction.csv

- **Purpose:** Shows one direct LLM prediction against the Baseline (Fig. 18).
- **Method:** Claude got the initial state of test trajectory 0 at ν = 10⁻³, ρ = 10 and wrote the solution at ten time points, without tools. The raw answer is in `../llm_runs/fisher_kpp/nu0.001_rho10.0_test00/`.
- **Contents:** time `t`, position `x` (128 points), `baseline`, `llm`.

## fig19_well_one_step_error.csv

- **Purpose:** Shows the one-step error over time on the Gray–Scott data of The Well (Fig. 19).
- **Method:** For each test trajectory and frame, we predicted the next frame from the true frame. "copy last frame" uses the true frame as the prediction. The numerical scheme and the WSPN give the same values. Median and quartiles are over all test trajectories of the six regimes.
- **Contents:** `method`, `time` (frame time), `median_vrmse`, `q25_vrmse`, `q75_vrmse` (VRMSE as defined by The Well).

## fig20_gray_scott_maze.csv

- **Purpose:** Shows long rollouts of the 2D Gray–Scott models in the maze regime (Fig. 20).
- **Method:** All models start from the initial state of validation trajectory 0 (64 × 64 grid) and roll out to t = 300.
- **Contents:** `model`, time `t` (50, 150, 300), grid indices `iy` and `ix`, concentration `B`.
