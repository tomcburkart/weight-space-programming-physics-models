I'm working through the Gray-Scott parameters, f=0.014 and k=0.054, to see which regime they fall into. The homogeneous state A=1, B=0 looks stable, and I'm weighing whether the B decay rate f+k=0.068 will let spots decay.

Diffusion over t=100 only moves about 0.03, far below the 0.25 grid spacing, so I'm treating each point as essentially a local ODE. Solving for a nontrivial steady state gives a quadratic with a negative discriminant, so only A=1, B=0 exists locally. Any spots or worms would have to come from diffusion, and I'm checking how Pearson's map and the known gliders parameter set for f=0.014 fit with that.

I'm recalling that The Well's gray_scott_reaction_diffusion dataset uses (F=0.014, k=0.054) for its gliders, which are moving localized structures. Since their simulations run much longer than the t=100 here, I'm considering whether a pulse could still form and travel at this resolution.

I'm estimating how far the structures move and how big they are, and both look tiny next to the grid spacing, so each sample point is effectively uncorrelated with its neighbors. Given that, a prediction can't track individual features, so I'm leaning toward predicting the background state, or something close to the ensemble mean.

I'm weighing how much the glider regime could change things over t=100, since reaction rates around 0.07 give roughly seven e-folds. Given the mismatch between the A values near 1 and the B values around 0.3, I'm wondering whether the field is already patterned or still at an early stage. I'm leaning toward predicting something near the ensemble mean, since the individual features are too small to track.

I'm considering a simple model where each point's value blends its initial state with the mean field over time, with the initial-state weight decaying. Pattern-formation timescales in standard Gray-Scott setups are much longer than this one, so I'm wondering how fast the correlation actually fades.

I'm going to model each point as partly persisting from its initial state and partly relaxing toward the mean field, with the persistence weight decaying over time. I'm thinking the decay could be roughly exp(-t/60), so I'll need the average values across the grid to set the target.

Now I'm summing the A values across each row of the grid to get the per-row totals.

Now I'm totaling the B values row by row to get the average background level across the grid.

Now I'm summing the B values for each row, which gives a background average of about 0.094 across the grid.

I'm working out the local ODE for a single point starting at A=1, B=0.64, where the reaction term AB² consumes A quickly. Over the first few time units B climbs while A drops toward near zero, and then A settles to a small quasi-steady value set by the feed rate f, so B decays from there.

Working out how B decays over time from its current value, and checking whether the growth term can ever outpace the decay rate of 0.068, which looks like it can't.

I'm checking how the A and B values settle at a point after the initial burst, and whether the slow recovery of A and the decay of B leave a pattern that diffusion can shape into gliders.

I'm noticing the sampled points split into two groups: some still have A near 1 with B elevated, while others show A low and B already depleted, which could mean a wave has already passed through them. I'm not sure the pattern points to an early snapshot, so I'll keep it as an open question for now.

I'm leaning toward predicting a mean-like state rather than tracking individual features, since the structures here are too small to follow. I'll set the ensemble average at roughly A≈0.9 and B≈0.08, a plausible background for this regime.

I'm settling on a compromise: each point starts at its own value and drifts toward the mean, with the pull fading by about exp(-t/25). That gives a weight of roughly 0.67 at t=10 and only about 0.02 by t=100. The catch is that points sitting at A=1 with large B would actually be consumed quickly, so their early values shouldn't be held at 1.

I'm wondering whether the A=1 with B≈0.64 readings are a real fine-scale feature or just an artifact of the initial condition. A steady glider couldn't have A sitting at exactly 1 next to elevated B, so I'm leaning toward treating t=0 as an artificial starting state rather than an evolved pattern.

I'm going to run the local ODE more carefully for a few representative starting points, then blend the late-time values toward the background mean.

I'm stepping the local ODE for the A=1, B=0.64 point forward in half-unit steps. Each step shows A falling quickly while B climbs, and by the third step A is already down near 0.23.

Now I'm working out the quasi-steady value of A after the burst, checking how B decays from there with the feed term, and simplifying the reaction rate to see how B behaves over time.

Working through the ODE by hand, the fast mixing has already pushed A near zero by t≈2, so B is relaxing toward a level set by the feed term around 0.2. The slow recovery of A makes the quasi-steady shortcut unreliable here, so I'll integrate from t≈2 with A≈0.01, B≈1.5 instead.

Now I'm checking the late-time values by stepping the reduced equations forward: at t=10 B is about 0.95 with A near 0.015, and by t=30 B has fallen to roughly 0.40 while A has climbed to about 0.08.

Now I'm stepping the reduced equations forward from t=30 in 5-unit increments: B drops to about 0.24 by t=45 while A climbs to roughly 0.19.

Now I'm stepping the reduced equations forward to t=50, where B is about 0.21 and A has recovered to roughly 0.23. By t=70 B is near 0.15 and A has climbed to about 0.36, with the rates of change slowly shrinking.

Now I'm checking the late-time values once more: B keeps falling toward about 0.1 by t=100 while A climbs to roughly 0.54. Since AB stays below the decay rate of 0.068 throughout, I don't expect the high-B points to reignite, so they settle toward A low to moderate and B small.

Diffusion over this timescale is still a concern: B fronts could travel roughly 0.2 in 100 time units, close to the grid spacing, so some neighboring points may pick up pulses. I can't predict which ones, so I'll mostly ignore it and keep blending toward the mean.

Now I'm planning to run the local ODE at each grid point over the ten time samples and blend the results toward the mean with a weight that grows over time. I'm setting up the grid categories by the A and B product at each point to see which ones can ignite.

I'm sorting the remaining grid points by whether their A and B product clears the 0.068 ignition threshold, so I can see which ones will grow and which will decay.

I'm going through the grid points in the j3 and j4 rows now, sorting each by whether its A and B product clears the 0.068 threshold. Most of the remaining values sit near zero or decay, while a few with B well above 0.068 look like they'll ignite.

I'm sorting the remaining grid points in rows j5 through j7 by whether their A and B product clears the 0.068 threshold. Most of these sit near zero or decay, a few marginal ones hover just below it, and the points with B above 0.2 look like they'll ignite.

Working out the early burn for the moderate-B points: with B0 around 0.3, the growth rate of B is roughly 0.23, so B should roughly double over about 3 time units, reaching around 0.8 with A near 0.5 by t≈4 to 5.

I'm using the Case 1 trajectory as a template for the burn-and-decay curve, assuming the B0≈0.3 points peak near 1.2 around t≈6 and then follow a similar shape shifted about four time units later. At t=10 that gives B≈0.95, close to Case 1's value, so I'll keep working out the rest of that curve.

Working through the late-time values for the B0≈0.3 points, I'm assuming they peak near 1.25 around t≈6, then follow a decay curve shifted from the Case 1 template. That puts B near 0.98 at t=10, near 0.61 at t=20, and near 0.41 at t=30, with A staying small during the early decay.

Now I'm estimating the burn curves for the lower-B points: with B0 around 0.2, the burn finishes near t≈10 with a peak around 1.15, so B should still be about 1.0 to 1.1 at t=10 with A near 0.05, then the decay runs about five time units behind the Case 1 curve.

Now I'm estimating the burn curve for the B0≈0.16 points, which reaches a peak near 1.1 around t≈12–13, so B sits near 0.7 by t=10 with A down to about 0.45. Then the decay should run more slowly, with B near 0.75 at t=20, 0.48 at t=30, and 0.34 at t=40, before tapering toward roughly 0.17 by t=70.

Now I'm estimating the burn curve for the weakest-B points, with B near 0.12 they stay slow at first, around 0.27 by t=10 with A still near 0.92, then peak near 1.05 around t=20 before settling into a decay that tracks the earlier curves.

Now I'm estimating the burn curve for the weakest-B points: with B near 0.098 they barely grow at first, reaching about 0.14 by t=10 while A stays near 0.98, then they speed up to roughly 0.3 by t=20 and peak near 1.0 around t≈28. By t=30 B is near 0.95 with A almost gone, and it falls to about 0.56 at t=40 and about 0.39 by t=50.

Now I'm estimating the curve for the B0≈0.076 points, which barely ignite: they start near 0.08 with A still close to 1, so the early growth is very slow.

I'm estimating the slowest-burning points, the ones with B near 0.076 to 0.069, which barely clear the ignition threshold. Their growth stays very slow for a long time, so they may only ignite around t≈50, and since the margin is so thin, diffusion could change what happens there.

I'm checking whether the marginal points really ignite, since A drops as B burns and could push AB back below the decay threshold. With A falling toward about 0.7 at equilibrium, the B0≈0.076 points may decay rather than ignite, which would change the late-time picture I had for them.

I'm now treating the marginal points with B around 0.076 and 0.083 as borderline: the 0.083 ones seem to slowly ignite as A drops, while the 0.076 ones are too close to call. I'll set the 0.0692 points aside as decaying, and the 0.098 and 0.122 ones as straightforward.

I'm checking the slowly decaying cases now, where B0 is around 0.0535 and A is near 1, so the decay rate is small at first and speeds up as B drops. Working through the time points, B falls from about 0.045 at t=10 to roughly 0.005 by t=60.

I'm estimating the slow decay for the B0≈0.0417 points, where A is about 0.685 and AB is low, so B drops from about 0.028 at t=10 to roughly 0.001 by t=80. I'm also tracking how A recovers toward 1 over time, since that pushes the decay rate back up.

Now I'm working out the A recovery and the slow decay for the B0≈0.069 points, where A is about 0.53 and AB is around 0.037. A is recovering toward 1, so B should drop to roughly 0.05 by t=10.

Now I'm checking the slower decay for the B0≈0.0359 points, where B drops from about 0.026 at t=10 to roughly 0.0005 by t=70.

Now I'm checking the decay for the B0≈0.0685 points, where A is about 0.98, so the net rate is only slightly negative at first, and A starts falling as B burns, which keeps them close to the threshold.

Now I'm checking the late-time values for the marginal points, where B starts near 0.069 and A is close to 1. Their decay looks slow at first, with B dropping to about 0.009 by t=100 as A recovers toward 0.96.

I'm estimating how the marginal B≈0.076 points decay, with A falling to about 0.94 by t=10 and B holding near 0.078 before slipping. By t=30 A drops toward 0.875 and the net rate turns slightly negative, so B trends down to about 0.03 by t=100 while A creeps back up to 0.90. I still need to check the B' equation in detail.

I'm checking whether the product AB is growing, since its derivative comes out positive at this point and that would push the points toward ignition. The A loss term grows as B rises, so that growth should slow, and I'm working out the full expression for d(AB)/dt to see where it settles.

Now I'm checking the sign of the marginal term: AB minus 0.068 minus B², which comes out slightly positive for the B0≈0.076 points, so they should ignite slowly, perhaps around t≈40 to 60. The B0≈0.083 points look more clearly positive and should ignite near t≈35 to 40, while the lower-B points fall below the threshold and decay.

I'm checking the case with A around 0.45 and B around 0.15, where the net rate is only slightly negative and A is recovering, so I'm working through whether B decays slowly or holds on.

Now I'm tracking the trajectory of the marginal points: by t=30 the A recovery has nearly stalled, so B drifts down to about 0.12 while A sits near 0.42. Between t=40 and t=70 A climbs back toward 0.56 as B keeps falling, and by t=100 A reaches roughly 0.71.

Now I'm tracking the j3 i0 points, where A is about 0.84 and B about 0.25, so the product AB is around 0.21 and they ignite. B climbs to roughly 1.0 within the first few time units while A drops to near zero, then B decays back down to about 0.10 by t=100 as A slowly recovers toward 0.52.

I'm sketching a typical trajectory for the strongly ignited points, with B starting near 0.96 and decaying to about 0.10 by t=100 while A slowly recovers from near zero toward 0.52.

I'm sketching the typical trajectories for the strongly burning points, with B high early and A only slowly recovering. The grouping is for the medium-strength cases with B0 around 0.2 to 0.29, where ignition happens around t≈6 to 10, and I'm working out the values at a few time points for each.

I'm tabulating the trajectories for the B0≈0.122 and B0≈0.098 cases, where the high-B runs burn early and the lower ones decay more slowly. At t=20 the B0≈0.098 points are still holding near 0.30 before falling off.

I'm settling on standard trajectories for the marginal and weakly-igniting groups, mostly a strong-burn shape with A slowly recovering, but the B0≈0.083 and 0.076 points are too uncertain to pin down exactly, so I'm hedging with moderate values.

Now I'm sorting out the remaining initial conditions for the ignition cases, working through which ones burn quickly and which ones I'm treating as the intermediate group.

Now I'm sorting the remaining initial conditions into trajectory types, with the strongly igniting ones following a standard decay curve and the weaker ones decaying more slowly.

Now I'm tabulating the A-recovery for the points that start with almost no B, filling in the values at each time step.

Now I'm filling in the A values for the j7 points, where the deficit is large, so A recovers more slowly through the early times and reaches about 0.80 by t=100. The j7 i1 case has almost no B left, so A climbs to about 0.93 while B fades to zero. For j7 i4, AB is about 0.058, which sits slightly below the threshold, so the net change is only a small negative and I'm checking whether it holds near the edge.

Now I'm tabulating the remaining j0 i6 point, where A starts near 0.86 and B is tiny, so B keeps decaying while A recovers to about 0.965 by t=100.

Now I'm filling in the remaining points: the j0 i6 decay, the j2 points where A stays near 1 while B fades, and the j3 i1 point that still has a little B.

I'm filling in the A values for the j5 and j1 points, where A recovers steadily toward 0.95 or so by t=100. For j2 i7, A stays close to 0.98 while B fades from about 0.026 at t=10 down to near zero by t=60.

Now I'm filling in the remaining starting points: the j0 i4 and j4 i1 cases where A barely dips below 1 while B is small, and the j3 i5 and j2 i3 points that I'm treating as the same moderately-igniting type.

Now I'm filling in the full grid of values point by point, with the boundary-case and ignition-timing estimates still uncertain.

Now I'm filling in the per-point values for the j0 row, giving the first few points a recovery-and-decay pattern and the ignition-timing point a sharp burn followed by a slower fall.

Now I'm filling in the per-point values for the j0 row, with the decay-only points falling toward zero B and the ignition-timing point showing a sharp burn followed by a slower fall.

Now I'm filling in the j1 row, where most points get either the medium-burn trajectory or a slow recovery, and the j2 points have A hovering just under 1 while B fades to almost nothing.

Now I'm filling in the remaining grid rows, with the j2 points mostly hovering near A≈1 or moving through the ignition and recovery patterns, and the j3 and j4 rows getting their own per-time-step values.

Now I'm filling in the j3 row, giving the i0 point a sharp early burn and then a slower decay, and estimating the i1 point's A values as it stays close to 1.

Now I'm filling in the last few rows of the grid, with the j3 and j4 points mostly sitting at A≈1 and B≈0, and the marginal j3 i6 point recovering slowly.

Now I'm filling in the per-time values for the j3 i3 and i4 points, the j4 i4 point where B starts high and decays while A dips to about 0.43, and the remaining j5 and j6 rows.

Now I'm writing out the per-time values for the j5 and j6 rows, giving the j6 i0 point a sharp early dip and then a slow recovery, and the j6 i6 point a steady climb toward A≈1.

Now I'm filling in the j7 row and the standard trajectory table, with the per-time values for the burning points and the A≈1 points sitting near zero B.

Now I'm filling in the standard trajectory values for the remaining points, with the B0≈0.3 group lagging a little and the intermediate types settling into their own A and B patterns.

I'm filling in the per-time values for the Gray-Scott grid now, using the small B entries at four decimals and the lagging B0≈0.3 trajectories, with the j1 i7 A values recovering toward 0.98.

Now I'm filling in the last few trajectories for the j2, j3 and j4 points, where A sits near 1 and B decays to almost nothing.

Now I'm filling in the j4, j5, j6 and j7 rows, with the near-1 A values and small B entries at four decimals.

Now I'm filling in the trajectory values for the j7 points, with the burning cases dropping B to near zero within a few time steps.

Now I'm filling in the A and B values for the remaining j3 through j7 points, including the ones that sit near 1 or drop toward zero.

Now I'm tabulating the B values for the j2 through j7 rows, most of which are tiny, and the A values at t=20 for the j0 row.

Now I'm filling in the A values for the j0 through j6 rows at t=20, with most points hovering near 1 or recovering slowly from the low starting values.

Now I'm writing out the A and B values for the j0 through j5 rows at t=20, where the burning points have mostly faded B and the A values recover toward 1.

Now I'm filling in the t=30 values for the grid, with most A entries for the j0 through j3 rows recovering toward 1 or sitting near zero.

Now I'm filling in the j4 through j7 values at t=30, along with the j2 B entries, which are mostly small except for one point near 0.95.

Now I'm filling in the t=40 values, with the j0 and j1 rows recovering toward 1 or dropping back to near zero.

Now I'm tabulating the A values for the j2 through j7 rows at t=40, where most points sit near 1 or drop back toward zero.

Now I'm filling in the B values for the j1 through j7 rows at t=40, where most entries are small and a few points still carry a sizable B.

Now I'm filling in the t=50 values for the grid, with the j0 through j5 rows mostly recovering toward 1 or dropping back to near zero.

Now I'm filling in the final rows of the t=50 grid, with the j6 and j7 points recovering toward 1 or dropping back to near zero, and the j4 and j5 B entries tapering off.

Now I'm filling in the t=60 values, with the j0 through j2 rows mostly recovering toward 1 or dropping back to near zero.

Now I'm tabulating the B values for the j0 and j1 rows at t=60, where the B entries are mostly small and a few points still carry a sizable B.

Now I'm filling in the t=70 values, with the j0 row starting a slow climb in A while the B entries in the j2 through j7 rows mostly stay near zero.

Now I'm filling in the t=70 A values for the j1 through j6 rows, where most points are recovering slowly toward 1 or holding near 0.3.

Now I'm filling in the t=70 B values for the j0 through j5 rows, where most entries are near zero and a few still carry a sizable B.

Now I'm checking the t=80 values for the j0 through j4 rows, where most A entries are recovering toward 1 or sitting near 0.4.

Now I'm filling in the t=80 values for the last rows, where the A entries for j5 through j7 sit near 1 or recover toward 0.4, and the B entries for the j0 through j2 rows are tapering off toward zero.

Now I'm filling in the t=90 values, with the j0 through j3 A entries recovering toward 1 or sitting near 0.4, and the B entries for the j4 through j7 rows staying near zero.

Now I'm filling in the t=90 values for the grid, with the j0 B entries tapering toward zero.

Now I'm filling in the last B values for the j1 through j7 rows at t=90, where most entries are tiny and the j1 and j3 rows still carry a sizable B.

Now I'm filling in the t=100 values for the j0 through j5 rows, mostly the A entries recovering toward 1 or sitting near 0.5.

Now I'm filling in the last few B entries for the j0 through j4 rows at t=100, mostly tiny values with a couple of rows still carrying a sizable B.

Now I'm finishing the last B entries for the j5 through j7 rows at t=100, which are mostly tiny values with a couple of rows still carrying a sizable B.

