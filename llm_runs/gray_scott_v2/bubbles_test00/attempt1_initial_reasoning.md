I'm trying to predict the outcome for these Gray-Scott parameters, f=0.098 and k=0.057. I recall that this pair matches the "bubbles" preset in The Well's gray_scott set, and I'm comparing it against the other presets I remember from that list.

I'm working through the steady states by setting the reaction terms to zero, which gives A(1-A) = 0.245 and two candidate uniform states. The upper one, with A around 0.43 and B around 0.36, may be stable. Diffusion is tiny over this time span, so I'm treating each point as an independent ODE and integrating dA and dB locally.

I'm checking whether the upper steady state is stable by computing the Jacobian there. With B² at about 0.13, the diagonal entries come out to the reaction-term derivatives, and I'm working through the matrix entries now.

I'm checking the Jacobian's trace and determinant at the upper state: the trace is negative and the determinant is positive, so it's a stable spiral with slow, oscillatory decay. The other steady state is a saddle, which makes the system bistable, with points heading either to the trivial state or to this stable one.

I'm going to integrate the ODE at each of the 64 points, and I expect most of them to decay toward zero since their B values are small. The points that could reach the upper state are the ones with B well above the saddle's level of about 0.27, so I'm picking out the candidates with B above roughly 0.2 and comparing their A values against the saddle.

Now I'm checking which of the sampled points have B values high enough that they might cross the saddle and settle into the upper state, and I'm listing out their A and B values to compare.

I'm stepping through the ODE by hand from a starting point near A≈1 and B=0.4, where A drops quickly and B climbs. After one time step A falls to about 0.84 while B rises to about 0.5, and I'm continuing that rough Euler integration to see where the trajectory heads.

I'm stepping the ODE forward from A≈0.45, B≈0.75, where B is still high enough to keep growing, then A drops to about 0.17 while B levels off near 0.9. Past that point B starts to fall and A stays low, so this trajectory seems to be heading toward the trivial state.

I'm going to hand-integrate the ODE from A=1, B=0.46 with a step size of about 1, since a finer step would take too long by hand. The trajectory is in the excitable regime, so I need to see whether it settles into the stable spiral at the upper state or swings around back toward the trivial state.

I'm switching to a coarser forward-Euler pass with step 0.5 for the fast phase, starting from A=1, B=0.46. The first two steps take A down to about 0.774 and B up to about 0.614.

I'm stepping the integration forward from A≈0.65 and B≈0.71, where the reaction term keeps A falling and B rising. By t=2.5, A has dropped to about 0.35 while B has climbed to about 0.92, so the trajectory is still moving away from the trivial state.

Stepping the trajectory forward from A≈0.235 and B≈1.0, the reaction term turns slightly negative for A by the next step, and B starts to level off.

I'm stepping the trajectory forward from A≈0.10, B≈0.99 with a coarser step, where the reaction term is now nearly balanced and A is beginning to creep upward while B slowly decays.

I'm stepping the trajectory forward with larger steps now, since A is pinned near 0.1 and B is drifting down slowly. Using the quasi-steady relation A ≈ f/(B²+f), the decay of B at B≈0.9 comes out to about -0.05 per step, and I'm checking how that rate changes as B falls toward 0.8.

I'm working out the slow manifold now: at each smaller B the quasi-steady A rises, and B's decay slows toward zero.

I'm working out the quasi-steady relation along the slow manifold, where A is roughly f/(B²+f), and solving for the B values where the reaction term balances. That gives two roots, about 0.36 and 0.27. I'm now estimating how long B takes to fall from about 0.93 toward the upper level, starting with the stretch from 0.93 down to 0.8.

Now I'm tracing how the slow decay of B, after the quick drop, slows down as it approaches the upper state. The rough timing puts B reaching about 0.5 around t≈25 and about 0.45 around t≈35. The lag in A pushes B down faster than the slow manifold would predict, which suggests an overshoot below 0.36, consistent with a decaying spiral. The linear estimate of complex eigenvalues near the fixed point, decay rate about 0.037 and frequency about 0.06, supports that picture.

I'm switching to Heun's method from t=6, starting at A=0.099 and B=0.927. I'm computing the derivatives there, then taking a predictor step to t=7 that gives A≈0.102 and B≈0.868.

I'm continuing the Heun steps forward, working out the next state from A≈0.116 and B≈0.816, where the decay of B is still slow at about -0.05 per step.

Stepping through Heun's method by hand, I'm getting A≈0.127 and B≈0.767 at t=8.5, and then A≈0.127 and B≈0.769 a step later. The B decay is still slow, about -0.045 per step. Running one more Heun step puts me at A≈0.138 and B≈0.727 for t=10, and I'm noting that the high-B points are still drifting down slowly.

Running the integration forward with a Heun step of size 2 from t=10, I'm getting A≈0.161 and B≈0.647 at the predictor, then correcting to A≈0.164 and B≈0.654 at t=12. B is still decaying at about -0.03 per step, and I'm about to compute the next predictor from that state.

Stepping the Heun integration forward from t=14, I'm getting A≈0.215 and B≈0.551 at t=16. The decay of B is still slowing, so I'm checking the next state before going further.

Stepping the Heun integration forward from t=16, I'm getting the predictor to about A≈0.24 and B≈0.51 at t=18, then correcting the state there.

I'm stepping the Heun integration forward from t=20, getting A≈0.284 and B≈0.458 at t=22, with B still decaying slowly at about -0.011 per step.

Still stepping the Heun integration by hand, now from t=24 to t=26, where A is creeping up to about 0.32 and B is falling to roughly 0.42.

Now I'm switching to dt=5 steps to cover the stretch from t=30 onward.

Now I'm running the Heun step at t=35 to get the next state, and the numbers suggest B is still falling slowly toward the 0.36 region.

Checking the linearization at the fixed point: the deviations are small, and the Jacobian gives the same rates I computed by hand. Next I'll step the linear system forward with Heun's method at dt=5.

I'm stepping the linearized system forward with Heun's method at dt=5 from t=40, getting a≈0.0084 and b≈-0.0157 at t=45. I'm checking whether B is really moving below the saddle level at 0.271, or whether the spiral is just decaying in amplitude.

I'm checking the linear estimate against the nonlinear distance to the saddle, and the oscillation amplitude is small enough to stay well inside the basin. Stepping the linearized system forward once more with Heun's method at dt=5 from t=45, which gives a≈0.0199 at t=50 and the deviation still shrinking.

Continuing the hand-stepped Heun integration, I'm checking the linearized deviations at t=50 and t=55, where the amplitude is still shrinking. The next predictor gives a small positive drift in A and nearly no change in B, so I'm running one more step out to t=60.

Still stepping the linearized system forward with Heun's method, now at dt=5, and the deviations keep shrinking. I'm getting a≈0.0209, b≈-0.0124 at t=70, and I'm working out the next predictor from there.

Still stepping the linearized system forward with Heun's method at dt=5, and the deviations keep shrinking toward the fixed point. I'm checking the amplitude as it goes, and B is drifting back up toward zero.

I'm stepping the linearized deviations forward with Heun's method at dt=5 from t=85 to t=95, and the oscillation amplitude keeps shrinking as A and B creep back toward the fixed point.

Now I'm checking where the trajectory settles. B drops to about 0.34 by t=50 and then slowly rises back toward the fixed point near 0.36, while A eases down from its peak near 0.45. The values out at t=100 are close enough to the fixed point that the oscillation is clearly dying out.

I'm checking how a starting point with A near 1 and B around 0.2 to 0.3 behaves near the threshold. The reaction term is small at first, so A drops by about 0.035 per step while B creeps up slowly, and I'm working through a few steps to see where it ends up.

I'm working out how a starting point with A near 1 and B around 0.2 behaves near the threshold, testing whether it grows or decays as A drops.

Checking whether a starting point with A near 0.91 and B around 0.21 crosses the threshold, I'm stepping through a few more points and seeing B rise each step while A falls.

Checking the edge cases now: the points with AB clearly under 0.155 decay, and j3 i2 is close but still decays since A falling makes it worse. j5 i1 is just above the threshold, so I'm working out its small positive change in B.

I'm checking the edge cases near the threshold: j5 i1 is a bit above 0.155 but its AB product falls because A drops faster than B rises, so it decays. j2 i5 sits right on the edge, with AB changing by only about +0.0007, so I'll need to track it more closely.

I'm checking whether the trajectory from that starting point gets out of the threshold region: AB is creeping up slightly each step, about 0.1955 to 0.1989 over a few steps, while A keeps falling and B rises. I'm wondering whether it will eventually reach the upper steady state without a large excursion along the way.

Now I'm tracking the trajectory near the saddle, with A falling about 0.03 per step and B rising about 0.01 per step.

Now I'm pushing the linearized-style estimate further along: by t=10 the trajectory has reached about A≈0.615 and B≈0.329, and I'm stepping once more to t=11 to see how far A keeps falling.

I'm continuing the hand-stepped integration of the trajectory, working through t=12 to t=15, where A falls from about 0.59 to 0.47 and B climbs toward 0.40.

Still stepping the linearized system forward with Heun's method, and the amplitude keeps shrinking. A is falling while B climbs, and I'm working through t=16 to t=19 as they move further from the fixed point.

I'm running the Heun step from t=20 with a smaller dt=2, first getting the derivatives at A≈0.355 and B≈0.471, then using a predictor at t=22 to average them. That gives A≈0.330 and B≈0.478 at t=22.

I'm stepping the linearized deviations forward with Heun's method at dt=2 from t=22 to t=24, checking the derivatives at A≈0.33 and B≈0.48 and averaging them with a predictor. Then I'm running the predictor out to t=26, where A has dropped to about 0.31 and B is easing back down.

Still stepping the linearized deviations forward with Heun's method at dt=2, and the predictor is pushing A down toward 0.31 while B eases back below 0.46.

I'm checking the spiral as it heads toward the fixed point, with A near 0.318 and B near 0.448 at t=30. The deviation from the fixed point is still fairly large, so the linear estimate is rough, and I'm stepping forward at dt=5 to see where the predictor lands at t=35.

Stepping the Heun integration forward at dt=5 from t=30 to t=35, and the trajectory is still spiralling back toward the fixed point. Now I'm working through t=35 to t=40, where A is creeping up again and B keeps sinking.

I'm stepping the trajectory forward with Heun's method at dt=5 from t=40 to t=50, and the oscillation is still shrinking as A climbs back up and B keeps sinking. By t=50 A is around 0.41 and B around 0.36, so the deviation from the fixed point is now about -0.019.

I'm linearizing the deviations around the fixed point and stepping them forward with Heun's method at dt=5, getting a small positive change in A and a negative change in B at t=55. The deviation is shrinking, and I'm checking a further predictor step out to t=60.

Running the Heun steps at dt=5 to get the deviations near t=60 to t=70, the amplitude keeps shrinking: by t=70 A has drifted to about 0.014 above the fixed point and B is settling slightly below it.

Now I'm stepping the deviations forward with Heun's method at dt=5, and by t=80 the amplitude is down to about 0.014 in A and -0.009 in B.

Now I'm stepping the deviations forward again, and by t=90 the amplitude is down to about 0.009 in A and -0.005 in B. I'm extrapolating the slow spiral out to t=100, where it should be nearly settled back onto the fixed point.

I'm laying out the two trajectories, the slow one and the fast one, with their coordinates at each time step. The fast trajectory settles toward the same values as the slow one by t=50. I'm also noting that the fast path's linear part has a deviation that grows, so I'll need to look at that more closely.

Now I'm sorting the excited points by how strongly they start out: j0 i6 looks like the fast trajectory, a little weaker, and j2 i5 matches the slow one I already worked out.

Now I'm stepping the medium trajectory from A≈0.79, B≈0.36 forward in half-step increments, with A falling faster than B rises.

Now I'm stepping the medium trajectory forward in half-step increments, with A falling faster than B rises, working through t=3 to t=3.5.

Now I'm stepping the medium trajectory forward in half-step increments, with A falling faster than B rises, and I'm working through t=4 to t=5 where A drops to about 0.35 and B climbs past 0.62.

Now I'm stepping the medium trajectory forward in half-steps, with A falling around 0.03 per step at t=6 and B rising, and I'm getting A near 0.24 and B near 0.67 by t=7.

I'm stepping the medium trajectory forward in half-steps, with A falling and B rising, and I'm checking the values at t=8 and t=9 where A is near 0.20 and B near 0.65.

Now I'm stepping the medium trajectory forward with Heun's method at dt=2, taking the next sub-step from t=10 to t=12 where A is about 0.20 and B about 0.64.

I'm stepping the fast trajectory's linear deviations forward with Heun's method at dt=2, predicting A down to about 0.24 and B to about 0.56 at t=14 before averaging the derivatives. The corrected values land at A≈0.22 and B≈0.56. I'm carrying that forward to t=16, where A is near 0.24 and B near 0.52.

I'm checking the medium trajectory at t=18 and t=20 with Heun's method, where A ends up around 0.279 and B around 0.468. That's still behind the fast trajectory, which sits near A 0.262 and B 0.484 at t=20, so I'll compare the two directly.

I'm now estimating the medium trajectory at later times by taking the fast trajectory and shifting it forward by about 1.5 time units, since the medium one is running slightly behind it.

Now I'm extending the fast-trajectory estimate out to t=100, giving positions near (0.451, 0.340) at t=50 and (0.456, 0.342) at t=60, then easing back toward the fixed point.

I'm going through the remaining excited points one by one: j4 i6 behaves like the fast trajectory, j5 i7 is a bit delayed from it, and j6 i4 is slightly ahead. The last candidate, j6 i7, sits right at the boundary, since its AB product is changing by only about -0.00014, so I'll need a careful integration to tell whether it grows or decays.

Running Euler steps at dt=1 on the near-marginal trajectory, I'm checking whether AB stays put or slowly drifts, with A sliding down from about 0.88 while B creeps up. By t=3 A is near 0.80 and B near 0.23.

Now I'm running Euler steps on the near-marginal trajectory, and AB holds steady at about 0.184 while B slowly grows, so it is still feeding the excitation.

Now I'm stepping the near-marginal trajectory forward with Euler steps at dt=1, and A keeps falling to about 0.66 while B climbs to about 0.28 by t=10.

Now I'm stepping the trajectory forward with Euler steps at dt=1 from t=10 to t=12, with A falling by about 0.02 per step and B rising by about 0.009.

Now I'm stepping the near-marginal trajectory forward with Euler steps at dt=1, and A keeps falling toward 0.55 while B climbs past 0.34 by t=17.

I'm stepping the fast trajectory forward with Heun's method at dt=2, and at t=20 it sits near A 0.478 and B 0.376. The next step predicts A dropping to about 0.445 and B rising toward 0.395.

Now I'm stepping the fast trajectory forward with Heun's method at dt=2, and at t=24 it sits near A 0.418 and B 0.409, so I'm predicting the next point at t=26.

Stepping the slow trajectory forward with Heun's method at dt=2, I'm getting A near 0.377 and B near 0.427 at t=28.

Now I'm stepping the slow trajectory forward with Heun's method in larger jumps, reaching about A 0.35 and B 0.42 around t=35.

Now I'm working through the medium trajectory at t=35 and t=40 with Heun's method, where A sits near 0.36 and B near 0.41.

Now I'm checking the medium trajectory's deviation at t=50, where A is about 0.39 and B about 0.38. The linear estimate gives a small positive shift in A and a negative shift in B, which I'll compare against the nonlinear result.

Now I'm stepping the near-marginal trajectory forward with Euler steps out to t=55 and t=60, and the next point is near A 0.42 and B 0.36.

I'm stepping the near-marginal trajectory forward with Euler steps, and the next point lands at t=65 with A near 0.427 and B near 0.358. The deviation is getting small enough that precision is becoming the main issue, so I'm switching to a linear estimate to project the state at t=70.

Now I'm running the slower trajectory forward in small steps, pushing A down toward 0.43 and B up toward 0.36 near t=70, with the corrections tightening as the deviation shrinks.

Now I'm stepping the near-marginal trajectory forward with Heun's method at dt=5, and the deviation is shrinking toward the fixed point as A settles near 0.44 and B near 0.35 by t=80.

Now I'm tracking the weak trajectory, which drops to about (0.365, 0.430) by t=30, then drifts back toward (0.435, 0.358) by t=100. Next I'm turning to the j7 i1 point, where AB is about 0.31 and it should grow faster than the others.

I'm estimating the delay for the j7 i1 point by stepping it forward with Euler steps at dt=0.5 from A≈1, B≈0.31. The first few steps show A dropping quickly while B climbs, so I'm comparing how long it takes to reach the fast-trajectory pattern.

Still stepping the j7 i1 trajectory forward with Euler steps at dt=0.5, and A keeps falling while B climbs toward about 0.57 by t=3.5.

Still stepping the j7 i1 trajectory forward with Euler steps at dt=0.5, and A keeps falling toward 0.30 while B climbs past 0.69 by t=5.5.

Now I'm stepping the j7 i1 trajectory forward with Euler steps at dt=0.5, and A keeps falling toward 0.17 while B climbs near 0.80 by t=7.5.

Now I'm tracing the j7 i1 trajectory down to about A 0.15 and B 0.76 at t=9, with A still falling and B still climbing.

I'm comparing the j7 i1 trajectory to the F trajectory at t=10, where both sit near B≈0.72 and A≈0.14–0.15. The j7 i1 run decays a bit more slowly in B, so it lags F slightly, and I'll treat it as roughly F's slow-manifold position.

Now I'm checking the j7 i3 point, where AB is about 0.07 and B should drop while A recovers quickly, with a predicted jump of roughly +0.055 in A and -0.026 in B.

Now I'm tracing the j7 i3 point forward with Euler steps at dt=1, where A recovers from about 0.23 to 0.41 by t=4 while B drops toward 0.22, so AB is still climbing but has not yet reached the threshold.

Now I'm checking the j7 i3 trajectory a few steps further, where A keeps rising past 0.45 while B slips toward 0.19, so AB stays below the threshold and the point drifts toward the trivial state.

Still stepping the j7 i3 trajectory forward with Euler steps, where A keeps rising while B slips toward 0.15 by t=10, so AB stays below the threshold.

Still tracking the j7 i3 point, stepping forward in time-steps of 2, with A climbing toward 0.77 while B shrinks toward 0.08, so AB keeps sitting below the threshold.

Now I'm estimating where the j7 i3 point settles by t=20, at about A 0.81 and B 0.07. From there I expect B to keep shrinking toward zero while A climbs toward 1, so I'll project both out to t=30.

Now I'm working out where the j7 i3 point ends up near t=30, with A near 0.92 and B shrinking toward zero.

Now I'm stepping the j7 i6 point forward with Euler steps at dt=1, where A drops from about 0.94 while B climbs, so the pair moves toward the stronger-coupling regime.

Now I'm running the j7 i6 trajectory through more small midpoint steps, where A falls toward 0.75 and B climbs to about 0.36 by t=3.

Now I'm working through the midpoint step at t=4.5, recomputing the reaction terms and updating A and B to about 0.64 and 0.42 before stepping to t=5.

Still stepping the j7 i6 trajectory with midpoint steps, and A is falling toward 0.44 while B climbs toward 0.55 near t=7.

Still stepping the j7 i6 trajectory with midpoint steps, and A keeps falling toward 0.31 while B climbs toward 0.62 near t=9.

Still running the j7 i6 trajectory with midpoint steps, and A keeps falling toward 0.27 while B climbs toward 0.63 near t=10.

Still running the j7 i6 trajectory with midpoint steps, and A keeps falling toward 0.22 while B climbs toward 0.63 near t=13.

Now I'm running the Heun step at t=14, where A sits near 0.21 and B falls toward 0.57 by t=16, so I'm nudging the trajectory forward again.

Now I'm checking the j7 i6 trajectory at t=20, where A sits near 0.25 and B near 0.50, which puts it a little behind the F run at the same time.

Now I'm checking where the j7 i6 run lands at t=30, 40, 50, 60, and 70, comparing each to the matching F point shifted back by one time unit, which puts it near (0.45, 0.34) by t=70.

Now I'm checking the remaining points, which run through the F-shifted values out to t=100 where the trajectory settles near (0.43, 0.36). Next are the j0 i0 and j1 points, which both decay, and j6 i3, where AB is about 0.154 and sits right at the threshold.

Now I'm checking the j6 i3 point, where AB is about 0.154 and right at the threshold. A starts at 1 and falls slowly while B drifts down, so the point decays, though only gradually at first.

Still stepping the j6 i3 trajectory with Euler steps, where A keeps falling while B drifts down, so AB slips under the threshold and the point decays steadily.

Still stepping the j6 i3 trajectory with Euler steps at dt=2, where A keeps sliding down from about 0.88 while B drifts toward 0.09, so AB falls further below the threshold and the point keeps decaying.

Now I'm projecting the j6 i3 point forward from t=20, where B is near 0.06 and A near 0.90, and estimating that B keeps shrinking while A recovers toward 0.96 by t=30.

Now I'm running the j7 i6 trajectory out to t=60 with the Heun-style steps, since the slow tail is where the A and B values settle. The trajectory is close to the shifted F solution, so I'll project the last few points directly. B falls toward zero while A recovers to nearly 1 by t=60.

Now I'm working out the slow decay for the remaining points, where B shrinks roughly as exp(-(0.155 - AB)t) and A relaxes back toward 1, so I'll set up a general approximation for them.

Now I'm sorting the remaining points into groups by their A and B values, so I can estimate how each one decays.

Now I'm tabulating the remaining grid points as A and B pairs, so I can see which ones are still near the threshold and which have already decayed.

Now I'm checking the j7 i4 point, where A is about 0.96 and B about 0.20, so AB sits above the threshold and the rate terms will need recomputing.

Now I'm simulating the j7 i4 point step by step, where A is about 0.96 and AB sits just above the threshold, so the change in AB is nearly flat. Since A is higher here, its decline at the first step should be gentler than in the j6 i7 case, and I'll track A and B over the next few steps to see which way the point drifts.

Now I'm stepping the j7 i4 point forward with midpoint-style updates, where A drops from about 0.96 while AB stays near 0.188, so the point holds steady and behaves much like the j6 i7 case.

Now I'm working out the j7 i4 point, which tracks close to the W trajectory a few time units later, so I'm looking up W's values near t=33 to estimate where it lands.

Now I'm reading off the j7 i4 values at t=93 and t=103, where the point is settling around (0.44, 0.36) and lines up with W a few time units later.

Now I'm going through the remaining excited points and sorting each one into the F, S, M, or W trajectory it most resembles, with j7 i4 tracking W a few steps later. Before I sort the last one, j3 i1, I want to check which of those trajectories it actually follows.

I'm going through the remaining trajectories and filling in the M points: at t=10 it sits near (0.199, 0.638), with the F table running from (0.138, 0.727) at t=10 down to (0.426, 0.364) by t=100. I'm leaning toward F for j6 i4, j0 i6, and j5 i7, nudging the t=10 values slightly, and j7 i1 starts at (0.152, 0.722) before following F.

Now I'm tabulating the j7 i6 trajectory at t=10 through t=100 and comparing it to the F values, then sketching the S and M points as well.

Now I'm tabulating the W+3 trajectory for j7 i4 at t=70 through t=90, where it settles near (0.44, 0.35) and tracks the W values a few steps earlier.

Now I'm sorting out the decay for the tiny-B points, where B shrinks at roughly e^(-0.155t) and A recovers toward 1 at about e^(-0.098t), so I'll use those two curves to estimate the rest.

Now I'm working through the decay for the low-B points, starting with B0 around 0.106, where the rate is about 0.049 and A barely moves at first. I'm stepping it forward in increments of two, beginning from A at 1 with B dropping by roughly 0.005 in the first step.

Now I'm stepping the low-B point forward in two-unit steps, where A edges down and B falls to about 0.048 by t=10, with the decay slowing as AB drops.

Now I'm projecting the low-B point forward with the slower decay, where B falls to about 0.014 by t=20 and A recovers toward 0.99 by t=50, so the point is nearly gone by t=60.

Now I'm stepping through the low-B point in finer increments, where A stays near 1 at t=70 and t=80 and the remaining deviation shrinks to almost nothing. Next I'm working out the j0 i1 point with Euler steps, where A drops from about 0.98 and B falls more slowly, so AB loses a little ground with each step.

Now I'm stepping the low-B point forward in coarser steps, estimating how far B falls and how A recovers over the next stretch.

Now I'm estimating the low-B point at t=40, where B has dropped to about 0.002 and A has recovered to nearly 1.

Now I'm stepping the j1i0 point forward in two-unit steps, where A dips slightly and B falls from about 0.143 to around 0.124 before the decay resumes.

Now I'm estimating the low-B point at t=20 by stepping its B value forward through the faster decay.

Now I'm stepping through the j1i1 point in two-unit increments, where A dips to about 0.949 and B drops to roughly 0.112 by t=2.

Now I'm stepping the j1i1 point through the next few two-unit increments, where A dips a bit further and B keeps shrinking until AB is nearly gone.

Now I'm estimating the points near t=10 to t=60, with the decay slowing as B falls, and A recovering toward 1.

Now I'm stepping the j1i3 point forward in two-unit increments, where A dips slightly and B falls from about 0.118 to roughly 0.070 by t=8, with the consumption term shrinking as AB drops.

Now I'm stepping the j3 i0 point forward from A at about 0.55 and B at about 0.17, where A climbs quickly while B drops a little at each step.

Now I'm projecting the j3 i0 point forward, where B keeps falling as A climbs toward about 0.78 by t=10.

Now I'm stepping the j3 i2 point forward from A at about 0.873 and B at about 0.166, where the reaction term pulls A down a little while B starts its slow fall.

Now I'm stepping the j3 i2 point forward with smaller increments, where A eases down from 0.873 to about 0.822 by t=8 and B slowly drops off as AB shrinks.

Now I'm stepping the j3i2 point forward in two-unit increments, where A climbs back up and B keeps falling as the reaction term shrinks.

Now I'm continuing the step-by-step estimate for this trajectory, where A climbs to about 0.885 by t=20 and B has fallen to roughly 0.062.

Now I'm working through the j3i4 point in two-unit steps, where A edges up from about 0.845 and B falls to roughly 0.102 by t=4, with the consumption term trimming it a little more at each step.

I'm stepping the j3i4 point forward in two-unit steps, where A climbs toward about 0.89 by t=10 and B falls to roughly 0.061. Projecting further, B decays to about 0.018 by t=20 and A recovers to around 0.95, and the point keeps settling toward the uniform state through t=70. Next I'm starting the j4i3 point from A at about 0.847 and B at about 0.105.

Now I'm stepping through the j3i4 point's next few two-unit increments, where A edges toward about 0.90 and B falls to roughly 0.068 by t=8.

Now I'm checking the j5i1 point, where A sits near 0.965 and B near 0.163, and the reaction term starts pulling A down as I step it forward.

Now I'm stepping the j5i1 point forward in single-unit increments, where A drops from about 0.94 to 0.89 while B barely changes from 0.163.

Now I'm stepping the j5i1 point forward in single-unit increments, where A keeps sliding down toward 0.85 while B dips only slightly from 0.163 to about 0.151.

Now I'm stepping the j5i1 point through the next couple of increments, where A keeps sliding toward about 0.84 and B holds near 0.14 before it starts to drop.

Now I'm estimating the j5i1 point past t=20, where A is around 0.87 and B has fallen to about 0.08, and the decay of B is slowing as the reaction term weakens.

Now I'm checking the j5i5 point, where A sits near 0.82 and B is still in the early part of its decay.

Now I'm running the j5i5 point through the next couple of two-unit steps, where A dips slightly and B keeps falling as the reaction term shrinks.

Still stepping the j5i5 point through the two-unit increments, where A dips and B keeps falling as the reaction term shrinks.

Now I'm checking the trajectory near t=20 and projecting how B decays and A recovers out to t=80.

Now I'm checking the j0i5 point, where A is still near 1 and B is around 0.088, so the reaction term starts pulling A down as I step it forward.

Now I'm working through the j2i6 point, where A sits near 0.999 and B near 0.096, so the reaction term starts pulling A down while B begins its decay.

Now I'm stepping the j4i3 point forward in two-unit increments, where A climbs from about 0.85 to roughly 0.92 and B falls to around 0.04 by t=10, with the consumption term shrinking at each step.

Now I'm stepping the j2i7 point forward in single-unit steps, where A drops from about 0.997 to 0.961 and B falls only slightly from 0.140 to 0.135 by t=2.

Now I'm continuing the step-by-step integration for the j2i7 point, where A falls from about 0.92 and B slips from roughly 0.118 as the reaction term keeps shrinking.

Now I'm stepping the j2i7 point forward in two-unit increments, where A keeps sliding down and B falls toward about 0.094 by t=10.

Still stepping the j2i7 point forward, where A keeps sliding down and B falls toward about 0.044 by t=18.

Now I'm projecting the j3 i4 point's trajectory and the j6 i1 point's next few steps, where B keeps decaying as A recovers toward one.

Now I'm stepping the j6i1 point forward with the reaction term and B's decay, where A climbs back toward about 0.99 by t=40.

Now I'm finishing the j6i5 point's early steps, where A slips just under 0.99 while B drops off toward zero.

Now I'm working through the j6i2 point, where A starts near 0.33 and B near 0.06, and A is pulled upward quickly while B drops off.

Now I'm projecting the j6i2 point forward, where A recovers toward one by t=50 while B decays to nearly zero.

Now I'm working out the tiny-B points, starting with j0i2 where A is about 0.854 and B is around 0.003, so A climbs back toward one by t=50 while B dies off almost at once. Next is j0i3, where A starts at about 0.875 and B is effectively zero, so A just recovers toward one.

Now I'm running the remaining tiny-B points, j0i4 and j0i7, where B falls off quickly while A heads back toward one, and I'm starting j1i2 at A near 0.999 and B near 0.033.

Now I'm checking the j1i2 point's last steps, where A settles toward one and B dies off, and then I'm turning to the j1i4 point, starting from A near 0.95 and B near 0.01.

Now I'm working through the j1i5 point, where A sits near 0.98 and B near 0.045, and the B decay is picking up as A gets consumed.

Now I'm working through the remaining points with the tiny-B formulas, giving j1i6 and j1i7 their A and B values over time.

Now I'm working through the remaining initial-condition points, j2i0 and j2i1, projecting A back toward one while B decays to nearly zero.

Now I'm working through the j2i2 and j2i3 points, projecting A and B forward with the same reaction terms, and getting B down to about 0.0001 by t=30 while A climbs back toward one.

Now I'm checking the j2i4 point, where B starts near 0.016 and decays toward zero while A recovers to about 0.995 by t=10, and I'm moving on to the j3i3 point, where B falls to about 0.01 and A sits close to one.

Now I'm working through the j3i5 and j3i6 points, where A recovers toward one and B drops off to nearly zero within a few time units. Next is j3i7, where A starts near 0.85 and B is near 0.029, so A climbs back toward one and B falls to about 0.007 by t=10 and 0.002 by t=20.

Still working through the remaining j3 and j4 points, where A climbs back toward one and B drops off to nearly zero within a few time units.

Now I'm checking the j4 points, where A climbs back toward one and B drops to nearly zero within a few time units. Next is j4i5, where A starts near 0.72 and recovers toward one by t=50 while B stays tiny.

Now I'm working through the j5i0 point, where A sits near 0.985 and B near 0.022, and B decays toward zero while A climbs back toward one by about t=50.

Now I'm finishing the tiny-B points, where j5i6 starts near 0.46 with B around 0.03, so A recovers toward one by t=100 while B drops to nearly zero by t=40, and j6i0 settles to about 0.999 by t=30.

Now I'm finishing the j6i6 point, where A stays near one and B decays to nearly zero, and then the j7 points, where B dies off quickly and A settles back toward one.

Now I'm checking the j7i5 point, where A climbs back toward one and B falls off quickly, and then I'm turning to j7i3, where the starting values give A near 0.6 at t=10 and B near 0.15.

Now I'm working out the j6i3 point's trajectory: A starts at 1.0 with B near 0.15, and B falls to about 0.0013 by t=50 as A climbs back toward one.

Now I'm filling in the remaining time steps for the decaying points, starting with j0i0, where A recovers toward one and B dies off over the next few time units.

Now I'm refining the A values for the j0 and j1 points by accounting for the consumption term, which pulls the t20 and t30 values a bit higher than my first pass.

Now I'm finishing the j0 through j6 sweeps and adjusting the t20 values for consumption, getting A for j0i5, j2i6, j6i1 and j6i5 back toward one by t=40 to t=60 while B decays to nearly zero.

Now I'm laying out the A and B values at t=10 through t=100 for each j0 point, starting with the i0 row.

Now I'm going through the j0 row's remaining points, the i4 and i5 cases, where A climbs back toward one and B drops off to nearly zero, and then I'm looking at the i6 point, where A dips and settles near 0.43 while B levels out around 0.36.

Now I'm tabulating the A and B values over time for the j1 row, starting with i0 and i1.

Now I'm tabulating the j1 row's remaining points, i3 through i7, giving their A and B values over time.

Now I'm tabulating the j2 row, giving the A and B values over time for its first few points.

Now I'm tabulating the j2 row's remaining points, the i4 through i7 cases, giving their A and B values over time.

Now I'm filling in the j3 row's first few points, giving their A and B values at t=10 through t=100 and moving on to the j3i1 point, where A sits low and B is still high.

Now I'm filling in the j3 row's remaining points, the i3 through i7 cases, with their A and B values over time.

Now I'm filling in the j4 row, giving the A and B values over time for its first few points.

Now I'm filling in the j4 and j5 rows, giving the A and B values over time for their remaining points.

Now I'm filling in the j5 row's remaining points, giving their A and B values over time for i1 through i5.

Now I'm tabulating the j5 row's tail and the j6 row, giving each point's A and B values over time.

Now I'm filling in the j6 row's last points, giving their A and B values over time and working through the i4 case, where the starting values are the same as before.

Still tabulating the j6 and j7 rows, filling in the A and B values over time for each point.

Now I'm filling in the remaining j7 points, with i3 through i6 giving their A and B values over time.

Now I'm writing out the last few values for the j7 row, getting B down to zero by t=100.

