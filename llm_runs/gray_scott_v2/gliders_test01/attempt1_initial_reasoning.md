I'm estimating the diffusion scale: with a coefficient of 2e-5 over t=100 the spread is about 0.045, far below the 0.25 grid spacing. The field between grid points is still unknown, though, so the effect depends on how smooth it is at the coarse scale.

Checking the remaining diffusion term: dividing the neighbour differences by the spacing gives a Laplacian near 5, so the change over t=100 is only about 0.01. Diffusion is negligible here, and I'll treat each point as a local ODE. The reaction terms are where the dynamics come from, with f=0.014 and f+k=0.068 setting the thresholds for B.

Working through the steady states now: the quadratic for B has a negative discriminant, so there's no nontrivial equilibrium, and a growing B eventually falls back to the trivial state. That means each point just runs through one excursion and then recovers. Integrating 64 points by hand is heavy, so I'll do it approximately.

Now I'm working out the rate equations per grid point, with B's growth threshold sitting near 0.068 divided by A. Points above that threshold will run an excursion, while small or negative values decay back toward zero. I'll simulate a few representative cases by hand, starting from A=1, B=0.2, and stepping forward in time.

I'm grouping the grid points by their starting B value and working out how A relaxes back toward 1, with the ones under the threshold decaying and the ones above it running an excursion. I'll work through a few representative cases by hand rather than integrating all 64 points.

I'm sorting the grid points by their starting B values against the threshold. Most of the listed points with B around 0.19 to 0.23 sit well above it and should grow, while the small ones like 0.0179 and 0.0295 fall below and decay.

Now I'm going through the grid points by their B values and checking each against its threshold. The ones with B well above the threshold should grow, while the small or negative ones decay back toward zero.

Now I'm checking the near-threshold points, where A sits above 1 and the threshold drifts upward, so the ones close to it behave less predictably.

I'm checking the sign of the reaction terms at a=1, b=0.2: the autocatalytic term gives a drop in a of about 0.04 and a rise in b of about 0.026, so the excursion starts immediately. I'll step the coupled equations forward with dt=2 and track how far b climbs before it falls back.

Stepping the coupled equations forward with dt=2, I'm tracking how far B climbs before it falls back.

Stepping the coupled equations forward with dt=2 again, I'm now working through the next few time steps where B climbs past its peak. At t=6 the activator has dropped to about 0.47 and B sits near 0.61, so the change in A is still negative while B keeps rising.

Working the trajectory forward with dt=2, B climbs to about 0.84 by t=8 while A drops to around 0.16. Past that point the midpoint step goes negative for B, so I'll estimate A as quasi-steady, roughly 0.014 over (B² + 0.014), which lands near 0.09 at this B.

I'm finding that the excursion settles into a quasi-steady state for A once B is large, which turns the B equation into something close to b' ≈ 0.014b²/(b²+0.014) − 0.068b. At b around 0.8 that gives a fairly steep decline, and as b falls toward 0.2 the rate flattens out and crosses zero.

Working out the slow phase now: at b around 0.1 to 0.15 the net rate is only about -0.001 to -0.002, so b barely moves there and the recovery bottleneck is the main thing to track. The quasi-steady shortcut for a may not hold at that scale, so I'll go back to the full system for this part.

Refining the step near the peak with dt=1 from t=8 to t=10, I'm working out the next values of a and b, where b is around 0.86 and a is dropping to about 0.09.

Now I'm stepping the coupled equations forward from t=10 with the current values, where A is about 0.055 and B about 0.849, so the B rate comes out slightly negative.

Stepping the midpoint estimates further, I'm getting a rate of about -0.041 for B at t=12, so B drops to roughly 0.72 by t=14 as the quasi-steady approximation for A starts to hold.

Working the trajectory forward from t=16, B falls steadily to about 0.53 by t=20 while the quasi-steady value of A holds near 0.05. The decline slows as B drops, so I'll keep stepping at t=22 and t=24.

Working the quasi-steady value of A forward to t=30, with B around 0.36 and A near 0.1, the decline in B is slowing to about -0.024 per step.

I'm tracking the slow phase now: as B falls toward about 0.27, the quasi-steady value of A climbs toward 0.17, which slows the decline in B. I'm still working through the remaining steps to see where the recovery bottleneck settles.

I'm checking the slow-recovery phase at t=30: the activator change is nearly zero there, so A is already close to its quasi-steady value. I'm starting a full integration from t=30 with A around 0.095 and B around 0.356 to see how much the lag changes B's decline.

Continuing the hand integration of the full system from t=30, I'm stepping forward in two-unit increments and tracking how far A has risen and B has fallen at each point through t=40.

Still working through the coupled equations by hand, stepping B and A forward in two-unit increments. B keeps falling steadily as the recovery slows, and A is creeping upward as the lag shows.

Now I'm stepping the full system forward at dt=2 from t=48, where B is about 0.18 and A has risen to roughly 0.17, and tracking how B keeps falling while A creeps upward.

Stepping the hand integration forward to t=60, I'm tracking B falling to about 0.11 while A keeps rising toward 0.25.

Stepping the full system forward to t=68, I'm tracking B falling to about 0.08 while A continues rising toward 0.31.

Continuing the hand integration, I'm stepping the full system forward to t=74, where B has dropped to about 0.058 while A keeps rising toward 0.36.

Still stepping the full system by hand, now through t=76 to t=80, with B falling below 0.05 while A keeps rising toward 0.4.

Stepping the hand integration forward to t=88, I'm tracking B falling to about 0.03 while A keeps rising toward 0.46.

Continuing the hand integration at t=90 to t=98, I'm stepping a and b forward, with b dropping to about 0.015 while a keeps climbing toward 0.53.

Now I'm checking the reference trajectory against the full integration, with the peak near t≈9-10 and the values at each tenth of a unit through t=100.

I'm reasoning about the time-shift idea: the post-peak trajectory looks nearly the same for every starting point, so the real question is when each run reaches the fast phase. I'm using b near 0.6 as that marker, with the reference reaching it around t≈6, and then I'll estimate the ignition time for other starting conditions by noting that a+b stays roughly constant early on.

Now I'm working out how the time to reach b=0.6 shifts with the starting sum, using the simplified ODE and checking how much the roughly 0.12 loss in total matters.

Next I'm running the time-to-ignition integral for the shifted system, sampling the integrand at b = 0.2, 0.3, 0.4, and 0.5 to see how quickly it falls off as b rises.

I'm now evaluating the Simpson-rule estimate over the 0.2 to 0.6 range, which comes to about 5.8, and checking it against the trapezoid result of 6.1. The reference trajectory reached b=0.6 at around t=6, so the integral seems consistent with it. Next I'll apply the same integral to the other starting points using their own effective sums.

I'm checking how the time to peak changes with the starting sum, since the post-peak decay is roughly the same for every run and only the timing shifts. I'm planning to use the reference shift of T minus 6, though I'm not sure a higher peak, around 1.0 instead of 0.85, will decay at the same rate.

I'm estimating the peak height for a larger starting sum: if the peak is around 1.06 instead of 0.865, the slide back down to that level has a rate near -0.051, which adds roughly 3 time units to the ignition timing.

I'm working out the shift for the other starting points: it's the ignition delay plus a correction for how much higher the peak sits. I'm also checking the reference values at earlier times so I can read off where each run would sit at t=10.

I'm checking the quasi-steady value of A at each time from t=14 through t=30, using a = 0.014/(b²+0.014) as b falls from about 0.72 to 0.36, and A rises from roughly 0.026 to 0.099.

Now I'm setting up the igniting starting points, beginning with P1 at A≈0.874 and B≈0.189, and checking how far each one's effective sum sits from the reference.

Now I'm listing the remaining starting points, P3 through P8, with their effective sums so I can estimate each one's ignition timing.

Now I'm going through the remaining starting points, P9 through P14, with their effective sums so I can estimate when each one ignites.

I'm listing a few more starting points, P15 through P18, with their effective sums, and noting that j3 i3 sits just below the ignition threshold so it decays rather than igniting.

I'm checking whether the trajectories with a rising and b falling stay on the decaying side: the rate of change of the product ab looks negative, so those points drop away instead of igniting. The same applies to j4 i5 and j7 i6, which both sit below the threshold. I'm also going back to P8, which starts with a higher A.

I'm checking the rate of change for the starting point P15 by looking at how its product ab and the derivatives of a and b move over a short step.

I'm working out the ignition timing for each starting point, using an integral over b from its starting value up to 0.6 with an effective sum that subtracts a constant loss. That shortcut is rough for the slow ignitors, where A starts above 1 and keeps pulling the sum down, so for those I'll step the system forward explicitly instead.

I'm computing the integrand g(b) = 1/[b(b(S−b) − 0.068)] for the first starting point, with S = 1.003 and B0 = 0.189, sampling it at b = 0.189, 0.25 and 0.3. The values fall from about 61.7 to 33.2 as b rises.

Now I'm evaluating the integrand at a few more points, using its values at b=0.3, 0.4, 0.5 and 0.6 to estimate the integral over the 0.25 to 0.6 range.

Checking the integral for the faster-igniting starting points, with b_max around 0.73 for the lower sum, and noting that the reference run gave about 5.8 against this estimate of roughly 8.2.

Now I'm judging how long the fast-igniting runs take to reach the peak: the time from b=0.6 up to the peak looks like roughly 3 units, since growth slows near the top while a is still dropping.

I'm checking whether the time-shift estimate holds, since a lower starting sum would put the peak at a lower height, which may change how long the decay takes. I'm leaning toward a more principled measure for the slow phase rather than relying on the rough peak-height formula.

I'm estimating the peak height as the starting sum minus about 0.335, then placing the peak about 3.3 time units after the point reaches b=0.6, with a slightly longer delay for the lower sums. To read off where that peak falls on the reference decay curve, I'm extending that curve backwards for peaks above 0.865.

I'm defining the shift as s = τ − t_peak and the shifted curve as R(t + s). For P1 the peak lands near t≈11.7 at b≈0.728, which maps back to about t≈13.8 on the reference decay, so the shift comes out near 2.1.

I'm working out the ignition timing for the second starting point, with S around 1.227 and B0 near 0.1985, sampling the integrand at a few values of b. It falls from roughly 37 at the start to about 16 by b=0.3, so the time to reach 0.6 will come out longer than for the first point.

I'm summing the integral over the three intervals to get a total of about 5.08, and the peak height for this starting point comes out near 0.95, which puts the time shift around 5.1 + 3.2 = 8.3.

I'm running the integral for the third starting point, with S around 1.38 and B0 near 0.2315, sampling the integrand at a few values of b. It drops from about 22 at the start to roughly 4 by b=0.6, so this point should take a fair bit longer to ignite than the earlier ones.

Checking P3's decay timing against the reference curve, it comes out about 1.5 time units behind, with the peak near t≈6.25. Now I'm turning to P4, a slow ignitor starting at B0≈0.1075 with S≈0.947, where the sum's loss is small at low b, so I'll need explicit stepping rather than the integral shortcut.

Next I'm evaluating the integrand for the slow ignitor at a few small values of b, where it climbs steeply from about 412 down to 37 as b rises toward 0.25.

I'm working through the integral for the slow ignitor, tallying the sub-intervals from b≈0.1075 up to 0.6 and the sampled integrand values at each step.

Working out the time for the slow ignitor P4: by t=10 its b should be around 0.155, since the cumulative time to reach 0.16 is about 10.65. From there I need a for that point, which comes from the sum S minus b, so I'm about to write that relation out.

I'm working out the time-shift for the slow ignitor: at t=10 its b sits near 0.155 with a around 0.80, and by t=20 it should have climbed to roughly 0.45 since its peak comes later, near t=25.

The estimate for the slow ignitor P4 shifts once the sum is allowed to decline as a falls. Over the first 20 units the loss works out to roughly 0.19 rather than the 0.06 I had assumed, so S drops to about 0.82 by t=20 and a to about 0.37. The constant-S integral is too optimistic here, and I'll redo the timing by stepping the system forward explicitly.

I'm switching to explicit stepping for the slow ignitor, starting from a=0.8998 and b=0.1075 with a step of 2. Each step I'm recomputing b² and the a·b² term to update a and b, and the growth in b is gradually picking up pace.

Stepping the slow ignitor forward by hand now, with the Euler steps showing b climbing from about 0.154 at t=10 to about 0.19 by t=14 while a keeps falling.

Stepping the slow ignitor forward by hand, I'm now switching to dt=1 from t=20 and continuing the Euler updates for a and b.

Stepping the slow ignitor forward by hand with dt=1 now, I'm pushing the Euler updates through t=25, with b rising past 0.43 and a falling toward 0.3.

Stepping the slow ignitor forward by hand at dt=1, I'm pushing the Euler updates through t=29, where b has reached about 0.55 and a has fallen to roughly 0.12.

Now I'm working the slow ignitor forward to the peak at about t=29.5, where b reaches roughly 0.55 and a has dropped to around 0.1, and then shifting its decay curve to read off the values at t=30, 40, 50, 60, and 70.

I'm checking the late-time values for the slow ignitor P4 at t=80 and t=90 and t=100, with b rising and a falling, then noting that the Euler steps probably undershoot the early growth, so its true peak sits a bit earlier. I'm keeping the fast-ignitor integral estimates for now, but I'm moving on to P5 with S around 1.26 and B0 near 0.19, expecting it to ignite a little later than P2, at about T≈5.4.

Now I'm setting the lower-S case for P6 aside for a moment, and I'll estimate its ignition time with the integral, sampling the integrand at b of 0.196, 0.25, 0.3, 0.4, and 0.5.

Next I'm working out the slow ignitor P7 with A≈0.964 and B≈0.0924, where the sum's loss term is a bit larger than for P4, so I'll step it forward explicitly rather than trust the integral.

Stepping the slow ignitor P7 by hand now, with dt=2 from a=0.964 and b=0.0924, and the updates are showing b creeping up slowly while a drifts down.

Stepping the slow ignitor P7 forward by hand, I'm now on the eighth and tenth steps, where b keeps creeping up and a keeps easing down.

Stepping P7 forward, I'm continuing the Euler updates at t=16 to t=20, where b climbs to about 0.19 while a drops to around 0.73. Next I'm extending the same steps to t=22, where b reaches roughly 0.22.

Still stepping P7 forward by hand, now with the Euler updates at dt=1 from t=26, where b is near 0.30 and a is dropping toward 0.56.

Still stepping P7 forward by hand, now with the Euler updates at dt=1 through t=32, where b has reached about 0.51 and a has dropped to roughly 0.24.

Now I'm stepping P7 through t=33 to t=35, where b reaches about 0.565 and a has fallen to roughly 0.11, so the peak sits near t≈34.8.

Plotting the slow ignitor's path at coarser time points now, since Euler stepping seems to lag the true ignition by a few units. I'm taking the ignition near t≈32 and reading off approximate values at t=20, 30, 40, 50, 60 and 70 from the shifted curve.

Working the slow ignitor P4 forward with a coarser step, I'm shifting its timing earlier to about t≈28 and reading off approximate values at t=10, 20, 30, 40, 50 and 60.

Stepping the last slow ignitor, P8, with the Euler updates at dt=4 from t=0 and then t=4 to t=8, where b creeps up only slightly and a drifts down.

Stepping the last slow ignitor P8 forward with a larger step, I'm carrying the Euler updates through t=20 and then t=24, where b has crept up to about 0.11 while a has eased down to roughly 0.99.

Stepping the slow ignitor P8 forward with the same Euler pattern, I'm now doubling the step to dt=2 from t=26 through t=32, where b is near 0.16 and a has eased down toward 0.87.

Now I'm stepping the slow ignitor P8 through the numbers at t=34 to t=38, where b climbs to about 0.32 while a falls toward 0.63, and switching to single steps as it nears the peak.

Stepping the slow ignitor P8 on through t=41 to t=44, where b has climbed to about 0.53 and a has dropped to roughly 0.34.

Working through the remaining Euler steps for the slow ignitor P8, b reaches about 0.667 around t≈47.5, after which the step values turn negative and the peak is passed. Taking the timing into account, I'll place the ignition roughly 15 units in.

I'm now estimating P8's values at the coarser points, shifting the timing earlier by about 29 units to account for the lag, so t=10 sits near a≈1.11 and b≈0.08, t=20 near a≈1.02 and b≈0.10, and t=30 near a≈0.86 and b≈0.17.

Now I'm working out the remaining sample points for P8, with a around 0.42 and b near 0.47 at about t=40, and then the late-time values tapering off toward t=100.

Now I'm checking how far the slow ignitor P15's values hold up, with a slightly smaller margin than P8, so I expect its ignition to come a few units later, near t≈47.

I'm finishing the slow ignitor P15 numbers, with the peak near t≈47.5 and b around 0.66, so I'll take the timing offset as s=-32 and read off the values from there.

Running the Euler steps for P10 now: from a=1.2091 and b=0.0824 the first update gives a≈1.19 and b≈0.088 at t=2, and I'm carrying that forward one more step.

Stepping P10 forward with the Euler updates, I'm pushing through t=6 to t=10, where b climbs to about 0.12 while a eases down toward 1.08.

Stepping P10 forward by hand, I'm on the steps from t=12 to t=18, where b climbs toward 0.24 while a drops to around 0.88.

Stepping P10 further with the Euler updates, I'm now on t=20 through t=23, where b has risen to about 0.52 while a has fallen to roughly 0.50.

Now I'm stepping P10 through t=24 to t=27, where b passes 0.8 while a drops close to zero, and the next Euler step starts to overshoot.

Now I'm working out the P10 values at the coarser time points, shifting the timing earlier by about 14 units since the peak arrives sooner than the Euler steps suggest. That puts t=10 near a≈1.08 and b≈0.13, t=30 near a≈0.04 and b≈0.65, and the later values tapering off toward t=100.

Now I'm running the Euler steps for P17 at dt=2, starting from t=0 and working out a and b at t=2, t=4, and t=6.

Still stepping P17 forward by hand, running the Euler updates at dt=1 through t=12, where b has reached about 0.20 while a has dropped to roughly 0.89.

Still stepping P17 forward with the Euler updates, now computing the values at t=13 through t=16 where b climbs toward 0.33 while a drops toward 0.71.

Still running the Euler steps for the P17 values, now at t=18 through t=21 where b has climbed past 0.7 while a has dropped toward 0.2.

Working through the P17 values now, I'm shifting the timing earlier by about 9 units to account for the peak arriving sooner, which puts t=20 near a≈0.22 and b≈0.70, and then reading off the later points as they taper.

Now I'm checking the fast ignitors with the integral method, estimating P9's timing from its starting values and the effective spacing, which comes out to roughly t≈6.5.

Now I'm working out the fast ignitor P9 with the effective spacing, landing its timing near t≈6.6, then reading its peak around t≈9.9 with a backed-off shift of about -0.3.

Now I'm working through the time constants for P9 and P11 and checking how they compare to the reference values.

Now I'm running the integral estimate for P13 at the lower spacing, summing the segments up to about 10.3, and noting that its peak will likely sit lower than 0.6.

Estimating P13's peak by analogy with P4, which peaks around 0.55 roughly 3.5 units after b crosses 0.5, I'm placing P13's peak near t≈13 with a height of about 0.55, then working out the corresponding R-time.

Now I'm filling in P13's values at the remaining time points from t=20 to t=100, with b peaking and then decaying slowly toward the end.

Now I'm checking P14 and P16 with the same integral method, estimating P14's timing at about t≈5.1 with its peak near t≈8.3, then setting up P16 against P6 since it has a lower spacing but a higher starting b.

Now I'm working out P16 with the integral method: its starting b is higher than P6's but its spacing is lower, so the integral comes to about 6.4 and the peak should land near t≈9.8.

Still working through the P18 values, estimating its integral with the effective spacing and sampling the function at several points along the way.

Now I'm working out the timing for P9 and P11, and checking the rough peak for P1 at around t≈10, where b should be near 0.70.

I'm reading P1's values at t=10, where the peak is still near b≈0.72 and a is dropping to roughly 0.12, and I'm planning to use the shifted reference curve for the points that already peaked.

Now I'm tabulating the reference values for P1 at each time point from t=8 to t=32, with the lowest-a values settling near 0.03 by t=11 and b peaking around t=10.

Now I'm filling in the reference table for the later time points, t=34 through t=88, where a climbs steadily from about 0.10 to 0.47 while b falls from about 0.31 to 0.03.

Now I'm shifting the P2 values by its offset of -0.7, reading the b value at t=10 off the shifted curve.

Now I'm correcting the P2 estimate: its peak sits around b≈0.95, so at t=10 I'll take b≈0.89 and a≈0.04, then read off the later points by shifting the reference curve.

Now I'm tabulating P3's values at the remaining time points, shifting the reference curve by about -1.55 so the peak lands near t≈6.

Now I'm tabulating the P5 values at t=10 through t=100, shifting the reference curve by about -0.5 so its peak lands near t≈8.6.

Now I'm settling P6's peak around t≈10 with a≈0.085 and b≈0.79, then reading the later values off the shifted reference curve. For P9 I'm setting the peak at t≈9.9 with b≈0.86 and a≈0.08, and working out its points at t=20 and t=30.

Now I'm tabulating the P11 values, shifting the reference curve by about +0.6 so the peak lands near t≈8.4 and reading off the points from t=10 through t=70.

Now I'm working through the P12 values, shifting the reference curve by about -1.8 so its peak lands near t≈9.4 and reading off the points from t=10 through t=100.

Now I'm filling in the P2 and P3 values out to t=100, with each point read off the reference curve shifted to its peak, and moving on to P16 at its own offset.

Now I'm tabulating the P18 values, shifting the reference curve by about -3.1 so its peak lands near t≈8.7, and reading off the points from t=60 onward.

Now I'm working out the P1 values: starting from a peak of about 0.73 near t≈10.7, I'm setting a at t=10 to roughly 0.10, then reading off the later points from the reference table shifted by +2.5.

Now I'm working through the decay of the negative-b points, using the factors for A(t) at each time step to set the rate.

Now I'm settling on a simpler way to handle the decay: for each point I treat the coefficient as roughly constant and solve for the reciprocal of b, which gives a closed form I can evaluate at each time step.

Now I'm writing the decay solution for the negative-b points: with the e^{0.068t} factors, I'm rearranging 1/B into a linear form, setting K = 1/B0 − 14.7, and reading off B at each time step from the denominator 14.7 + K·E.

Now I'm estimating the integral of B² over the early interval, since B drops quickly from about -0.2 and its squared values matter for the decay; a rough tally gives something near 0.07 to 0.1, and I'm checking it by evaluating B at t=10, which comes out around -0.04.

Now I'm estimating how much A drops over the early interval: B² is largest at the start and falls off fast, so the integral comes to roughly 0.12, which would pull A down by about 0.11. That's a meaningful change, so I'll need to account for it.

Now I'm working out how much A drops over the early part of the interval, since the squared B values are largest at the start and fall off quickly. Next I need the total integral of B² for each decaying point, so I can shift A by that deficit and let it relax from there.

I'm working out the integral of B² for the negative-b points, using the substitution x = |B|, which turns it into ∫ x/(x+0.068) dx from 0 to m.

I'm computing the integral of the squared negative-b term, which for a decay rate of 0.068 works out to m minus 0.068 times the log of one plus m over 0.068. For m = 0.2 that gives about 0.107, close to my earlier estimate. Next I'm checking the analogous expression for the positive subthreshold case.

Now I'm working out how the deficit from the squared-B integral should feed into A over time: I'll set the early drop as a single offset and let it relax with the same e-fold rate.

Now I'm working out the decay for the remaining points, setting the rate and checking how much A loses over the early interval.

I'm settling on a constant for the decay that's a bit more careful about how A affects the rate, since the coefficient is changing as the deficit builds up.

Now I'm working out how A changes over time for each decaying point, using the deficit from the squared-B integral and the same e-fold rate.

I'm working out a closed form for how A evolves at each time step, with a deficit term G that relaxes at the same e-fold rate, and I'm evaluating the decay factor F(t) at each of the listed time points.

Working through the decay for the first point: its starting value is small and positive, so it's below the threshold and drops away, and I'm setting a constant rate from its reciprocal.

Now I'm working out the decay term for the first point: with an initial value of about 0.018 and a threshold near 0.058, the squared term stays tiny, so I'm getting a deficit of only about 0.003. That leaves A dropping slowly from 1.15 at t=10 to about 1.05 by t=90.

Now I'm computing the decay for the second point, which starts at a negative value of about -0.076, so its reciprocal sets a steeper rate and the values shrink quickly over the time steps.

Now I'm working out the A values for the next point, which has a small negative starting B, so its deficit stays modest and the curve relaxes back toward 1 at a steady rate.

Now I'm checking the decay for the third point, which starts at about -0.018: its rate stays steep, so the B values drop to near zero within a few steps, and the deficit is only about 0.002. That leaves A easing from about 1.09 at t=10 toward 1 at a steady pace, reaching 1.07 by t=30.

Now I'm checking the decay for the fourth point, which starts at about -0.167: its rate is steep, so the B values collapse to nearly zero within a few steps.

Now I'm running the decay for the fourth point: its starting value is about -0.196, so the steep rate pulls B toward zero within a few steps, and A comes out a little below 1 before relaxing back.

Now I'm working out the deficit for the fourth point: its integral comes to about 0.10, so A settles a little lower, from 0.82 at t=10 up to 0.91 by t=60.

Now I'm working out the decay for the fifth point, which starts at about -0.10: its B values drop off quickly, and I'm estimating the A trajectory by finishing the integral of B².

Now I'm working through the decay for the sixth point, with B starting near -0.104, so its values fall quickly toward zero over the steps.

Now I'm working through the decay for the seventh point, which starts near -0.092, so its rate is steep and the deficit stays modest.

Still working through the decay for the seventh point, using the same steep rate to bring its B values close to zero, and I'm adding up the deficit integral to set A's trajectory.

Now I'm working through the decay for the second row, starting with the point whose B value is a small positive number near the threshold, so its rate is set by a coefficient around 12.5.

Working through the decay for the second row now, with the positive starting values for the points near threshold, so the rate comes from a coefficient around 12.5 and I'm checking the A values over the time steps.

Now I'm running the numbers for the third point in the first row, with its decay rate and deficit, so its values settle into a steady curve over the time steps.

Now I'm working out the decay for the fourth row of points, using a steep rate to bring B down to near zero across the time steps.

Now I'm checking the decay for the fourth row, which keeps going down to near zero over the time steps, and I'm adding up the deficit to get A's values at each time point.

Now I'm working through the decay for the sixth point, starting from a small negative B that drops to near zero within a few steps, and I'm setting its deficit term to be fairly modest.

Now I'm working out the decay for the eighth point, with its B values falling steeply toward zero across the time steps.

Working through the decay for the remaining points in that second row, and I'm checking the deficit integrals to set each A trajectory.

Now I'm tabulating the trajectories for the remaining points in the first row, listing each one's A and B values at every time step.

Now I'm working through the decay for the row-two points, starting with the first one, whose B value is near -0.13, so its rate is steep and the curve drops toward zero quickly.

Now I'm checking the remaining time points for this point, which has a steep rate and a deficit of about 0.057, so A settles from 0.948 at t=10 up to 0.985 by t=100. Next I'm moving on to the second point in that row.

Now I'm working through the remaining time steps for this point, where the integral gives a deficit of about 0.063, so A settles from 0.959 at t=10 up to 0.973 by t=40.

Still working through the decay for the third point in this row, with its steep rate pulling B down to near zero over the time steps.

I'm working through the deficit for the fifth point, estimating its A values at each time step. Its starting B is near -0.13, so I'm assuming the deficit at t=10 is about 90% of its long-run value, which nudges A slightly higher early on, to roughly 0.91.

Now I'm working out the corrected deficits for the large-magnitude points, applying the 0.9 factor at t=10 to their early values.

Now I'm working through the remaining points in the fourth row, with the deficit adjusted at t=10 and B falling steeply toward zero across the time steps.

Now I'm checking the remaining points in the fifth row, with the deficit integrals giving A values that rise steadily toward 1 by t=100.

Now I'm finishing the decay for the eighth point, where the steep rate drives B toward zero over the time steps while A rises.

Now I'm wrapping up the deficit for the eighth point, where the steep rate brings B down to near zero and A climbs from about 0.77 toward 0.93 by t=100. Next I'm tabulating the fourth row's first trajectories, starting with P4 at its early time steps.

Now I'm tabulating the trajectories for the third row, listing A and B values at each time step for the points in that row.

Now I'm working out the decay for the remaining point in that first row: with B starting near -0.09, its rate is steep and the deficit comes out modest, so A settles from about 0.77 upward over the time steps.

Now I'm finishing the decay for the third point in the second row, where the starting B is small and positive and the rate is set to pull it down quickly toward zero.

Now I'm finishing the diffusion term for the next point, which starts near zero and is still being tested against the coarse-scale estimate.

Now I'm stepping the coupled values for this point forward in small time increments, checking how the activator and the second variable both fall as the early steps go by.

Still stepping the coupled values forward in small increments, checking how the activator and second variable both fall over the early time steps.

I'm stepping the activator and second variable forward through the later time steps, letting the activator drift up toward 0.82 as the second variable shrinks toward zero.

Now I'm stepping the activator forward through the later time steps, with the second variable decaying toward zero while the activator slowly climbs.

Now I'm working through the remaining values for the fifth point in this row, where B starts near zero and is still decaying.

Now I'm working through the decay for the sixth point in this row, where B starts near -0.13 and the deficit term sets how far A drifts as it falls toward zero.

Now I'm working out the deficit for this point: the steep rate gives a deficit of about 0.068, and A climbs from roughly 1.055 at t=10 to about 1.03 by t=50, with the rest of the trajectory still to come.

Now I'm working out the deficit integral for the seventh point, where B starts near -0.09 and the rate is steep, so the deficit comes out modest and B falls toward zero.

Now I'm tabulating the P6 and P7 trajectories for the third row, listing A and B values at each time step.

Now I'm tabulating the row-four points, checking the trajectories for P7 and the next set of values at each time step.

Now I'm working out the decay for the point at A 1.1378, where B starts near -0.20 and the steep rate makes the deficit integral come out to about 0.105.

Now I'm working out the decay for the point at A 1.2293, where B starts small and positive, so its rate stays close to the base value and B falls gradually toward zero over the time steps.

Now I'm working out the decay for the fourth point, where B starts near -0.22 and the steep rate pulls it toward zero, while A settles in a narrower band than the earlier points.

Now I'm working out the steady-state deficit for this point, which comes to about 0.12, so A settles at roughly 0.82 at the first time step.

Now I'm tracing the activator and second variable for the fifth point at the later time steps, where the second variable starts near 0.05 and decays steeply toward zero.

Now I'm checking the cumulative deficit: the squared B values over the early steps add up to roughly 0.033, so the deficit comes to about 0.031, and G lands near -0.10 if that deficit is spread across the first thirty steps.

Now I'm refining the deficit estimate, cutting the coarse-scale offset at each time step from about 0.016 at t=10 to roughly 0.031 by the end, and recomputing A values across the row.

Now I'm working through the next point in this row, where B starts near -0.015 and the steep rate pulls it quickly toward zero, so A settles only slightly above 1.2 and then drifts down over the later time steps.

Now I'm tabulating the remaining time steps for the fifth row, with P8 and P9 tracking how A and B change from the early steps through t=100.

Now I'm tracing the fifth row's trajectories, starting with the point at A 1.0036, where B begins near -0.015.

Now I'm working out the decay for the point at A 1.0036, where B starts near -0.015, so the steep rate pulls it toward zero within the first few steps and A barely moves from about 1.002 upward over the rest of the trajectory.

Now I'm working out the deficit integral for the coupled pair at this point, where B starts near -0.14 and the steep rate pulls it toward zero, so the integral comes out to about 0.062.

Now I'm working out the deficit integral for the fifth point, where B starts near 0.03 and the rate is a bit gentler, so the deficit settles around 0.06 and A climbs from about 0.89 toward 0.97 over the later steps.

Now I'm working out the next point, where B starts near -0.035 and the steep rate pulls it toward zero.

Now I'm working out the deficit for the eighth point, where B decays toward zero and the integral comes to about 0.007, so A settles near 1.02 and then drifts slowly down.

Now I'm finishing the remaining time steps for the seventh point, where B is nearly zero and A drifts down gently from about 1.18 to 1.05. Then I'm tabulating the first entries for the next point in this row.

Now I'm tabulating the trajectories for the last points in row five, P12 and P13, listing A and B at each time step.

Now I'm tabulating the last points in row six, P14 through P18, tracking A and B at each time step.

Now I'm working out the decay constant for the point at B -0.0617, where the deficit integral comes out to about 0.018.

Now I'm working out the deficit for the fourth point in this row: B starts near -0.077, the steep rate pulls it toward zero quickly, and A drifts upward from about 1.11 at the first step toward roughly 0.98 by t=100.

Now I'm working out the deficit for the sixth row's point at A 0.8139, where B starts near -0.136, and the steep rate pulls it quickly toward zero.

Now I'm finishing the decay for the point at A 0.8139, where B drops toward zero and A climbs from about 0.80 to roughly 0.90 over the later steps.

Now I'm tabulating the P14 and P15 trajectories for row six, listing A and B at each time step.

Now I'm tabulating the P16 and P17 trajectories for row six, listing A and B at each time step.

Now I'm tabulating the remaining entries for P18, with the first step's peak estimated near 1.03 and the later time steps tracking A and B down toward zero. Then I'm listing the row j=7 values for A and B.

Now I'm working out the decay for the first point at A 0.9338, where B starts near -0.061 and the steep rate pulls it toward zero within the first few time steps.

Now I'm tracing the activator for the second point in row seven, where B starts near -0.02 and the steep rate pulls it toward zero within the first few steps, so A settles from about 0.77 toward 0.98 over the later time steps.

Now I'm working out the decay for the third point in row seven, where B starts near -0.098 and the steep rate pulls it quickly toward zero, so A climbs from about 1.06 at the first step and tapers off over the later time steps.

Still working through the decay numbers for the 1.0592 point in row seven: the deficit integral comes out near 0.04, so the activator settles just above 1.00 and drifts slowly down over the later steps.

Now I'm working out the decay for the point at B -0.2297, where the integral comes to about 0.13 and the factor of roughly 1.06 scales the result.

I'm settling the t10 value for the last point in row seven: the deficit is mostly spent in the first few time units, so A should sit near 0.938 at t10 and then rise gradually from there.

Now I'm checking the earlier estimate for the fourth point, where the deficit lands near 0.137 and the early-time decay should be about 0.112 rather than 0.118, so I'll settle on 0.936 at t10.

Now I'm working out the remaining decay for the fifth point, where the numbers settle and A drifts from about 1.07 at t10 down to roughly 1.02 by t100.

Now I'm checking the remaining deficit for the fifth point in row seven, where the integral settles near 0.005 and A eases from about 1.006 at t10 down toward 1.003 by t50.

Now I'm checking the activator at t60 and t70, where it sits near 1.002 and drifts slowly down while the inhibitor stays tiny.

Now I'm stepping the activator and inhibitor forward in small increments for the current point, tracking how the decay terms shift at each step.

Now I'm stepping through the activator and inhibitor at the next time steps, where the decay terms shrink as A drifts down from about 1.02 and B falls toward zero.

Now I'm stepping the activator and inhibitor through the last few time steps, where the decay terms keep shrinking and A eases down toward 1.

I'm checking the activator at the later time points, where the values settle from about 1.16 at t10 down to roughly 1.00 by t100, while the inhibitor falls steadily toward zero. The numbers are sensitive enough here that the coarse step size could matter, so I'm keeping an eye on whether the system stays near threshold.

Now I'm working through the decay for the point at A 1.0371, B -0.1821, where the steep rate pulls the inhibitor toward zero within the first few steps.

Now I'm working out the decay for the point at B -0.1821, where the steep rate pulls the inhibitor toward zero within the first few steps.

Now I'm tabulating the values for each grid point in row zero, with A and B tracked across the ten time steps.

Now I'm tabulating the A and B values for the remaining points in row zero, listing each point's activator and inhibitor at every time step.

Now I'm tabulating the activator and inhibitor values for the remaining point in row zero, which is i6, and listing them at each time step.

Now I'm tabulating the remaining values for row one, listing the activator and inhibitor at each time step for each point.

Now I'm tabulating the remaining values for row one, listing the activator and inhibitor at each time step for the next few points.

Now I'm tabulating the activator and inhibitor values for the remaining points in row one, listing each one's trajectory across the time steps.

Still tabulating the values for row two, listing the activator and inhibitor at each time step for the first point.

Now I'm tabulating the activator and inhibitor values for row two, working through each point's trajectory across the time steps.

Now I'm tabulating the activator and inhibitor values for the remaining points in row two, listing each one's trajectory across the time steps.

Still tabulating the values, now working through the row three entries.

Still tabulating the values, now filling in the remaining point in row three and its neighbours across the time steps.

Still tabulating the values, now filling in the remaining entries for row three and the next point's activator and inhibitor across the time steps.

Still tabulating the values, now filling in the grid's last row with the activator and inhibitor at each time step.

Now I'm filling in the per-point values for the next stretch of the grid, tracking the activator and inhibitor across the time steps.

Still tabulating the activator and inhibitor values, now filling in the remaining points in row four.

Now I'm tabulating the A and B values for the remaining points in row five, working through the activator and inhibitor trajectories across the time steps.

Still tabulating the values, now filling in the remaining points in row five and the next point's activator and inhibitor across the time steps.

Still tabulating the values, now filling in the remaining points in row five and the next point's activator and inhibitor across the time steps.

Still tabulating the values, now filling in the activator and inhibitor trajectories for row six, starting from the first two points.

Still tabulating the grid values, now filling in the activator and inhibitor trajectories for row six's remaining points.

Now I'm tabulating the activator and inhibitor values for the last points in row six, where the trajectories keep easing toward their steady levels.

Now I'm filling in the activator and inhibitor values for row seven, working through each point's trajectory across the time steps.

Still tabulating the values, now filling in row seven's remaining points.

Now I'm working through the last activator and inhibitor values for row seven, where the numbers keep easing toward steady levels.

Still tabulating the values, now filling in the final row's activator and inhibitor numbers for the last point.

