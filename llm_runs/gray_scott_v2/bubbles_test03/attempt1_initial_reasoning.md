I'm predicting the outcome: the diffusion term is negligible at this grid spacing, so each point evolves under the local reaction ODE with feed rate 0.098 and kill rate 0.057, and the trivial fixed point is A=1, B=0.

I'm working out the nontrivial fixed points from the balance conditions, which gives A(1−A) ≈ 0.245 and so two candidate pairs for (A, B). Checking the Jacobian at the lower-A point, the trace is negative and the determinant positive, so I'm checking the eigenvalues next.

I'm checking the other fixed point at (0.57, 0.27) and its Jacobian gives a negative determinant, so it's a saddle. The trivial point at (1, 0) is a stable node, which means the system is bistable, and starting values near (0.43, 0.37) likely fall into the basin of the stable spiral.

I'm sorting out which starting points sit near the high-A, low-B side, where the trajectories could tip toward the trivial state. Estimating the basin means locating the saddle's stable manifold, so I'm computing the saddle's eigenvalues and starting on that calculation.

I'm finding the eigenvector for the saddle's stable direction, which gives a slope of about -0.33 through the saddle point. Comparing that line against points at lower A, I'm wondering whether some starting values fall below it and head toward the trivial state, though the curved manifold may shift the boundary.

I'm tracing the boundary further: the unstable direction from the saddle puts points just below the stable manifold line on the trivial side, and points above it on the spiral side, though the curved manifold may bend that boundary far from the saddle.

I'm checking whether the point at (0.457, 0.286) falls below the saddle's stable line, which would send it toward the trivial state, though the linear picture may not hold that far from the saddle. I'll set the diffusion aside and plan to integrate the ODE directly for points near the threshold.

I'm checking the sign of the slow drift at a nearby point, which gives a small move toward higher A and lower B, so it tends to slide away below the saddle's stable line. Whether that holds across the whole basin is less clear, since the curved manifold may not follow the linear estimate. I'm considering tracing the stable manifold backward from the saddle to see which side the spiral's basin falls on.

I'm checking whether points just below the saddle's stable line go to the trivial state, so I'm planning to integrate the ODE numerically from a borderline starting point like (0.4568, 0.2863) with a step of 2, since the linear picture may not hold that far from the saddle.

I'm stepping the ODE forward with a midpoint method from (0.4568, 0.2863) using a step of 4. At the midpoint the slow drift is still toward higher A and lower B, which takes me to about (0.5124, 0.2624) at t=4.

I'm checking the late-time steps: the midpoint run carries the point to about (0.5576, 0.2425), with B still falling and A still rising, which puts it past the saddle and on course for the trivial state at (1, 0). That suggests the basin of the spiral and the basin of the trivial state are separated by the saddle's stable manifold, and points like this one land on the trivial side.

I'm checking whether the spiral's basin really is stable over long times, since trajectories starting far away might escape it. To map the boundary more carefully, I'm going to integrate backward from the saddle along its stable direction, toward lower A and higher B, and I'm starting that calculation now.

I'm stepping the backward integration forward from the saddle, using a midpoint step of 10 to move toward lower A and higher B. The velocity there is small, so I'm still working through the step and computing the next point.

I'm stepping the backward integration from the saddle with a midpoint step of 6, and the point moves to about (0.4536, 0.3114). Here the velocity is growing as B rises, so I'm working through the next stretch of the trajectory.

I'm stepping the backward integration from (0.4052, 0.3392) with a midpoint step of 4, which puts the point near A≈0.38, still moving toward lower A and higher B along the saddle's stable branch.

I'm iterating the backward integration from the saddle, and the point has moved to about (0.3512, 0.3686) with the velocity growing as B rises. A midpoint step of 3 takes it to roughly (0.2973, 0.4027), so the stable manifold keeps curving toward lower A and higher B.

I'm tracing the boundary as a curve of points, from about (0.57, 0.27) down to (0.30, 0.40), and checking that points below it head toward the trivial state.

I'm checking whether points with high A and high B, like (0.527, 0.437), stay in the spiral's basin, since their forward motion pushes A down and B up, so they could circle back and cross the stable manifold.

I'm setting up the linearization near the fixed point, writing the Jacobian matrix with its first row starting at -0.2277.

I'm working out the Jacobian at the spiral fixed point, which has trace about -0.073 and determinant about 0.0049. That gives a complex-conjugate pair with real part near -0.036 and imaginary part about 0.06, so I'm now computing its exact frequency.

I'm checking the fixed point more precisely, getting A ≈ 0.4304 and B ≈ 0.3602. Since the deviations are around 0.1, I'm writing out the linearized solution with the decay rate and the frequency, and I'm working out the coefficient matrix that multiplies the initial offset.

I'm working out the time-dependent deviations from the linearized solution, using the matrix coefficients to see how each component changes over time. The transient amplification could be significant here, so I'm tabulating the decay factors at intervals from t=10 to t=100 and checking the phase at the first few times.

I'm checking the cosine and sine values at each time step against the linearized solution, confirming the first few entries before moving on to the later times.

Now I'm computing the scaled coefficients for the linearized solution at t=40 through t=50, reading off the decay factors and the sine and cosine terms at each step.

Now I'm working through the linearized solution at t=50 to t=100, tracking how the decay factors and the sine and cosine terms shape the coefficients for each deviation.

I'm now checking the stable manifold's shape against the basin boundary, and I want to see whether a nonlinear run from a point with large deviation matches the linear estimate before I classify the rest.

I'm checking the other branch of the stable manifold, which bounds the spiral's basin from the far side. At (0.6, 0.262) the flow is nearly zero, and backward from the saddle it pushes toward higher A and lower B, so I'm testing points further out at (0.7, 0.24) to see where that branch leads.

I'm confirming that the branch running toward large A doesn't wrap around the region of interest, so every point above the curve belongs to the spiral's basin. Now I'm turning to classify the 64 points against the piecewise-linear boundary, starting with its first segments.

I'm tabulating the stable manifold's boundary values at evenly spaced A from 0.33 to 0.42, linearly interpolating between the computed segments, so I can check each point's side of the curve.

I'm now sorting the 64 points by which side of the stable-manifold curve they fall on, starting with the first few: (0.4467, 0.2921) lies below the curve, so it heads to the trivial state, while (0.4630, 0.3843) and (0.4258, 0.3962) are above it and belong to the spiral. The point (0.3851, 0.3574) is only about 0.007 above the curve, so it's a borderline case I'll need to check more carefully.

Now I'm checking the borderline points against the curve: (0.4944, 0.3103) sits about 0.01 above it, so it's still in the spiral's basin. (0.5168, 0.3291) is also above, so it goes to the spiral too. The point (0.3360, 0.3575) falls below the curve, which makes it look like it heads to the trivial state, even though it has moderate B.

I'm sorting the remaining points against the stable-manifold curve: (0.3555, 0.3816) and (0.4728, 0.3198) sit above it, so they belong to the spiral, while (0.4774, 0.2934) and (0.3923, 0.3393) fall below and head to the trivial state. The point (0.3395, 0.3359) is also below the curve, and the next one, (0.4836, 0.3038), is still being checked.

I'm going through the remaining points against the stable-manifold curve, and the one at (0.4836, 0.3038) is only a hair above it, so it's borderline. Most of the rest fall clearly on one side: the spiral's basin for the points above, and the trivial state for those below.

I'm going through the remaining points against the stable-manifold curve, checking which side each falls on. Most of these sit clearly above it, so they belong to the spiral's basin, and I'm now starting on the next one at (0.3773, 0.3732).

I'm going through the rest of the points against the stable-manifold curve, and most of them fall clearly into the spiral's basin or the trivial state. A few are borderline, like (0.4457, 0.3196), which sits within a few thousandths of the curve, so I'll need to look at those more carefully.

I'm checking the last few points against the boundary, and the two borderline cases, (0.4836, 0.3038) and (0.4457, 0.3196), sit within a few thousandths of the curve, which is about as accurate as my interpolation gets, so they're coin flips.

Near-boundary points would linger close to the saddle for a while before drifting off, since the unstable eigenvalue is only about 0.053. For the borderline ones, the escape time from the saddle stretches to around 100, so they would sit there for most of the window. Points with a larger margin, around 0.01, would leave much sooner.

Next I'm tracing a trajectory from (0.4568, 0.2863) forward, since at t=8 it sat at (0.5576, 0.2425), and comparing where it heads against the saddle near (0.57, 0.27).

I'm tracing the trajectory forward from (0.5576, 0.2425) with a step of 5, using midpoint estimates for the reaction terms. The first step takes it to about (0.6063, 0.219), and I'm now evaluating the next midpoint to keep the integration going.

I'm stepping the trajectory forward with midpoint estimates, and by t=23 it has reached about (0.7021, 0.1635). The next midpoint, near (0.7282, 0.1471), is what I'm evaluating now.

I'm stepping the trajectory forward through two more midpoint updates, taking it to t=33 at about (0.8146, 0.0905), and I'm now evaluating the next midpoint near (0.8434, 0.0721).

I'm stepping the trajectory forward with midpoint estimates again, and by t=43 it has reached about (0.9135, 0.0320). Now I'm noting that B is small and decaying, while A is relaxing back toward 1.

I'm stepping the trajectory forward from t=43, where B has dropped to about 0.032 and A is near 0.91. With a few more midpoint updates, it reaches roughly (0.944, 0.017) at t=48. After that, B decays with a rate near 0.14 while 1−A decays with the rate 0.098, so by t=58 B is only about 0.004 and 1−A about 0.021.

Now I'm sketching the trajectory as a template, taking its position at t=10, 20, 30, and on toward t=40.

I'm tracing the trajectory's position at t=50, 60, 70, and 80 using the decay rates for A and B: by t=60 A sits near 0.983 and B has fallen to about 0.003.

Now I'm looking at the points that start in the trivial basin but sit close to the manifold, where the timing could differ. One at (0.3360, 0.3575) lies in a different region with lower A, so I'll need to trace its trajectory separately.

I'm going through the remaining points against the boundary curve, checking each margin against the saddle's influence. Most of these sit clearly below the curve, which points to the trivial state, while a couple are within a few thousandths of it, which makes them borderline.

Checking a few borderline points forward from the manifold, starting with the one at (0.3851, 0.3574), where the margin is only about 0.007.

I'm checking the points near the stable manifold, where the margin is small enough that they'll linger near the saddle before leaving. For those, I'll hedge by predicting values close to the saddle for longer, since my curve is only accurate to a few thousandths.

I'm checking the spiral-bound points directly instead of trusting a linear approximation, starting with (0.5270, 0.4371). The first step in that test takes A down to about 0.21 and pushes B up to about 0.58, which is a large move.

I'm working through the nonlinear integration for the spiral-bound point at (0.527, 0.4371), which pushes A down and B up faster than a linear estimate suggests, so I'll switch to smaller steps of 2.5 for accuracy.

I'm stepping the spiral-bound trajectory forward in half-unit increments from (0.527, 0.4371), where the drift pushes A down and B up, and by t=3.75 the intermediate estimate has A near 0.34 and B near 0.55.

Now I'm stepping the spiral-bound trajectory forward at half-unit steps, where A falls to about 0.27 and B climbs to about 0.56 by t=7.5.

Comparing the nonlinear integration against the linear estimate for this spiral-bound point, the linear version overshoots. Now I'm continuing the nonlinear steps from t=10 to trace the full trajectory.

I'm stepping the nonlinear integration forward in steps of 2.5 to see whether A keeps falling, which it seems to do. The values so far show A near 0.29 and B near 0.47 at t=15, with the next midpoint at t=17.5 already showing A rising again.

I'm running the spiral-bound trajectory forward from t=20 with midpoint steps of 2.5, where A is near 0.33 and B near 0.43, and the drift is still pushing A up slowly while B falls.

I'm running the spiral-bound trajectory forward in midpoint steps of 2.5, now at about A=0.41 and B=0.36 around t=35, with A still rising slowly and B still falling.

I'm stepping the spiral-bound trajectory forward in midpoint steps, now at about A=0.425 and B=0.355 at t=40, with the deviation from the fixed point near (0.43, 0.36) at roughly (-0.005, -0.005). I'm about to switch to a linear estimate from that point to see how it settles.

I'm working out the trajectory's next points from the linearized drift at the spiral fixed point, extending the deviation-based estimates out to t=70.

I'm carrying the linear approximation forward from the spiral point at t=40, using the small deviation there to estimate where the trajectory sits at t=50 through t=100. It settles near (0.43, 0.36), though the crude midpoint steps make these later values sensitive to error.

I'm going back through the spiral path in the nonlinear integration: A falls to about 0.25 while B rises to about 0.55, then the trajectory comes back around near t=30 to 40 and overshoots slightly. Its approach is a rotation, with A below and then B dropping below its fixed-point value, and the oscillation amplitude is roughly 0.015. Since the linear decay rate is small, the transient can grow before it decays, so the late-time values need care. I'm now looking for a way to handle all the spiral-bound points without integrating each one separately.

Linear approximation overshoots here: at t=10 the linear estimate gives A≈0.209, while the nonlinear integration gives A≈0.257, so I'm checking whether a scaling correction is enough. Rechecking t=20 linearly gives A≈0.13 against the nonlinear 0.325, a much larger gap.

I'm noticing the linear estimate is far off at t=20, so I need a different approach than linearizing for these large deviations. Integrating each of the 64 points separately would be too expensive, so I'm considering grouping them by starting position and finding a shared pattern in how the spiral-bound trajectories move through the phase plane.

I'm noting that the flow circulates counterclockwise around the fixed point, so points below it drift right toward the saddle. To handle the 64 spiral-bound points, I'm thinking about picking a few representative starting positions and tracing their paths, starting with one from the left at (0.3561, 0.4327).

I'm splitting the nonlinear trajectories by their starting regions, since the linear estimate breaks down at large deviations. Next I'm checking where the nullcline B = 0.155/A falls for A between 0.35 and 0.45, which gives the boundary the flow has to cross.

I'm looking at where the two nullclines sit, B = 0.155/A and B = √(0.098(1−A)/A), and they run close together for A between roughly 0.43 and 0.57. Above both curves the flow pushes up-left, and below both it pushes down-right, so points far from that band get carried a long way before settling.

The two nullclines lie close together between A≈0.43 and 0.57, so the flow is slow there, while points off that band get pushed up-left or down-right. Checking which curve sits higher on each side of that band tells me which way a point will move.

I'm checking which side of the two nullclines the point at (.4728,.3198) falls on, since both curves sit near .33 there and the point lies below them, so it should drift down-right toward the saddle.

I'm checking the nullcline geometry: the trajectory starting just below both curves near (0.47, 0.32) should drift down-right toward the saddle, then may loop back up-left along the unstable manifold, so I'm going to simulate a path leaving the saddle to see where it lands.

I'm checking whether the trajectory starting near the saddle, at (0.53, 0.30), stays on the unstable manifold, and I'm beginning a midpoint step of size 5 from there.

I'm checking the first midpoint step from the saddle-side start: the field gives roughly F_A≈-0.002 and F_B≈0.0015 there, so the trajectory moves up-left. I've got the point at about (0.50, 0.31) after two more steps, but at (0.4999, 0.3144) my F_A estimate is coming out near -0.0004 where I expected a larger value, so I'm going to recheck that arithmetic before trusting the trajectory.

I'm finding that the midpoint step from t=10 gives A≈0.51 and B≈0.31, and I've caught a slip in my earlier subtraction that I'm correcting now. The next midpoint evaluation is still in progress, so I'm working through its values.

Still stepping the midpoint integration forward from t=15 to t=20, where the drift in A is around -0.0029 and in B around 0.0019.

Running the midpoint step forward from t=25 to t=30, the drift in A is about -0.0028 and in B about 0.0018, so the trajectory keeps sliding down-right toward the saddle. I'm getting A≈0.454 and B≈0.352 at t=30, and I'm checking the next midpoint evaluation.

I'm stepping the trajectory forward from t=35 to t=40, and it lands near (0.431, 0.365). That's close to the fixed point, so I'm linearizing around it to estimate the spiral that follows.

I'm checking the fixed-point stability by linearizing near the equilibrium, and the deviations shrink slowly over about 50 time units. The trajectory leaving the saddle creeps along the nullclines and settles toward the fixed point.

I'm sorting the remaining spiral-bound points into rough groups: those sitting above the nullclines that make an up-left excursion before settling, those creeping slowly from below, and those headed for the trivial fixed point. To place each one, I want to measure how far it sits above the nullcline, using the .155/A curve as a rough reference.

Now I'm sorting the 64 points into classes by how far each sits above or below the nullcline B = 0.155/A, starting with point 1, which sits above it and gets a medium upward excursion.

Now I'm sorting the remaining points by whether they sit above or below the nullcline B = 0.155/A, checking how far each one is from it to decide whether it makes an upward excursion or creeps slowly toward the saddle.

I'm sorting the remaining points by where they sit relative to the nullclines: the ones well above get a large or medium upward excursion, while point 7 lies close to the fixed point and will move slowly. Next I'm turning to the j2 group, starting with point 0 at (0.3395, 0.3359).

I'm sorting the next batch of points by how far each sits above or below the nullclines, starting with point 0 of j3 at (0.3690, 0.4102).

I'm sorting the remaining points by where they sit against the nullclines: point 0 of j3 sits between them and moves slowly, points 2 and 3 lie below and creep down-right, and point 4 also sits between, so it moves slowly too. Point 5 starts near the saddle and will linger before heading for the trivial fixed point, while point 6 lies just above the curves and makes a small upward excursion.

I'm sorting the last points of the j4 group by where they sit against the nullclines: points 0, 4, and 5 lie just below or near them and creep slowly, point 1 sits almost exactly on the fixed-point band and moves slowly, point 2 lies well above and makes a large upward excursion, point 3 makes a small one, and point 6 lies below and creeps toward the saddle.

I'm sorting the remaining points of j5 by where they sit against the nullcline B = 0.155/A: point 0 lies well above and gets a small upward excursion, point 1 sits between the curves and moves slowly, and point 3 lies far above and makes a large one.

I'm sorting the rest of the j6 points against the nullcline B = 0.155/A, and point 0 sits below it, so it creeps slowly. Points 3, 6 and 7 lie above and make upward excursions of decreasing size, while points 1 and 2 head straight for the trivial fixed point. Now I'm starting j7, where point 0 lies well below the curve and will drift down-right toward the saddle.

Now I'm sorting points 0 through 7 of the last group by how far each sits above or below the nullcline, with the small and large upward excursions assigned accordingly.

I'm checking how points just above the nullcline behave near the fixed point, where the nullclines are nearly parallel and the excursion should be small. A deviation of 0.02 straight up gives a sizeable push in A after about ten time units, roughly a 2.7-fold amplification from the linearized dynamics, and I'm working out the remaining components of that linear estimate.

I'm going to step the midpoint integration for the U-medium template starting at (0.4630, 0.3843) with dt = 2.5, since that point sits well above the nullcline and should make a medium upward excursion.

I'm running the midpoint integration for the medium upward excursion, with dt = 2.5, and the values so far show the A-rate shrinking from about -0.016 toward -0.012 as the point moves toward the fixed point.

I'm stepping the midpoint integration forward through t=6 to t=8.75, and the A-rate keeps shrinking in magnitude, from about -0.010 to -0.005, as the point drifts toward the fixed point.

I'm stepping the midpoint integration further, at dt = 5, and the A-rate is now small and slightly negative, so the point is drifting toward the fixed point and the nullcline crossing.

Now I'm stepping the midpoint integration further, tracking the A and B values at each half-step, and the A-rate keeps shrinking in magnitude as the point drifts toward the nullcline crossing.

Now I'm working through the integration of the medium upward excursion, tracking the A and B values step by step as the point drifts toward the fixed point.

Now I'm linearizing around the fixed point to estimate the drift for this small offset, then stepping the trajectory forward in larger increments to see where it settles.

Now I'm tracing the medium upward excursion forward in larger steps, with the point settling near A≈0.43 and B≈0.36 as it drifts back toward the fixed point.

I'm checking the medium excursion from the other starting point, and the late-time path settles near A≈0.43, B≈0.36. The large excursion ends up on the same slow return along the nullcline band, overshooting slightly above A*, so both trajectories end up tracing nearly the same late-time route.

I'm now looking at the points that start below the curves on the left, which head down-right toward the saddle, and I'm stepping one of them forward with a midpoint update to see how far it moves.

I'm stepping the creep-from-left trajectory forward with midpoint updates of size 2.5, and the A-rate is still positive while B falls, so the point keeps drifting down-right.

I'm stepping the creep trajectory forward with midpoint updates of size 5, starting from where it reached about (0.449, 0.326), and checking whether it keeps drifting toward the saddle along the stable manifold.

I'm stepping the creep trajectory forward again with midpoint updates, now at a step size of 5, and the A-rate is falling while B keeps drifting down along the stable manifold toward the saddle.

I'm running the Runge-Kutta-style midpoint steps on the creep trajectory, and at the current step it has reached about (0.5085, 0.3055) with the A-rate still small and positive while B keeps falling.

Checking whether this point really lies on the spiral side, since the margin above the nullcline seems to grow, which shouldn't happen along the stable manifold. Probably my curve estimate is slightly off. The flow here is turning upward near (0.51, 0.305), well before the saddle, so the point won't linger close to it. Next I'll follow the path the unstable manifold would trace from this spot.

I'm stepping the creep trajectory onward with midpoint updates of size 5, and the A-rate is now nearly zero while B keeps dropping, so the point is still tracing the unstable-manifold side near (0.51, 0.31).

Now I'm stepping the creep trajectory forward again with midpoint updates, and it has reached about (0.495, 0.322), with the A-rate still nearly zero while B continues to rise slightly as it heads onto the unstable-manifold path.

I'm comparing the late-time path of the stable-manifold creep against the unstable-manifold trace I worked out earlier, and they line up with an offset: the creep point at t≈50 matches that path at roughly t≈15, so the time offset is about 35.

I'm sketching the creep template's sampled positions at each time, and the late-time points are being matched against the earlier unstable-manifold path with a time shift of about 35 to 36.

Checking the margins on the "trivial" points now: my manifold estimate seems to be off, so a few points I had classified as trivially decaying, with small negative margins, might actually be bound to the spiral.

Now I'm checking whether the points I marked as trivially decaying, with small negative margins, might really be bound to the spiral, since my manifold estimate looks off. Along the creep path the margin above the nullcline stays roughly constant at about 0.008 to 0.012, which fits the invariant manifold, and the turnaround near A≈0.51 confirms the curve is a little too low.

I'm checking whether the borderline points near the saddle, which sit only a hair above or below the curve, will linger there for a long time. My curve estimate is good to about 0.003, so I can't tell which side they fall on. I'll predict that they hover near the saddle around (0.55–0.57, 0.27–0.28) through the middle times, and then hedge the later values.

I'm settling on a plan for the borderline points near the saddle: since my curve is only accurate to about 0.003, I'll let the ones just above the curve linger and return to the spiral, and the ones just below head off on the trivial side. Now I'm setting up the first trivial-bound template, starting at (0.4568, 0.2863) with a margin of about -0.029, and tracing its sampled positions out to t=60.

Now I'm sorting the trivial-bound starting points by their margin and position. The ones just below the curve, like (.4467,.2921) and (.4421,.2988), should take a few extra time units to leave. The one at (.4244,.2831) should move faster. On the left side, the points around (.34,.34) to (.36,.36) have to travel along the stable manifold first before they head off to the trivial fixed point.

I'm estimating how many time units the low-A trivial points need to reach the starting region near (0.449, 0.326), adding about ten units on top of their own drift. For the points just below the saddle, the escape delay depends on how far each margin sits from zero, since the deviation grows roughly like e^(0.053t). The smaller the margin, the longer they linger, so the near-saddle cases add a dozen or so time units.

I'm estimating how many time units each near-saddle and low-A trivial-bound point needs to escape, using the margin to set the linger time and adding travel time along the stable manifold for the points further left. The smallest margins, around -0.0045 and -0.0004, take the longest, roughly 30 to 80 extra units, while the ones closest to the trivial side add only a few.

I'm adjusting the time shifts for the points that start further along the trajectory, so the ones farther below the manifold are moved earlier by about eight units. Then I'm working out the template positions at the intermediate times between 8 and 38, since the one starting at (0.4568, 0.2863) needs to be offset for these shifted starts.

I'm estimating how the points near the saddle behave while they wait: each one first drifts toward roughly (0.54, 0.275) along the stable manifold, then lingers there before peeling off. Once the delay is set, I'll read each point's later positions off the original template, shifted by that delay.

I'm sketching a departure path for the points that linger near the saddle, since the earlier trivial-bound trace never actually passed close to it and will need a shift to line up.

I'm working out the delayed trajectories for the trivial-bound points: they'll first drift toward the saddle near (0.54, 0.28), linger there, and then peel off along the unstable direction toward the trivial fixed point, so I'm tracing a departure path from about (0.565, 0.268) through (0.59, 0.24) and on.

Sketching the spiral templates by size next: for the large-amplitude ones, A dips toward about 0.25 to 0.35 and B peaks near 0.5, with the excursions shrinking as the oscillation amplitude drops.

Now I'm laying out the numbers for the spiral-type trajectories: the large-amplitude ones dip toward roughly A≈0.25 to 0.35 and peak in B near 0.5, while the medium ones settle into a tighter orbit and the small ones barely move from their starting point.

I'm working through a quick numerical step on the small-amplitude spiral point starting near (0.4258, 0.3962): the linear estimate overshoots, so I'm going to integrate it with smaller steps for the first stretch to see how much the nonlinear terms damp it.

Still stepping through the integration by hand, now on the small-amplitude spiral: the predictor gives a slightly larger drop in A at each half-step, and I'm carrying the corrected values forward to the next checkpoint.

Now I'm running the small-amplitude spiral point through a hand integration, stepping it forward in half-steps until it reaches about (0.367, 0.416) at t=10.

Still running the small-amplitude spiral point by hand, now at about (0.378, 0.394) at t=20 with the B-drift slowing as it turns.

Still running the small-amplitude spiral point by hand, now stepping it to about (0.391, 0.382) at t=25 as the drift in B keeps easing off.

Still running the small-amplitude spiral point by hand, now working through the half-steps to about (0.425, 0.359) at t=40, with the deviation from the fixed point getting small.

Still working out the late-time values for the small-amplitude spiral, now settling near (0.429, 0.361) at t=100.

Now I'm writing out the template positions for the small-amplitude spiral, which trace a tight orbit back toward the fixed point. For the very small offsets near the fixed point, I'm estimating the linear drift first, beginning to compute the first few time steps.

Checking the small-amplitude point near the fixed point: the linear estimate gives it drifting slightly negative in A and positive in B over the first stretch, and I'm working through the values at t=20 to t=60 to see how they settle back toward the fixed point.

I'm checking which of the sample points sit along the slow band left of the fixed point, since they seem to follow the same creep path as the earlier trace.

I'm tracing the points just left of the fixed point, which seem to sit on the same slow path as the earlier trace, so each one can be read as that template shifted forward by about 12 to 13 time units. The point at (0.3561, 0.4327) is further out and still drifting slowly leftward, since the local balance there is only weakly pushing it back.

Now I'm checking the remaining sample points near the fixed point: the one at (0.3561, 0.4327) looks like the earlier trace at about t=11, so I'll shift that template forward. The point at (0.3851, 0.4037) is moving slightly left while sitting just above both nullclines, so it's tracing a small loop rather than following the main path.

I'm estimating the trajectory of a point just left of the fixed point by shifting the T3 template forward about 9 time units, which puts it near (0.376, 0.395) at t=10. I'm also starting on the point at (0.3902, 0.3908), checking where it sits relative to the two nullclines.

I'm checking the point at (0.3572, 0.4186), which sits below both nullclines by roughly 0.012, so it's drifting slowly while its local balance gets worked out. Once that's settled, I'll shift its path along the same creep template as the others.

I'm checking whether this point, which sits below both nullclines by about 0.05, will turn around earlier than the smaller-margin creep path, perhaps near A≈0.45. To see that, I need to find where it crosses back over the nullcline structure.

I'm checking the slope at the point (0.3572, 0.4186) by evaluating the reaction terms at its midpoint, which shows it drifting right and down. Stepping it forward five time units puts it near (0.3675, 0.4032), and I'm starting to evaluate the next slope there.

Shifting the T3 return path by about 12 time units puts this point near (0.3835, 0.389) at t=10. I'm running it forward from there to see where it turns around.

Now I'm sorting the points that lie below both nullclines into a C-type group, each with its margin from the nullcline band.

Next I'm checking the slow creep trajectory of the C-type points against the unstable manifold, comparing where they should sit at t=80 to t=100.

I'm sorting the points below the nullclines and estimating how long each one lingers in the slow zone near the saddle, with the template shifted by each point's margin. Points with a bigger margin turn back sooner, so I'll adjust the time offset for each one.

I'm stepping the slow-creep template forward for a set of points, picking a time shift for each based on its margin from the nullcline band. I'm tabulating the template positions at each time step from t=0 to t=80, which shows the path dipping toward A≈0.51 before turning back.

I'm laying out the late-time values for the creep template, using a shift that depends on each point's margin from the nullcline band. For the points with a larger margin, the plateau near the saddle gets shorter, so I'm cutting that section out and joining the path at an earlier time.

Now I'm working out how far each point's starting offset shifts its place on the creep template, with points closer to the fixed point getting larger shifts and points already farther along needing only small corrections.

Now I'm matching the remaining sample points to positions on the creep template, using each one's offset from the template's starting point.

I'm building the time-shifted creep template for each of the points below the nullclines, giving each one an offset based on where it starts along the curve and an extra shift from its margin, so that points with larger margins turn back sooner.

Tabulating the slow-creep template at regular time steps out to about t=135, with each step showing the point's A and B coordinates as they drift toward the fixed point.

I'm assigning each of the C-type points an offset along the creep template and a cut length based on its margin from the nullcline band. The first point, at (0.3851, 0.3574), gets a small offset of about 2.5 and a negative cut, since its small margin means it lingers longer near the saddle. The next point, at (0.4944, 0.3103), sits much further along the template and needs a much larger offset.

I'm assigning each remaining point a template offset and a cut length based on its margin from the nullclines, with the cut for the point near (0.3486, 0.3983) worked out next.

I'm comparing the margins along the family of trajectories: the one near m=0.04 goes straight to the fixed point, the one near m=0.009 lingers on the long plateau, so m=0.028 should land somewhere in between, turning back around A≈0.45.

I'm sketching each C-family point as a time-shifted copy of the creep template, with the shift set by how close its margin sits to the nullcline band. Points with a larger margin lose part of the long plateau and turn back earlier. For the one starting near (0.3486, 0.3983), I'm estimating that at t=10 it moves down and to the right toward roughly (0.42, 0.355).

I'm tracing a point that starts near (0.3486, 0.3983): under the local reaction terms it should drift down and to the right, reaching roughly (0.405, 0.362) after ten time units, then keep sliding toward about (0.465, 0.337) before it starts to turn back.

I'm tabulating the trajectory for the margin-0.009 case, with each value at t=10 through 100 listed as a drift that slows toward the saddle. Next I'll write out the margin-0.015 version, applying a nine-unit time shift after t=15.

Now I'm tabulating the trajectories for three margin values, m=0.015, 0.02, and 0.028, at t=10 through 100, with each family drifting toward the fixed point at a different pace.

I'm tabulating the m=0.007 trajectory: the A and B values at each time step from t=10 to t=100, with the later steps leaning on the m=0.009 template shifted back by about five time units.

I'm assigning each point a time offset on the creep template, using its margin from the nullclines to set how much of the plateau it skips. The first point, near (0.385, 0.357), gets a small offset and a negative cut, so I'm sampling its positions at t=10 through 30 from the shifted template.

I'm working out the trajectory for the point starting at (0.3851, 0.3574): with an offset of about 20 time units on the creep template, its A and B values at t=10 through 100 come from the template's later section, so I'm tabulating those positions as it slowly drifts toward the fixed point.

I'm tracing the trajectory that starts near (0.5168, 0.3291), where the unstable path from the saddle sits nearby and the flow pushes it up and to the left.

I'm stepping a trajectory forward from about (0.517, 0.329) with a small time step, checking the velocity components at each point as the path drifts up and to the left.

Now I'm checking the velocity at the next point along the path, where the drift is slowing as it moves toward the T3-type excursion.

Now I'm stepping the trajectory forward with small time increments, checking the velocity components at each point as it drifts toward the lower-left.

I'm stepping the trajectory forward in small increments, and at t=30 it lands near (0.3955, 0.3843), which is back on the return path but sitting a bit behind where the earlier T3-type excursion had reached at the same time.

I'm tabulating the trajectory for this starting point: at t=10 through t=30 it moves to about (0.439, 0.374), then (0.398, 0.391), then (0.396, 0.384), and the later times will come from the shifted T3 template.

I'm tabulating the remaining trajectory for this right-starting point: it settles around (0.43, 0.36) by t=40 through t=100, drifting back and forth along the return path. Then I'll note that a few other starting points in the same "R" family need similar treatment.

I'm now going through the remaining trajectories: the U-type points that start on the right share a common late tail, settling around A near 0.43 and B near 0.36 by t=40 through t=100. I'm drawing up a table of the fixed values for the D1 family over its first few time steps.

I'm tabulating the D1 family's decay values at each time step, with the state dropping steadily toward zero for B as it approaches the far-out times. For the points that are delayed before departing, I'm still holding them near the saddle around A≈0.53–0.56 and B≈0.27–0.28 until the shift kicks in.

I'm working out the starting trajectories for the points near the saddle, estimating how long each one lingers there before it departs. For the point near (0.4820, 0.2999), I'm assigning a large time shift so it sits in the approach phase for the first few time steps before it heads off.

Now I'm working through the remaining starting points near the saddle, setting the departure along the unstable manifold so those trajectories peel away from the trivial region.

Now I'm filling in the trajectory values for the first point in this family, starting just after the saddle at t=1 and sampling the decay curve at each step through t=100.

Now I'm writing out the trajectories for a few more starting points, each with its values at the sampled times, and noting one point that begins slightly below the lower-A fixed point.

I'm tracing the trajectory for the point starting near (0.4057, 0.4074), which sits at a lower A and moves up and to the left. Its early path closely tracks the T3 excursion shifted by about two time units, so I'm reading off its positions at t=10 through t=60 from the later section of that template.

I'm filling in the trajectory values for the i6 starting point, with its A and B coordinates at each sampled time, and the B series is cut off at t=100, so I'll carry on from there.

I'm sketching a trajectory for a starting point near (0.336, 0.3575), which begins well below the stable manifold and moves quickly down and to the right. I estimate its position at t=10 as roughly (0.475, 0.289), then I'm computing its later states by borrowing the shifted trivial-region template.

I'm settling on a time offset for this starting point so that it sits near the saddle for a while before it departs, then checking where it lands at t=10 through t=100.

Now I'm tabulating the trajectory for the point near (0.3555, 0.3816), which follows the C-family pattern with a time offset of about nine units, so I'm reading its states off the shifted template.

I'm tabulating the trajectory for the point near (0.4728, 0.3198), which is ahead of the C-family template by about fourteen units, so I'm reading its states off the shifted curve at each sampled time.

I'm working through the trajectory for the point starting near (0.527, 0.393), which looks like a T1-type path with a step size between T1 and T2. I'm weighting the two templates to estimate its early position at t=10.

Now I'm working out the trajectory values for the remaining sampled times, interpolating between the T1 and T2 templates with a weight of about 0.52 to account for the step size.

Now I'm blending the two templates for the right-starting trajectory, weighting the second one heavily and working out how the difference between them shrinks over the later time steps.

Now I'm checking the start of a run of trajectories, the one from (0.4774, 0.2934), which begins just below the saddle and should hold there briefly before it departs.

I'm checking the trajectory for the point near (0.4774, 0.2934), which lingers near the saddle before departing. I'm estimating its positions at t=10 through t=100 by shifting the D1 template, and the curve peels off steadily toward the trivial region.

I'm averaging the two trajectory estimates for this family, then tracing the next point, which starts at a higher A and follows a similar decay path.

Now I'm comparing this starting point's speed with the T2 trajectory, which looks nearly identical, so I'll treat it as T2 shifted a few time units earlier.

Now I'm checking whether this trajectory really follows the T2 orbit, since its velocity at the start nearly matches T2's. Shifting T2 back by about four time units gives positions close to the starting point, so I'll use that shifted curve to estimate its later states.

I'm working through the starting point near (0.3923, 0.3393), which sits below the trivial region and should approach slowly before it moves off. I'm setting a late departure for it, so its early positions stay close to where it starts.

I'm working out the trajectory for a point that starts near the saddle and departs slowly, so I'm estimating its positions at t=10 through t=100 by shifting the D1 template, with the early approach drawn out.

Now I'm sampling the trajectory for the point near (0.3902, 0.3908), using the T3 template shifted about seventeen units, and reading its positions forward from t=10 through t=50.

Now I'm working out the trajectory for the point near (0.3902, 0.3908) by shifting the T3 template, estimating its positions at t=90 and t=100 from the decaying curve.

I'm working through the remaining trajectory values for the next starting point, a row of numerical estimates built by shifting the T3 template, and I'm settling on the final positions near (0.429, 0.361) by t=100. Next I'm looking at the starting point near (0.3395, 0.3359), which sits well below the trivial region, so I'm estimating its early motion from the local reaction rates.

I'm tracing the trajectory for the point starting near (0.3395, 0.3359), estimating it from the local reaction rates and the D1 template shifted about six units, so its positions at t=10 through t=100 track the decay toward the trivial region.

I'm tracing the trajectory for the point near (0.3572, 0.4186), which rejoins the T3 return path partway through, so I'm reading its positions forward from about t=10 to t=100 off the shifted template.

I'm checking the trajectory near the end of the T3 return path, settling on positions around (0.429, 0.361) by t=100. Then I'm looking at the next starting point, (0.47, 0.428), and tabulating its values at each sampled time step.

I'm tracing the trajectory for the point near (0.3928, 0.4222), which sits up and to the left of the T3 path, so I'm treating it as a T2-type orbit shifted about five time units and estimating its positions forward from t=10.

I'm continuing the T2-shifted estimates, reading positions forward from t=10 through t=90 and starting to work out the t=100 value from the linear correction.

I'm estimating the saddle-hugging case for the point at (0.4836, 0.3038), which starts just a hair above the boundary. I'm sketching a slow approach toward the saddle and holding it there for a long stretch, since any leftover deviation grows only very gradually. I'll hedge on when it finally peels away, since my estimate of that offset is uncertain.

I'm settling the trajectory for the point near (0.4836, 0.3038) as a long linger near the saddle, with a slight drift back toward the spiral by t=100.

I'm estimating the trajectory for the point near (0.4395, 0.4058) by shifting the T2 orbit about 1.5 time units, and reading its positions forward from t=10 through t=80 off the shifted curve.

I'm sampling the trajectories for the remaining starting points, the ones near (0.3395, 0.3359) and (0.3572, 0.4186), and tracking where each one settles toward the spiral. Next I'm looking at the point near (0.4101, 0.3917), which sits in a small loop close to the boundary, so its motion is slow.

I'm continuing the trajectory for this point by shifting the j0i6 path and then the T3 template, estimating its positions at t=20 through t=80 as it decays along the return path.

Now I'm tabulating the next row, starting from (0.3690, 0.4102), by shifting the T3 template about thirteen units and reading positions from t=10 through t=100.

Now I'm working out the trajectory for the point near (0.3550, 0.3379), using the D1 template shifted about eight units. I'm reading its positions forward from t=10 through t=90, so it climbs toward the trivial region.

I'm working through the remaining trajectory estimates for the next few starting points, tracking how each one approaches the fixed point. For the point near (0.3348, 0.3967), I'm starting to check the local slopes of the reaction terms at low A.

Now I'm tabulating the trajectory for the point near (0.3561, 0.4327), shifting the T2 orbit about eleven units and reading its positions forward from t=10 through t=90.

Now I'm working through the next starting point, near (0.4820, 0.2999), which sits just under the saddle and seems to linger there before slowly departing toward the trivial region.

I'm continuing the j0i6-shifted estimates for this point, stepping back two time units and reading positions forward to t=100, with the late values running on the T3 return path.

I'm now tabulating the trajectory for the point near (0.4244, 0.2831), shifting the trivial-region template about eight units the other way and reading positions from t=10 through t=100. The starting A value sits further below the template than I'd like, so I'm noting that the eight-unit shift may be too aggressive.

Now I'm tabulating the next starting point, (0.3569, 0.3747), and working through its trajectory as it approaches the trivial region.

Now I'm working through the trajectory for the point near (0.4404, 0.3562), which sits close to the fixed point, so it barely moves and I'm reading off its slow drift over the sampled times.

I'm working out the remaining trajectory steps for the point near (0.4308, 0.3598), noting how the drift settles toward a slight downward shift across the later times. Next I'm starting on the next starting point near (0.5069, 0.4293), where the deviation is large enough that I'm weighting the early values more heavily.

I'm working through the next starting point, near (0.4431, 0.3644), which sits very close to the fixed point, so I'm estimating its small drift from the local linearization.

I'm checking the linearized values at this point near the fixed point, working out the first step of its drift to about (.4133, .3786) and comparing it against the earlier trajectories.

I'm working through the linearized offsets for this point near the fixed point, tracking the small drift in A and B at each sampled time from t=20 out to t=90.

I'm working through the trajectory numbers for this point, using the linearized offset to estimate where it sits at each time step, and the values start drifting toward the fixed point.

I'm tabulating the next stretch of the trajectory for the point near (0.4564, 0.3238), shifting the C template about ten units and reading its positions forward from t=10 through t=60.

Now I'm sketching the trajectory for the point near (0.3794, 0.3759), which sits between the return path and the C-family curve, so it moves more slowly at first.

I'm tabulating the next starting points in this row, estimating each one's positions through the later times, and working through the T3-shifted trajectory for the point near (0.3851, 0.4037).

I'm working through the j5 row now, starting with the point near (0.5048, 0.3349) and tracing its path by shifting the j0i6 trajectory forward about one and a half time units.

I'm tabulating the trajectory for the point near (0.3717, 0.4118), shifting the T3 template about twelve units and reading its positions forward through the later times.

I'm shifting the j0i6 path again, now estimating this point's positions from t=10 through t=50 as it moves back toward the trivial region.

Now I'm computing the next starting point, near (0.4756, 0.4140), where the linear offset is large enough that I'm weighting its early values more heavily.

I'm working through a nearby starting point, (0.4033, 0.4169), where the reaction terms are slightly stronger, so I'm estimating its path by shifting the T2 orbit about four and a half units and reading positions forward from t=10.

Now I'm tracing the trajectory for the point near (0.4568, 0.2863), which sits well off the fixed point, so it moves quickly at first, then levels out near the trivial region as the later times approach.

I'm tracing the point near (0.4799, 0.3583) by comparing it against the T3 orbit, stepping back about four time units, since its B value sits a bit lower than the T3 start and so the path should be a smaller loop.

I'm comparing the T3 return path against the j0i6 trajectory for this point, which passes A≈0.48 around t≈4.4, so I'm estimating its positions from that shifted path and averaging the two.

I'm averaging two estimates for this point, the shifted T3 path and the j0i6 path, and tabulating the combined positions from t=40 through t=90 as it settles near A≈0.44, B≈0.355.

I'm working through the j6 row now, starting with the point near (0.3773, 0.3732), which sits on the C-family curve with a small slope, so I'm estimating its drift from the local linearization.

I'm going through the trajectory for the point near (0.4235, 0.3833) and the one at (0.4568, 0.2863), which moves quickly at first before settling near the trivial region. Next I'm checking the starting point near (0.3733, 0.3172), where the reaction terms push it fast toward the trivial region.

Now I'm tracing the trajectories for the next starting points in this row, the ones that drop quickly toward the trivial region, and then working on the point near (0.3552, 0.3608), which sits close to the C-family curve so its path should linger before drifting off.

Now I'm computing the next row of the grid, the i3 point near (0.4695, 0.4300), which is far enough from the fixed point that its early values move quickly before settling.

I'm working through the j5 row's trivial-region starting points, tracing each one forward with the D1 trajectory shifted by the right offset, and then turning to the next point near (0.4752, 0.3488), where the reaction terms are large enough to need their own linearization.

I'm working through the trajectory for the point near (0.4752, 0.3488), using the j0i6 path shifted a few time units to account for its slightly smaller orbit, and tracing its positions forward to about t=40.

I'm working out the trajectory for the point near (0.5020, 0.3514), estimating its local reaction terms and checking them against the nearby T2 orbit.

I'm estimating the trajectory for the point near (0.5020, 0.3514) by shifting the T3 orbit back about seven time units, and starting to read its positions forward from t=10.

I'm working through the j7 row now, starting with the point near (0.3513, 0.3776), which sits on the C-family curve like the template, so I'm estimating its positions with the C trajectory shifted by half a time unit.

I'm estimating the next point's trajectory by shifting the T2 orbit back about one and a half time units, and tabulating its positions forward from t=10 onward.

I'm working through the next point in this row, starting at (0.4457, 0.3196), which sits near the saddle, so I'm estimating it to linger before drifting slowly toward the trivial region over the later times.

I'm checking the third starting point near (0.4189, 0.4351), where the higher B value and the big step size should make its first moves larger than the earlier T2-based estimates.

I'm sketching the next points on this orbit, roughly estimating where it sits at each time from t=10 to t=70.

Now I'm tracing the point near (0.3601, 0.4368), which sits slightly above the others at low A, so I'm estimating its path by shifting the T2 orbit forward about nine time units and reading positions from t=10 onward.

I'm working through the trajectory for the point near (0.5069, 0.4101), which has a larger step than the earlier ones, so I'm estimating it from the T2 orbit shifted forward.

Now I'm working through the remaining points in this row, estimating the C-family trajectory for the point near (0.4574, 0.3263) by shifting the C orbit forward and reading its positions across the later times.

I'm estimating the trajectory for the point near (0.4297, 0.3819) by shifting the j0i6 orbit forward about twelve time units and reading its positions from t=10 onward.

I'm filling in the j0i6-based trajectory for this point, reading positions from t=20 through t=100 off the T3 orbit, and checking an earlier estimate of the j0i6 path at t=21.5.

Now I'm tabulating the trajectories for the remaining grid points, filling out the per-time-step values for each row before I compile the full table.

Now I'm compiling the per-time-step values for rows i1 through i3 of this grid row, which are mostly tabulated numbers that I'm lining up against the earlier estimates.

Now I'm tabulating the remaining rows of the grid, filling in the A and B values for the i4 through i6 points at each time step.

Now I'm tabulating the j1 row of the grid, filling in the A and B values for each of the eight points at each time step.

Now I'm filling in the j1 row's remaining points, tabulating the A and B values across the later time steps for each one.

Now I'm filling in the j1 row's last few points, tabulating the A and B values for the i5 through i7 trajectories across the time steps.

Now I'm filling in the j2 row's starting values, tabulating the A and B values for each of its points at each time step.

Now I'm filling in the j2 row's remaining rows, tabulating the A and B values for the i3 through i5 points at each time step.

Now I'm filling in the j3 row's first point, tabulating its A and B values across the time steps from t=10 onward.

Now I'm tabulating the A and B values for the remaining i1 through i3 points of the j3 row, which are just numbers to line up.

Now I'm filling in the j3 row's remaining points, tabulating the A and B values for the i4 through i6 trajectories across the later time steps.

Now I'm filling in the j4 row, reading off the A and B values for the i0 and i1 points across the time steps.

Now I'm filling in the j4 row's remaining points, tabulating the A and B values for i2 through i4 across the time steps.

Now I'm tabulating the last stretch of the j4 row and starting the j5 row, beginning with the first value of its i0 point.

Now I'm tabulating the last couple of rows of the j5 grid, filling in the A and B values for the i0 through i2 points across the time steps.

Now I'm filling in the last rows of the j5 grid, with i3 and i4 tracking the A and B values across the time steps, and starting the i5 point, which has a much larger first-step move than its neighbors.

Now I'm tabulating the last rows of the j5 and j6 grids, with i6 and i7 tracking the A and B values across the time steps, and starting the j6 row's first point.

Now I'm filling in the j6 row's later grid points, reading off the A and B values for each one across the time steps.

Now I'm filling in the j6 row's last few points, tabulating the A and B values for i5 through i7 across the time steps.

Now I'm tabulating the j7 row's values for the i0 through i3 points, filling in the A and B numbers at each time step.

Now I'm filling in the remaining j6 and j7 values, which are mostly numbers lining up across the time steps.

Now I'm writing out the final per-time values for the last few grid points of the j6 and j7 rows, which are just numbers to lay out.

