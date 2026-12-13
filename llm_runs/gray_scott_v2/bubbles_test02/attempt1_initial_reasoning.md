I'm working through the dynamics: the feed rate is high, and diffusion is so small over this time that each sample point behaves roughly like a local ODE. I'm about to write out that local ODE for A.

I'm checking the stability of the nontrivial fixed point at A≈0.430, B≈0.360 by computing the Jacobian there. The trace comes out negative and the determinant positive, with the discriminant negative, so it's a stable spiral.

I'm checking which starting points lead to the upper steady state: the saddle sits at about (0.570, 0.272), and starting near A≈1 the B population only grows if it is above roughly 0.155. Points with high B, like (0.975, 0.575), go to the spiral, while low-B points decay to the trivial state. I still have to account for diffusion and the fine spatial structure of the random initial condition.

I'm recalling which Gray-Scott parameter set f=0.098, k=0.057 corresponds to: the "bubbles" pattern from the Well. Over the short horizon of t=100 the spatial structure should matter less, though the initial randomness still has to be considered.

I'm working out the front speed from the diffusion and growth rate, which gives about 0.1 over the time span, so it's modest. Next I'm planning to classify each sample point as either decaying toward the trivial state or heading to the upper focus, accepting that the local approximation ignores the fine spatial structure.

I'm checking the threshold for the upper state: at A=1 the B growth needs B above about 0.155, but A gets used up as B grows. The saddle sits at roughly (0.57, 0.27), and its stable manifold is what separates the two outcomes.

I'm testing whether B=0.2 is enough to escape, stepping the system forward by hand in steps of 2. B rises slowly at first while A drops, and by the third step A is around 0.78 with B near 0.26.

Stepping the system forward in steps of 2, B keeps climbing while A falls. By the fourth step A is near 0.66 with B around 0.31, and I'm continuing the hand integration to see where it heads.

I'm stepping the system forward in steps of 2, with B still climbing while A falls. At this point A is near 0.36 and B near 0.48, and I'm continuing the hand integration to see where the trajectory heads.

Stepping the hand integration forward in steps of 2, I'm tracking A and B together, with B leveling off near 0.5 while A keeps falling.

I'm continuing the hand integration, tracking A and B over the next few steps. B is drifting down from its peak while A creeps back up.

I'm continuing the hand integration, now at about A=0.38 and B=0.38 around t=42, with B still falling. The next step will take the two values forward together.

I'm stepping the hand integration forward in steps of 2 again, with B still easing down from its peak while A creeps back up. At t=44 I have A near 0.39 and B near 0.37, and I'm carrying the two values forward together toward t=50.

I'm continuing the hand integration of the ODE with steps of 2, tracking A and B together. B is still easing down from its peak near 0.5 while A creeps back up, now at about A=0.45 and B=0.34 around t=58.

I'm continuing the hand integration, now with A near 0.46 and B near 0.336 around t=66, with both values settling toward the focus.

I'm carrying the hand integration on to t=70, where A is about 0.46 and B about 0.34. The deviation from the focus is shrinking slowly, so I'm estimating the values at t=80, 90 and 100 to see where the trajectory settles.

I'm wondering whether the upper state is actually the uniform attractor or whether it breaks into bubble-like structure, and I'm testing the threshold near B≈0.17 at A=1 to see if it escapes.

I'm checking whether B=0.17 at A=1 is enough to escape, and the hand steps show A dropping quickly while B creeps up only slightly, with the growth term nearly cancelling out by the third step.

I'm testing B=0.19 at A=1 to see whether it escapes, and the first few hand steps show B climbing steadily while A drops. The growth is clearly positive by the third step, so the threshold appears to sit a little under 0.19, near 0.18.

Now I'm sorting the grid points by their values: the corner at (1, 0.001) is just decaying toward the empty state, while the point at (0.975, 0.575) sits well above the threshold and heads for the upper focus.

I'm sorting the remaining grid points by their values: the large-B point near (0.975, 0.575) will grow quickly while A gets used up, and the rest of the points with tiny B look like they're simply decaying back toward the empty state.

I'm estimating how B decays with a rate near 0.155, and adjusting for the A·B term, which slows the decay when B is moderately large. Then I'll work out the exponential factors for the A and B values at each grid point, noting that the cases with B between 0.1 and 0.17 need separate handling.

I'm listing which grid points have B above roughly 0.15, since those are the ones likely to escape to the upper state. The clear cases are the points near (0.975, 0.575), (1.0, 0.699), and (0.999, 0.321), with several others close to the threshold that still need a closer look.

I'm checking the remaining grid points against the rough threshold, and the ones with B around 0.2 or higher at A near 1 look like they'll escape toward the upper state. The points with low A and moderate B, such as (0.738, 0.209), look borderline and probably decay.

I'm looking at a point with low A and low B, around (0.62, 0.06), and expect it to decay. Its low B suggests it sits near the edge of a blob. I'm considering whether diffusion over this time could spread the upper state that far, and it seems unlikely given the short length scales involved.

I'm working out the trajectory for the high-B point at (0.975, 0.575), taking half-unit steps because A drops quickly at first. After the first half step A is down to about 0.63 while B has risen to about 0.69.

I'm tracing the large-B corner point forward in half-unit steps, where A falls fast and B first climbs and then starts to level off near 1.19. By t=3, A has dropped to about 0.08 while B is still around 1.19, so the point is clearly heading toward the upper state.

I'm reducing the dynamics to a quasi-steady relation for A, so that A is set by B, and then I'm writing the equation for B alone. At B near 1.15 the growth and decay terms nearly cancel, and the net rate comes out to about -0.087, so I'm moving on to integrate dB/dt along that curve.

I'm tabulating the reduced equation for B at several values: around B=1.0 the net rate is about -0.066, and it shrinks to about -0.039 at 0.8, -0.016 at 0.6, and nearly zero by 0.4, though the quasi-steady approximation for A starts to break down near the end.

I'm working out the time each stretch takes as B falls from about 1.15 toward 0.4, adding up roughly 5.5, 9.3, 16.7, and 25.4 along the way, with the approach to the focus near t=35 looking slow and monotone under the quasi-steady approximation. Real dynamics should spiral in a bit differently, and I'm also noting that the earlier trajectory from B=0.2 peaked near 0.50 around t=24 before settling.

I'm estimating the trajectory for this upper-state point at t=10, 20, and 30, using a quasi-steady value for A and nudging it slightly lower to account for lag. Those estimates put B near 0.78, 0.56, and 0.47 at those times, and I'm about to compute B at t=40.

I'm estimating the trajectory for this upper-state point at later times, around t=50 where B should be near 0.40, and then I'm comparing it with the earlier trajectory from B=0.2, which peaked near 0.50 at t≈24 and then drifted down to about 0.34 by t≈60.

I'm tracing the upper-state point forward with the same shape as the reference trajectory, so B peaks near 0.5 around t≈25 and then drifts down toward the focus. Matching that curve, I get B near 0.47 at t=30, 0.40 at t=40, and about 0.34 by t=60, with A settling around 0.45.

I'm tabulating the trajectory from the reference point, listing A and B at each time from t=0 to t=100, and noting that the approach settles near A≈0.45, B≈0.35 with a slight overshoot.

I'm checking the trajectory numbers against the reference curve: the sign of the oscillation is right, and the late-time deviations decay as expected. The Euler step at dt=2 is coarse, but it should be accurate enough for these estimates. Next I'm turning to the other starting points, where the time to reach the peak depends on how large the initial B is.

I'm going to estimate the trajectories for the other starting points by matching each one to the reference curve: the trajectories that start near A≈1 all seem to rise to a peak and then fall onto the same slow path. The case at B≈0.575 lines up with the reference peak near t≈24, so the remaining starting points should mainly differ by a time offset.

I'm stepping the B₀=0.32 starting point forward with dt=1, where A drops from 1 to about 0.9 and B rises to about 0.37 in the first step. The second step pushes A down to about 0.78 and B up to about 0.44, so this case climbs faster than the B₀=0.2 trajectory did.

Now I'm stepping the trajectory forward from t=3 with a coarser step, tracking how A falls and B climbs until the point passes the middle of its rise.

Now I'm stepping the B₀=0.32 trajectory forward with the coarser step, where A falls toward zero and B climbs to about 0.82 before turning back down. Around t=8 to t=9, A levels off near 0.13 while B starts to drop slowly, and by t=10 I have A at about 0.14 and B around 0.72, so the next step is to continue the descent from there.

I'm estimating how long the descent from B≈0.72 to 0.6 and then to 0.5 takes, which puts this trajectory roughly 2 time units ahead of the earlier U1 estimate. Comparing against the reference curve, it reaches B≈0.46 around t≈30, which lines up with the U1 prediction, so the offset between them is small.

I'm comparing the offsets for the other starting points against the reference curve, with the B₀≈0.32 case running about two units ahead and the B₀≈0.57–0.70 cases matching it closely. The B₀≈0.2 trajectory is the slow outlier, so I still need to work out each case's value at t=10.

I'm estimating where the trajectory starting from B≈0.699 with A=1 will go: the initial push should send B up to a peak near 1.3, so it descends roughly one time unit behind the U1 case.

I'm comparing the trajectories at t=10, 20, and 30 for the case starting near B≈0.32, where B sits around 0.72 at t=10 and the curve tracks the reference about two time units ahead.

I'm estimating the trajectories for the remaining starting points at t=10, 20, and 30, with the B₀≈0.37 case reaching about B≈0.76 at t=10 and the B₀≈0.27 case expected to climb more slowly.

Now I'm stepping the B₀≈0.27 case forward with a coarse step, tracking how A falls and B climbs, and A has dropped to about 0.59 with B near 0.49 by t=5.

I'm stepping the B₀≈0.27 trajectory forward with dt=1, where A falls and B climbs steadily, and by t=9 A is about 0.24 with B near 0.70.

Now I'm stepping the B₀≈0.27 case through t=11 to t=13, where A settles near 0.175 and B drifts down to about 0.645. Then I'll estimate the remaining drop toward 0.6 around t=15.

I'm tallying the trajectory values at t=20 and t=30, then the upper-state points at t=40 through t=100 all appear to settle onto roughly the same slow path near A≈0.45, B≈0.35.

I'm estimating the trajectory for the borderline starting point at B≈0.196, which should run about three time units behind the reference curve since it sits just under the threshold. Matching it to the reference, it's around (0.77, 0.27) at t=10, (0.44, 0.44) at t=20, and (0.29, 0.49) at t=30, then drifting toward the slow path by t=50 and t=60.

I'm estimating the trajectories for the borderline starting points against the reference curve, with the B₀≈0.19 cases running several time units behind it. Matching each to the reference, I get values at t=10, 20, and 30, then the slow approach toward A≈0.46, B≈0.34 by t=60 to t=100.

Next I'm stepping the B≈0.175 starting point forward with dt=1, where A falls slowly from 1 to about 0.89 while B creeps up only slightly toward 0.187.

Now I'm stepping the B≈0.175 trajectory forward with dt=1, where A keeps falling and B creeps up only slightly, with A at about 0.82 and B near 0.194.

I'm checking whether the B≈0.175 trajectory settles back toward the trivial state, which it seems to do slowly, with B drifting down. The threshold looks to sit a little above 0.175, possibly near 0.18, and points close to the saddle linger before they decay.

I'm checking whether the borderline point at B≈0.19 still lies near the threshold, since Euler's coarse steps could bias where the trajectory turns. The neighboring points form a cluster, so I'm wondering whether they will all go the same way, with the upper state likely winning in this regime. For the B≈0.173 case, I'm working out how long it lingers near B≈0.19 before it decays.

I'm tracing the B₀≈0.175 trajectory past t=10, where A is still falling slowly and B is hovering near 0.19 before it starts to drop, so I'll estimate its values at t=20, t=30, and t=40 as it decays.

I'm working out the trajectories for the borderline points near the threshold, estimating where the one starting at B≈0.173 settles toward the trivial state after it lingers near B≈0.19, with values at t=10 through t=100.

I'm estimating the trajectory for the borderline point at B≈0.196, guessing it sits near A≈0.71, B≈0.19 at t=10 and then drifts toward A≈0.80, B≈0.10 by t=30.

I'm tracing the borderline point at A≈0.87, B≈0.21, which sits above the reference curve and is moving toward the upper state.

I'm working out the trajectory for the borderline point at A≈0.99, B≈0.24, which sits just above the threshold and should run faster than the others nearby. I'll estimate its values at t=10 through t=100 by matching it against the reference curve, a couple of time units ahead of where the B≈0.2 case lands.

I'm offsetting the trajectory starting near A≈0.99, B≈0.24 by about five time units ahead of the reference curve, since it's further along than the reference at t≈4. I'm reading off the values at t=10 through t=100, which approach the slow path near A≈0.45, B≈0.35.

I'm estimating the trajectory for the starting point at A≈0.99, B≈0.24 with a quick step to see how fast it rises and how much A drops at the first step.

Now I'm stepping the B≈0.27 trajectory forward again with dt=1, where A keeps falling and B rises, with A dropping to about 0.88 and B near 0.28 by t=2.

I'm continuing the step-by-step Euler iteration on the B≈0.2378 trajectory, where A falls and B climbs, with A dropping to about 0.43 and B near 0.53 by t=9.

Still running the Euler steps on the B≈0.2378 trajectory, where A keeps falling and B keeps climbing toward its peak.

I'm tabulating the B≈0.2378 trajectory's tail: by t=16 A has levelled near 0.21 and B is drifting down past 0.59, and I'm estimating it reaches about 0.545 at t=20 and roughly 0.465 at t=30.

Working out the decay cases now: for the B≈0.17 trajectory, I'm getting it to sit near (0.745, 0.175) at t=20 and then fall off toward the trivial state.

I'm approximating how B decays for the low starting values, treating A as roughly 1 - (1-A₀)e^(-0.098t) and noting that B's own consumption matters more when B is around 0.1. The rate of B starts near -0.055 and speeds up toward -0.155 as B falls, so I'm setting up dB/dt as a linear-type equation to solve.

I'm solving for the decay of the low-B trajectories by inverting B, so u = 1/B becomes linear. With B₀ = 0.1, the solution gives B at about 0.043 by t=10, 0.012 by t=20, and roughly 0.0027 by t=30, then it falls off quickly toward zero.

Now I'm working through the decay for the low-B starting points, using u = 1/B so the equation becomes linear, and I'm going row by row through the A and B values for each case.

I'm tabulating the trajectories for the next set of starting points, estimating A and B at t=10 through t=100 and checking each against the decay behavior I've already worked out.

I'm running the decay approximation for the low-B starting points, with u = 1/B making the equation linear. For the B₀≈0.052 case at A≈1, B drops to about 0.015 by t=10, 0.003 by t=20, and roughly 0.0007 by t=30, nearly vanishing after that.

I'm working out the decay for the low-B starting points with the approximation for A, and I'm carrying B through the steps at t=10 through t=40 for the remaining cases.

I'm estimating the low-B trajectory with an approximation for A: it starts near 0.71 at t=10 and climbs toward 1 as the decay progresses. Using u = 1/B with a rough average for A, I get B at about 0.034 by t=10, 0.008 by t=20, and roughly 0.002 by t=30, so I'm continuing that decay estimate out to t=40.

Now I'm tabulating the per-row values for the next set of starting points, estimating A and B at t=10 through t=100 and checking how the decay behaves for each.

I'm working through the low-B trajectories with u = 1/B, and for the B≈0.34 case I'm estimating A and B at t=10 through t=40 as it decays toward zero.

I'm stepping through the remaining starting points, approximating A as a decaying exponential toward 1 and using the reciprocal of B to solve for its decay. For the next case I'm getting B near 0.0001 by t=20, and for the one after that B drops to about 0.0228 at t=10 and 0.0012 by t=30.

I'm checking how much the B² term drags A down early on, since the dip is small but it sets up the integral I need at t=10.

I'm estimating how the B² term pulls A down slightly in the early steps, with the dip around 0.01 at t=10 and A recovering toward 1 by t=50.

Now I'm checking the remaining starting point's early dip in A, with B² pulling it down a bit before it recovers.

I'm working out the decay for the low-B starting point at A≈0.995, B≈0.048, using the same reciprocal substitution with the small early dip in A from the B² term. I'm estimating that B falls to about 0.013 by t=10 while A recovers to roughly 0.993 there, and I'm carrying the tail forward from t=20 on.

I'm now tabulating the second row of starting points, beginning with the case at A=1, B≈0.087, where B decays toward zero and I'm estimating its values at t=10 through t=50.

Now I'm finishing the estimate of how much the B² term pulls A down for the B≈0.087 case, roughly a 0.02 dip by t=10 that the integral is still settling.

Now I'm working through the decay for the i1 starting point, with u = 1/B again, and estimating B at t=10 and t=20 before it drops toward zero.

Checking the decay for the i2 starting point now, estimating A at t=10 through t=100 as it recovers toward 1, and setting up B from its initial value.

Now I'm checking the starting point at A≈0.4165, B≈0.0439, where A is low so B decays faster, and I'm estimating B to be about 0.011 by t=10, 0.002 by t=20, and nearly gone by t=40. For the case at A≈0.9992, B≈0.0036, I'm treating A as essentially 1 and letting B fall to almost zero. The slow-decay case starting at A=1, B≈0.173 is next, where B drops gradually from about 0.185 at t=10 toward small values by t=70.

I'm filling in the trajectories for the remaining starting points, row j2, checking how the decay and the recovery of A compare across the cases.

Now I'm filling in the j3 row, which has the A and B values for each starting point, with A sitting near 1 and B ranging from about 0.07 up to 0.19.

Now I'm tabulating the j3 row, working through the i0 case with A near 0.99 and B near 0.084, using the reciprocal substitution to estimate B at t=10 through t=50.

Now I'm tabulating the j3 row's remaining entries, estimating A and B at each time point for the next starting point, where A sits near 0.995 and B is small and decaying.

I'm working out the A values at t=40 through t=50 for this starting point, which recover close to 1 as the B² drag fades, and I'm checking the B values too.

I'm filling in the remaining rows of the table, working through the starting points from i4 to i6, where B is already tiny and close to zero, so those rows are nearly settled.

Now I'm filling in the j4 row's first entry, starting from A≈0.994 and B≈0.025, and estimating A to be about 0.9965 by t=10.

I'm working out the low-B trajectory for the next starting point, estimating B to fall to about 0.006 by t=10 and nearly vanish by t=30. For the case at A≈0.951, B≈0.049, the B² drag pulls A down to about 0.977 at t=10 before it recovers toward 1 by t=40.

Now I'm filling in the remaining A and B values for the i3 and i4 starting points in row j4, where A stays close to 1 and B decays quickly toward zero.

I'm checking the low-B starting point with A=1 and B≈0.142, where the early decay is slow because the drag on B is weak. Since A starts dropping as B² gets consumed, I'm stepping forward in short intervals of 2 and tracking how A and B change together, beginning with A falling to about 0.96 by t=2.

I'm stepping the A and B equations forward in steps of 2 for the slow-decay case, and A drops to about 0.90 by t=8 as the B² term eats into it. I'm checking that A then starts to recover toward 0.897 at t=10, with B around 0.10 there.

I'm stepping the A and B equations forward in steps of 2 for the slow-decay case, and stepping by 2 at each point the drag lets A recover a little after its early dip. I'm carrying the B values down from about 0.10 and checking A as it rises toward 0.92 by t=18.

Now I'm working out the A values for the i6 starting point, where A is essentially 1 and B is small, so the early drop in A from the B² term is tiny and A sits near 0.999 by t=10.

Now I'm stepping the A and B values forward in steps of 2 for the i7 case, starting from A≈0.769 and B≈0.139, where A is still recovering and B is slowly falling. By t=4 A has climbed to about 0.80 and B is down to roughly 0.111.

Now I'm projecting the A and B values forward from t=10, where B is about 0.068 and A is near 0.86, to see how far B drops over the next several time steps.

Now I'm checking the A and B values for the j5 row, starting with the first case where A is about 0.977 and B is small, and estimating A to settle near 0.99 by t=10 and approach 1 by t=50.

Now I'm tabulating the remaining i1 and i2 entries for row j5, estimating B and A as they settle toward their fixed values.

Now I'm tabulating the i3 and i5 rows, tracking how A and B move across the time points, with B falling as A slowly recovers.

I'm stepping the A and B equations forward in steps of 2 for the i6 case, starting from A≈0.974 and B≈0.127, and A dips to about 0.93 by t=4 as the B² term eats into it while B falls toward 0.11.

Now I'm working out the A values at t=20 for this case, where the early dip in A from the B² term is still pulling it below 1.

I'm tabulating the i7 case for this row, estimating B to fall to about 0.016 by t=10 and nearly vanish by t=40, while A recovers from just under 0.99 toward 1.

Now I'm filling in the j6 row, starting with the i0 case where A is about 0.97 and B is small, so A recovers toward 1 by t=60 while B nearly vanishes. For the i1 starting point, A is about 0.50 with B at zero, and it climbs steadily toward 1 over the time points I'm listing.

Now I'm checking the remaining entries for the i4 starting point, tracking how A climbs back toward 1 while B falls toward zero, and I'm working through the early steps where the B drag is still pulling A down.

Now I'm filling in the j6 row's i4 trajectory, checking the A and B values at t=30 through t=60 as A climbs back toward 1 while B drains away.

Next I'm revising the j2 i4 decay trajectory from (1, 0.1728), starting with the t10 and t20 points, and checking how B' and A' move through t20 to t35 before settling near (0.89, ·) at t35.

I'm checking the j6 i4 starting point next, where A sits near 0.738 and B near 0.209, and the early step shows A barely drifting while B holds steady before the drag pulls it down.

Now I'm stepping the A and B values forward in steps of 2 for the j6 i4 case, where A is about 0.709 and B near 0.194 at t=10, checking how the drag on B starts to pull A down further by t=20.

Now I'm finishing the j2 i4 trajectory, with B dropping from about 0.19 at t=10 to near zero by t=90 while A climbs back toward 1. Then I'm filling in the i5 case, where A sits around 0.998 by t=10 and B has already nearly vanished.

Now I'm filling in the j7 row, starting with the A values, where the early drop from the B² term is small and A climbs back toward 1 over the time points.

Now I'm tabulating the i1 and i2 entries for row j7, estimating how B falls from about 0.06 and how A settles back toward 1.

Now I'm going through the i3 row, where A climbs from about 0.62 toward 1 and B is small, so I'm estimating the values at each time step.

Checking the i4 starting point at A≈0.872, B≈0.210 against the earlier reference values, I'm guessing this trajectory drops faster at first, with B jumping to about 0.29 by t=10 and A falling to about 0.72. That seems slower than the neighboring case, so I'm going to sanity-check the early steps before trusting these numbers.

I'm stepping the A and B equations forward in steps of 2 from the starting point at A≈0.872, B≈0.210, checking how fast B grows and A falls at each step.

Now I'm stepping the A and B values forward in steps of 2 from the starting point, tracking how B grows and A falls at each step. By about t=12, A has dropped to roughly 0.64 while B has climbed to about 0.28, so I'm moving on to the next step.

I'm tracing the trajectory forward from t=16 to t=20, where A is falling and B is rising slowly. Both changes are small at each step, which suggests the path is lingering near the unstable manifold of the saddle.

I'm tracing the trajectory forward from t=22 to t=26, where A keeps falling and B keeps rising, so it's still drifting toward the focus near (0.43, 0.36). Each step changes only slightly, so I'm working through those increments one at a time.

Now I'm tracing the trajectory near t=28 to t=34, where A keeps falling and B keeps rising toward the focus, with each step changing only slightly.

I'm stepping the trajectory forward from t=36 to t=42, where A and B barely move and the numbers flip sign, so it's hovering around the focus.

I'm continuing the step-by-step integration of the A and B equations, with B still falling and A starting to rise again toward the focus.

I'm continuing the step-by-step integration toward the focus, checking how A keeps climbing and B keeps draining as the trajectory settles in.

I'm checking the trajectory from the focus region, where A creeps up to about 0.43 and B drifts down to about 0.355 by t=70, with only small changes from there. A rough Euler step at dt=2 seems to keep the numbers settling rather than overshooting, so I'm treating the path as approaching the focus directly.

I'm checking whether the trajectory starting near (1, 0.1917) follows the same path as the one I just traced, since the reference curve from (1, 0.2) sits higher at A≈0.72 with B≈0.25 versus 0.285 there.

I'm weighing whether the starting point at (1, 0.1964) follows the same quick path as the near-threshold case I just traced, or the steadier rise of the (1, 0.2) reference. Its initial B growth sits between those two, so it's not obvious which one it matches.

I'm settling on how to treat the two near-threshold starting points, (1, 0.1964) and (1, 0.1917). The 0.1964 case looks close to the 0.2 reference, just a little slower, so I'll keep the same offset there. For 0.1917 it sits between the decaying and reference paths, so I'm tracing it roughly as a blend, laying out its values at each tenth time step up to t=100.

Now I'm filling in the grid values for the rest of the rows, starting with the j0 row, where most entries settle quickly to 1.

Now I'm filling in the grid values for the j1 row, starting with the i1 entries, where A climbs back toward 1 and B shrinks to almost nothing.

Now I'm filling in the j1 row's i4 through i7 entries, where A climbs back toward 1 and B drops to nearly zero.

Now I'm filling in the j2 row, working through the A and B values for each entry, with most of the i0 and i1 points settling toward 1 and 0.

Now I'm filling in the j3 row, where the A values climb toward 1 and B stays near zero for most of the time points.

Now I'm filling in the j3 row's i1 through i4 entries, where A moves through the middle values and B drops toward zero.

Still filling in the j4 row's numbers, with the A and B values for each entry...

Now I'm filling in the j5 row's grid values, with A climbing toward 1 and B shrinking toward zero at each time point.

Now I'm filling in the j5 row's i6 entries, where A falls back toward the middle values while B climbs.

Now I'm filling in the grid values for the j6 row, where A falls back toward the middle values and B stays near zero.

Now I'm filling in the j7 row's i2 entries, where A slides from about 0.2 up to 0.46 while B drops off toward zero.

Now I'm filling in the j7 row's remaining entries, where A drops from about 0.45 to 0.26 and B climbs, then the i3 and i4 points move through their middle values.

Now I'm writing out the A and B values for each grid point at every time step, as a table of the rows.

Now I'm writing out the A values for the j5 through j7 rows at t=10, where several entries drop toward the middle range while others stay near 1.

Now I'm going through the B values for each row of the grid at the later time steps, where most entries fall toward zero.

Filling in the grid's t=20 values now, working through each row of A for the trajectories.

Now I'm filling in the A and B values for the j4 through j7 rows at t=20, where most of the A entries settle near 1 or drop toward the middle range.

Now I'm filling in the B values for the j1 through j5 rows at t=20, where most entries drop toward zero while a few stay mid-range.

Still filling in the grid's t=30 values, listing A and B for each row as the trajectories near the focus.

Now I'm filling in the A and B values for the j4 through j7 rows at t=30, where most entries settle near 1 while the j5 and j7 entries hover around 0.3.

Now I'm filling in the remaining B values for the j2 through j6 rows at t=30, where most entries fall toward zero while a few stay near 0.45.

I'm filling in the j7 row's last entries and the t=40 values for the j0 through j4 rows, where most A entries settle near 1 or drop toward the middle range.

Still filling in the grid's t=40 values for the j5 through j7 rows and the remaining B entries.

Now I'm filling in the final B values for the j2 through j7 rows at t=40, where most entries fall toward zero while a few stay near 0.4.

Now I'm filling in the remaining A values for the j4 row at t=50, where most entries sit near 1.

Still filling in the j5 through j7 rows' A and B values for t=50...

Still filling in the B values for the j3 through j7 rows at t=50, where most entries sit near zero while a few stay around 0.35.

Now I'm filling in the t=60 values for the j0 through j5 rows, where most A entries sit near 1 and a few stay around 0.45.

Now I'm finishing the j6 and j7 rows' A and B values at t=60, where most entries sit near 1 and the j7 points hover around 0.45.

Now I'm filling in the t=70 values for the j0 row and the remaining entries in the grid.

Still filling in the j5 through j7 rows' A values at t=70...

Now I'm writing the j6 and j7 rows of the A values at t=70, and then the B values for each row, with most of the B entries sitting at zero and a few near 0.34.

Still filling in the t=80 values, with A near 1 for most entries and B dropping toward zero.

Now I'm filling in the t=90 values for the j0 through j3 rows, where most A entries sit near 1 and a few stay around 0.46.

Now I'm filling in the t=100 values, with A at 1 for most grid points and a handful of entries near 0.45 to 0.46, while B sits at a few points around 0.34 to 0.35.

Now I'm writing out the final A and B values for the remaining rows at t=100, where most A entries sit at 1 and B entries hover around 0.35.



