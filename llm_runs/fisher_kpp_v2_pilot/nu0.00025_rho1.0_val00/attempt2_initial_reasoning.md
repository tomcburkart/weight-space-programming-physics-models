I'm estimating the answer by reasoning rather than running a full simulation. The diffusion length over t=1 with nu=0.00025 comes to about 0.022, roughly three grid points. For the reaction part I'm using the logistic solution u(t), and for the front speed I'm checking the Fisher estimate 2*sqrt(nu*rho).

Now I'm working through the diffusion term: with dx² ≈ 6.1e-5 and nu = 0.00025, the coefficient nu/dx² is about 4.1, so the change per unit time is roughly 4.1 times the second difference. At the peak that curvature is notable, so diffusion still matters even where the logistic reaction dominates.

I'm settling on a smoothed-field approximation: diffusion spreads the profile with a sigma of roughly 2.9 grid points, and then the logistic map is applied to that result. Doing this exactly would take about 1,280 values, so I'm keeping it to a rough manual estimate.

I'm now locating the bumps along the grid: a tail near the wrap-around at the top indices, a small bump around 11–23, a large one around 45–63, and a smaller one around 76–92. The zero gaps between them are short enough that diffusion should fill them fairly quickly, so I'm going to approximate the smoothed field from here rather than computing every point.

I'm weighing whether to apply the logistic map to a smoothed field or to diffuse after reacting. For small values the linearized solution is exp(t) times the Gaussian-smoothed profile, so the order of operations matters, and the true answer lies somewhere between the two choices.

I'm approximating the solution by smoothing the initial profile with a Gaussian whose variance grows with time, then applying the logistic map. That is far too much manual work for all ten time levels, so I'm planning to keep it to the zero regions far from any support and use the tails of the Gaussian to estimate the rest.

I'm considering a different way to smooth the profile: a three-point kernel, though I'm unsure it captures the right variance at small times, so a five-point kernel might work better. Within the smooth interior of the bumps, the Gaussian smoothing reduces to the second-difference form, u plus 4.1t times the second difference, which is fine where the profile is smooth. Near sharp kinks at later times that approximation breaks down, but the wide bumps should keep it reasonable.

I'm now working through the edges of each bump, since the kinks where the profile meets zero are where a simple diffusion estimate breaks down. For a linear ramp, Gaussian smoothing gives a closed-form correction that I can apply before the logistic step.

Now I'm checking the edges of the bump that wraps around, where the profile ramps up from about 0.43 near index 108 and reaches zero near 108.8. On the right side it falls steadily to zero around index 6.2, with the slope easing off as it goes. The zero gap before the next small bump starts near index 10.

I'm now checking the edges of the remaining bumps: the one near index 10.8 starts with a gentle slope, the bump around 23 drops off steadily to zero, and the large central bump has crossings near 44 and 63. The leftmost bump in this stretch begins its rise around index 75.

I'm noting where each bump's edge crosses zero, roughly at 93.0 for the last one, and that the initial profile looks like clipped sine bumps. Rather than computing a full Gaussian at every point, I'll estimate each grid value from its smoothed neighbors, using a ramp correction near the edges where the profile meets zero.

I'm working out how the logistic map behaves on a smoothed profile near the ramp edges, where the field is small and the diffusion matters most.

I'm setting up the smoothing scale for each time level, with sigma growing from about 0.9 at t=0.1 to about 2.9 at t=1. Then I'm tabulating the ramp function f(z) = zΦ(z) + φ(z) to correct the profile near the edges where it meets zero.

I'm tabulating the ramp function f(z) = zΦ(z) + φ(z) at a range of z values, from about -2.5 up to -1, to correct the profile near the edges where it meets zero.

Now I'm tabulating the ramp function at the remaining points, using the symmetry f(-z) = f(z) - z to fill in the positive side, and checking values out to z = 2.5.

I'm folding in a correction for the edges: where the profile ramps to zero, the smoothed value picks up a term scaled by the slope and the smoothing width, using a tabulated ramp function of the distance from the edge divided by that width. Away from the edges, the interior curvature still gives the small diffusion adjustment.

I'm treating the right edge of the wrapping bump near index 6 differently, since its profile curves rather than running straight, and I'll apply the same smoothing to the gap before the next bump at index 10.8. For the interior peaks, the curvature term works out to about -0.11t at the central bump, and Gaussian smoothing of a parabola gives that correction exactly, so I can use it there.

Now I'm checking the peak of the central bump: the curvature there is small, so smoothing should only shave it slightly, and the logistic step then pushes it back up toward 0.9 or so.

I'm checking whether the reaction pulls the peak back up faster than the diffusion pulls it down, since at the central bump the curvature term initially outweighs the logistic gain and the value dips slightly before the reaction term takes over.

I'm checking the logistic step at the left edge of the central bump, where the value near point 45 is about 0.25 after smoothing, and working out what the logistic map does to it at t=1.

Now I'm checking the logistic step at point 44, which sits just outside the bump's edge, and the neighbors at 43 and 42 as the smoothing width covers them.

Now I'm evaluating the smoothed profile at the points just inside the zero region, where the ramp correction gives small but nonzero values that fall off quickly with distance from the edge. Then I'm asking whether this rough method lines up with the Fisher front speed estimate.

Now I'm working out the logistic step itself, with the growth factor E = e^t and the denominator term E − 1 = 0.1.

I'm smoothing the profile near each edge with a ramp correction scaled by the smoothing width, and keeping the interior curvature term only where the neighbors are smooth enough to trust.

Now I'm checking the second derivative at interior points of the central bump, starting with point 46, where the curvature comes out slightly negative.

Now I'm computing the second differences across the central bump, where the curvature is negative and strongest near the peak.

Now I'm checking the second differences in the right half of the central bump, where the values drop off and the curvature flips from negative to slightly positive by point 61. Near the right edge at 62 and 63, the profile is still ramping down, so I'll need to handle those points with the edge correction rather than the plain curvature term.

I'm checking the edge slopes on each side of the central bump, about -0.12 on the right near 63.31 and 0.16 on the left near 44.35. I'm also confirming that the Δ2 correction near the peak is roughly -0.11 at t=1, and for the point just inside the left edge I'm testing whether the second difference with the zero-valued neighbor is a reasonable stand-in.

Next I'm working out the second differences for the right-hand bump, starting with the values at points 76 through 92.

Still computing the second differences across the right-hand bump...

Still computing the second differences across the bump near points 11 through 23...

Now I'm tallying the second differences for the left-hand bump around points 12 through 22, where the curvature is slightly positive at the edge and turns negative toward the peak near 20 and 21.

I'm checking the edge of the left-hand bump near point 11, where the values start to rise from zero. The slope there is about 0.033 and the crossing seems to fall near 10.8, and the curvature looks slightly positive, so the profile bends upward as it leaves the edge.

Now I'm working through the second differences for the leftmost bump, which wraps around from index 109 to index 6, so I'll list its values in order before computing the curvature.

Now I'm computing the second differences for the leftmost bump, checking the curvature at points 110 through 120, where it shifts from slightly positive near the edge to increasingly negative toward the peak.

Now I'm working through the second differences for the leftmost bump at points 122 through 127, where the curvature stays negative but shrinks toward zero, then turns slightly positive as it wraps past index 0 into 1 through 5.

I'm working through the right-edge slope of the leftmost bump, where the profile at point 6 is still convex, and I'm estimating that slope at the crossing by adjusting the slope between points 5 and 6 with a small curvature correction.

I'm working out the curvature correction near the left-hand bump's right edge, where the convex profile meets zero around index 6.25 with a slope of roughly 0.033. The 4.1·t·Δ2 term adds about +0.06 at these points, but a simple parabola would rise back above zero past the edge, so I'm testing a linear extension instead.

Now I'm checking whether the convex edge bulge near point 6 adds a noticeable excess, since the Gaussian smoothing there is small at this slope.

Still tabulating the Gaussian edge function g(z) at finer spacing, to evaluate the edge contributions at the zero regions between bumps.

Now I'm tabulating the standard normal values for the edge function g(z) at spacing of 0.1, reading off the values at z=0.3 through 1.2 so I can use them for the edge contributions.

Now I'm tabulating the standard normal edge function values at the remaining points, from z=1.3 out to 2.6, where the contribution falls to nearly zero.

Now I'm tabulating the Gaussian edge-function values for each time step's smoothing width, listing the edges with their slopes and crossing points.

Now I'm setting up the edge contributions for the remaining bumps, with slopes and crossing points for the edges at 44.35, 63.31, 75.58, and 93.01. I'm checking how each edge's smoothing term combines with the interior values, keeping the zero-region and in-bump cases separate.

Now I'm computing the contribution of the left edge near point 108.82 at each time step, starting with the smallest time where the smoothing width is narrowest and only the points closest to the edge are affected.

Now I'm working out the edge contributions for the left-edge bump at the smallest time steps, checking how the Gaussian tail falls off with distance from the edge.

Now I'm computing the edge contribution at the left edge near point 108.82 for t=0.3 and t=0.4, checking the Gaussian tail at the nearest points to that edge.

Now I'm computing the edge contribution for the left edge near 108.82 at t=0.5, starting with the point at distance 0.18.

Still working through the edge contributions for the left edge near 108.82, now tabulating the Gaussian tail values at t=0.6.

Still tabulating the Gaussian tails for the left-edge bump near 108.82, now moving to t=0.7.

Now I'm working through the edge contributions at t=0.7 for the left-edge bump near 108.82, checking the Gaussian tail at each nearby point.

Now I'm tabulating the edge contributions for the left edge near 108.82 at t=0.8, working through the Gaussian tails at each nearby point.

Now I'm tabulating the edge contributions for the left edge near 108.82 at t=0.9, working through the Gaussian tails at each nearby point.

Now I'm tallying the Gaussian edge contributions at t=1.0 for the left-edge bump near 108.82, working through the nearby points out to distance 2.82.

I'm now tabulating the smoothing contributions for the remaining distances to the left edge near 108.82, at times t=1.1 through 1.4 or so, and plan to turn the per-edge values into a reusable lookup instead of repeating the Gaussian calculations for each bump.

Now I'm building a lookup table of the scaled Gaussian edge values at half-unit distances, so the per-edge contributions can be interpolated instead of recomputed each time.

Now I'm working out the smoothing weights at half-unit distance, starting with the closest points to the edge, and evaluating the Gaussian at each time step.

Now I'm tabulating the scaled Gaussian values at a distance of one unit for each time step, working out the contribution at each t from the standard normal lookup.

Now I'm tabulating the d=2.0 offset across the same time steps, using the Gaussian lookup to get each scaled edge value.

Now I'm tabulating the smoothed edge values at distance 2.0 for each time step, as the Gaussian lookup gives the scaled contributions over the range from t=0.1 to t=1.0.

Now I'm tabulating the Gaussian edge values at distance 2.5 across the time steps, which gives the scaled contributions for each t.

Now I'm filling in the Gaussian edge values at distance 3.0 and 3.5 across the time steps, reading each scaled contribution from the standard normal lookup.

Now I'm filling in the Gaussian edge values at distance 4.0 for the later time steps, reading each scaled contribution from the standard normal lookup.

Now I'm filling in the Gaussian edge values at distance 5.0 for the later time steps, reading each scaled contribution from the standard normal lookup.

Now I'm tabulating the remaining Gaussian edge values at distance 5.0 and moving on to the start of the d=5.5 offset.

Now I'm filling in the edge values at distance 6.0 and 7.0 for the later time steps, reading each scaled contribution from the standard normal lookup.

Still tabulating the edge values for the wider offsets, filling in the tail at d=7.0 and d=8.0 across the later time steps.

Now I'm filling in a lookup table of scaled Gaussian values, with rows for each distance from the edge and columns for each time step, so the contributions can be read off directly.

Now I'm filling in the rest of the lookup table, the rows from d=3.5 through d=6.5, reading the scaled Gaussian values at each time step.

Now I'm working out the logistic values from the table of edge contributions, using the shape factor for each time step to fill in the remaining cells.

Now I'm setting up the boundary check for the zero region between the two edges, listing the nearby points on each side and their distances from the edge positions.

Now I'm interpolating the H values at distance 0.58 from the edge, using the neighboring rows at 0.5 and 1.0 to fill in each time step.

Now I'm working through the logistic values for the zero region between the two edges, using the interpolated H values at distance 0.58 from the left edge.

Now I'm checking the logistic values at point 24 across the time steps, which climb from about 0.011 to 0.152 as the profile builds up toward t=1.

Now I'm working out the H values at distance 1.58 from the edge for each time step, interpolating between the 1.5 and 2.0 rows, with a small convexity correction at the earliest times.

Now I'm computing the logistic values for the zero region, carrying the profile from the first few points out to t=0.8 and getting a gradual build-up toward t=1.

Now I'm working out the point at distance 2.58 from the left edge, interpolating the H values between the 2.5 and 3.0 rows and converting each to a logistic value across the time steps.

Still working through the logistic values for the zero region, now moving on to the point at distance 3.58 from the left edge.

Now I'm working out the logistic values at the point 3.58 from the left edge, interpolating the H values and converting them for each time step until the later times are filled in.

Now I'm working out the point at distance 4.58 from the edge, interpolating the scaled values and converting them to logistic values at each time step.

Now I'm computing the logistic values for point 30 at distance 6.58, and the values come out tiny, roughly 0.002 at t=0.7 up to about 0.011 by t=1.

Now I'm working out the zero-region values for points 30 through 32, where the profile has decayed to tiny numbers at the later time steps.

Now I'm working out the edge values for the second boundary, interpolating the H values for points at distances 0.35 and 0.65 from the left edge of the next zone.

Now I'm interpolating the H values at distance 0.35 from the edge, using the 0 and 0.5 rows, and the first few time steps come out to about 0.21 to 0.36 before the profile settles.

Now I'm working out the logistic values at the left-edge points, converting the interpolated H values into S and then L for each time step.

Now I'm filling in the logistic values for the points near the second boundary, using the interpolated H values to get each L at the later time steps.

Now I'm working out the interpolated values at distance 1.35 from the edge for each time step, filling in the earlier steps first and then moving on toward t=1.

Now I'm converting the interpolated H values at distance 0.35 into logistic values for the left-edge point, getting small numbers at t=0.1 that grow to about 0.13 by t=0.4.

Now I'm computing the interpolated values for the point at distance 2.35, working through each time step from the neighboring rows to get the early profile.

Now I'm finishing the edge values for the 42 point, running the interpolated H values through the time steps until the later ones come out near 0.03 to 0.05.

Now I'm computing the logistic values for the point at distance 0.35 from the right edge, working through each time step until the profile reaches the final values near 0.135.

Now I'm working out the interpolated H values at distance 3.35 from the edge, running through each time step until the profile builds up to about 0.088 by t=0.7.

Now I'm working out the logistic values for point 41, converting the interpolated H values into S and then L, with the early time steps small and the later ones climbing.

Still computing the logistic values for point 40, working through the time steps from t=0.3 to t=0.6 as the profile builds.

Now I'm working out the logistic values for point 40 at the later time steps, which climb to about 0.035 by t=1.

Still computing the logistic values for point 39, working through the time steps from t=0.4 to t=1 as the profile tails off.

Now I'm working out the values for point 38 at distance 6.35, which stay very small and only start to build up toward t=1.

Now I'm checking the remaining points on the far side of the zero region, where the values drop to around 0.0001 to 0.002 and only start to register near t=1.

Now I'm settling the interior points of the middle bump, starting with the Δ2 values at the two ends of the interval.

Now I'm working out the interpolated H values at distance 0.65 inside the middle bump, starting with the first time step and adjusting for the convexity of the profile.

Now I'm interpolating the H values at distance 0.65 inside the middle bump, working through the time steps as the profile convexity shifts the results.

Still working through the interpolated values for the middle bump, now at the point 1.65 from the left edge, converting each time step into a logistic value.

Now I'm working out the H values at distance 2.65 from the left edge, converting each time step to a logistic value, with the early steps very small and the profile building through t=0.6.

Now I'm working out the interpolated H values at distance 3.65 from the left edge, tracking how the profile builds from t=0.2 through t=0.7.

Now I'm working out the H values at distance 4.65 from the left edge, where the early time steps are tiny and the profile only begins to build by t=0.6.

Now I'm working out the H values at distance 5.65 from the left edge, where the profile is still tiny early on and only builds toward t=1.

Now I'm working out the interpolated H values at distance 6.65 for the later time steps, which stay very small, and then checking the final values at distance 7.65 and 8.65 near t=1.

Now I'm going through the outer edge points of the zero region and the gap, sorting out each point's distance from the nearest edge for the remaining interior calculations.

Now I'm working out the values for the points around the gap by estimating the H profile at intermediate distances, since computing each one exactly would take too long.

Now I'm working out the interpolated H values at the points near the edges of the zero region, using the derivative of the profile to shift each value slightly for the small offset in distance.

Now I'm going through the interpolated H values at the nearer and farther distances from the edges, the rows of numbers that fall off toward zero as the distance grows.

Now I'm filling in the tail of the H table at the farther distances, where the values stay at zero for the early time steps and only climb slightly toward t=1.

Now I'm filling in the interpolated H values at the farther distances from the edges, where the numbers stay near zero for the early steps and only grow slightly toward t=1.

Now I'm filling in the rest of the H table at the far distances, where the values stay near zero early on and only start to climb by t=1.

Now I'm filling in the H values for the left-hand points at the remaining distances, where the numbers start near 1.056 at the earliest step and fall toward zero as the distance grows.

Now I'm filling in the H values at the farther distances from the edge, where the numbers stay at zero for the early steps and only start to climb toward t=1.

Now I'm estimating H at distance 0.31 by shifting the earlier H(0.35) values slightly, using the derivative of the profile for the small offset.

Now I'm checking the interpolated H values at the point 0.69 from the edge, adjusting the H(0.65) values by a small amount using the slope of the profile at each time step.

Now I'm adjusting the H values at distance 1.69 by subtracting a small amount based on the slope at each time step, which gives about 0.011 at the first step and 0.056 at the second.

Now I'm estimating H at distance 2.31 from the left edge by adjusting the H(2.35) values a little, which gives small numbers early on that build up to about 0.13 by t=0.5.

Now I'm shifting the H(2.65) values down slightly to get H at distance 2.69, using the same slope correction as before, which gives small numbers early on that build to about 0.23 by t=0.9.

Now I'm correcting the H values at nearby distances by small shifts from the computed points, using the slope term for each time step. For the point at 3.69 I'm applying the same adjustment, which gives very small numbers early on that only start to build toward t=0.4.

Now I'm working out the H values at distance 4.31 from the left edge, starting with a tiny value at t=0.3 and building toward about 0.064 by t=1.

Now I'm filling in the H values at distance 4.69 from the left edge, where the profile stays near zero for the early steps and climbs to about 0.06 by t=1. Then I'm working out the values at distance 5.31, which stay tiny until t=0.4 and only reach about 0.025 by t=0.9.

Now I'm filling in the H values at the far distances for the last time steps, where the profile stays near zero early on and only builds toward t=1.

Now I'm working out the remaining interpolated H values for the other edge groups, using H(d) from the nearby columns and a small shift for the offset.

Now I'm estimating the H values at distance 0.42 from the edge, starting from the H(0.35) row and subtracting a small correction scaled by the tail probability, which gives about 0.19 at the first step and climbs to about 0.53 by t=0.4.

Now I'm working out the H values at distance 1.42 from the edge by adjusting the H(1.35) values down slightly, which gives small numbers early on that build toward about 0.35 by t=0.6.

Now I'm estimating H at distance 2.42 from the edge by adjusting the H(2.35) values down a little, which gives small numbers early on that build toward about 0.19 by t=0.7.

Now I'm filling in the H values at the remaining distances: for 3.42 the profile starts near zero and climbs to about 0.16 by t=1, and for 4.42 it stays tiny early on and only reaches about 0.012 by t=0.5.

Now I'm working through the remaining H values for the outer distances, and the interior bump points come next, with a combined sum of the base term plus the shifted H contributions.

Now I'm finishing the calculation for point 45, working out the interior sum as the base value plus the small slope correction and the two weighted edge contributions at each time step.

Now I'm working out the final interior values at point 45, adding the slope correction and the two weighted edge contributions at each time step, and the sums come out rising from about 0.137 at the first step to roughly 0.41 by t=0.9.

Working through point 46 now: I'm taking its base value and the small curvature correction, plus the edge contribution at each time step, and the sums climb steadily from about 0.27 at the first step toward roughly 0.30 by t=0.7.

Now I'm working the left-side interior points through the same correction, carrying the computed values forward and getting the ratios for points 46 at each time step.

Now I'm checking the interior points near 46 and 47, where the edge corrections are small and the profile is still smooth.

Now I'm working out the interior values at point 47 by applying the same slope correction and edge contributions, and the sums settle around 0.41 to 0.49 as the steps advance.

Now I'm working out the correction terms for point 48 at each time step, adding the second-difference adjustment and the edge contribution from the left side.

Now I'm working out the interior value at point 48 for the first several time steps, where the rising edge contribution is starting to show.

Working through point 49 now: I'm taking its base value and the second-difference correction, plus the small edge contribution at each step, and the first sums come out around 0.68 and drifting down slightly.

Now I'm working through the remaining values at point 49 using the same small correction, where the sums drift down from about 0.70 toward 0.62 over the steps.

Now I'm working out point 50 the same way, combining its base value with the second-difference correction and the small edge contribution at each step.

Now I'm finishing the point 50 values, which rise steadily from about 0.80 at the first step to roughly 0.86 by t=1.

Now I'm checking the interior values at point 51 to see whether the peak drops at the first steps, with the diffusion correction and edge contributions.

Now I'm checking the point 51 values at t=0.2 through t=1, which drift up slowly from about 0.867 to 0.894, and I'm moving on to point 52.

Working out the point 52 values now, with the second-difference correction and edge term at each step, and the first four steps come out around 0.909 to 0.906.

Now I'm finishing the point 52 values and moving on to point 53, carrying the second-difference correction forward to get its first two sums.

Now I'm working through the point 53 values, carrying the second-difference correction forward and checking the steps where the profile flattens out near 0.92.

Now I'm checking point 54 against the earlier pattern: the second-difference correction drifts the values down steadily, starting from about 0.913 and reaching roughly 0.858 by the later steps.

Still working through the numerical values at point 54, checking each time step's sums against the diffusion correction.

Now I'm working through point 55's interior values, applying the second-difference correction and the small edge term at each time step.

Now I'm finishing the point 55 values and moving on to point 56, working through the diffusion correction for its first steps.

Now I'm working through the time steps at point 56, where the edge correction only starts to matter around the later steps, and the values keep easing down to about 0.84 at t=0.5.

Still working through point 57, carrying the second-difference correction across the time steps.

Still computing the point 57 values in the same way, dividing each weighted sum by the time-step factor as the profile eases toward about 0.80.

Now I'm working out point 58 at each time step, starting from its base value and the second-difference correction, with the small edge contributions added as the steps advance.

Now I'm working through the time steps at point 58 to the end of the series, where the values keep easing down toward about 0.60 and the later steps rise again.

Still computing the point 59 values, applying the second-difference correction and edge terms across the time steps.

Still working through the point 59 values, combining the ratios at each time step as the sums drift up toward about 0.72.

Now I'm working out point 60 from its base value and second-difference correction, with the edge terms growing as the steps advance and the values ending near 0.43 by the last step.

Still running the numerical estimates for point 60 through the time steps, and now I'm moving on to point 61, where the starting value is about 0.286 with a small positive second-difference correction.

Now I'm working out the edge corrections and the second-difference adjustments for point 61, with the sums starting near 0.29 and climbing slowly as the steps advance.

Still computing the point 62 values, starting from about 0.16 with a small positive second-difference correction.

Now I'm working out the point 62 values from the same approach, combining the starting value, the second-difference correction, and the edge term at each step, with the sums climbing toward about 0.25 by the third step.

Now I'm working through the remaining steps at point 62, with the ratios climbing from about 0.18 to 0.48, and I'm checking whether the positive second difference is a double count before I settle the extension slope.

I'm checking the point 63 estimate, where the profile curves upward near the edge, so the Euler term should already cover the convexity. I'm weighing whether to use a smaller second-difference correction there before settling on the value.

Now I'm working through the remaining point 63 values with the smaller second-difference correction, checking the first steps where the numbers come out near 0.075 and 0.105.

Now I'm working out the point 63 values at each time step, with the last ones climbing to about 0.38 by t=1, and I'm moving on to point 64, where the values start out near 0.01 and 0.03.

Now I'm working through the point 64 values, combining the diffusion weights with the logistic base at each time step to get the sums climbing toward about 0.10 by the last step.

Now I'm working through point 65, applying the diffusion weights at each time step to get the sums climbing toward about 0.23 by the last step.

Now I'm working through the remaining values for point 65, carrying the weighted sums up to the last step where they reach about 0.15.

Now I'm computing the point 66 values, with the tail end of its diffusion sums climbing toward about 0.066 by the last step.

Now I'm extending the point 67 values: the correction is small at first, so the early steps stay near zero and the numbers pick up toward the later steps.

Now I'm working out point 68's edge values, with the diffusion contribution from the outer points small at first and growing to about 0.0142 by the last step.

Now I'm working through point 69's values, where the diffusion contribution is still small and the sums only begin to pick up near the later time steps.

Now I'm running the point 70 and 71 estimates, with the E6 and E7 contributions small at the early steps and the sums climbing toward about 0.004 by the last step.

Now I'm computing the point 72 values, with the E7 contribution starting small and the sums still near zero at the early steps.

Still running the point 73 numbers, with the edge contributions small at first and the sums climbing toward the final step.

Still working through the point 73 values, now with the last few time steps climbing toward the final sum.

Still working through the point 74 values, with the weighted sums climbing toward the final steps.

Still working through the point 75 values, now applying the weighted diffusion terms at each step.

Still working through the point 75 numbers, carrying the weighted sums up to the final step.

Still working out the remaining points in the bump region, setting the E7 and E8 distances for each point and computing the step values.

Now I'm working out the contribution from the edge term at distance 1.42, values climbing from about 0.002 to 0.058 across the time steps.

Still working through the bump region, now adding the E7 and E8 contributions at each time step, with the values climbing toward the final step.

Still working through the bump region, now adding the remaining edge contributions at each time step.

Now I'm working out point 76's values, where the base value is about 0.042 with a small and steadily growing second-difference correction, and the edge contribution from the nearby boundary term starts the sums near 0.06 and climbs toward about 0.15 by the last step.

Now I'm finishing the point 76 values and starting point 77, which begins from the same base with its own correction.

Still working the numbers for point 77, with the ratios at each time step climbing toward the final values.

Now I'm working out point 78's values, where the base is about 0.24 and the negative second-difference correction pulls the sums down slightly before the edge term pushes them back up.

Still working through the point 78 values, carrying the weighted sums up to the last steps.

Still working through the point 79 values, applying the weighted diffusion terms at each time step.

Now I'm working out point 80, where the base is about 0.42 and the negative second-difference correction pulls the sums down step by step while the edge term adds back.

Still working through the point 80 values, carrying the weighted sums up through the later time steps.

Now I'm working out point 81 by applying the second-difference correction at each time step, carrying the sums down to about 0.44 by the last step.

Now I'm finishing the point 81 values, carrying the weighted sums through the remaining steps.

Now I'm working through point 82's values, applying the second-difference corrections and the small edge term to get the sums down toward about 0.48 by the last step.

Still working through point 83, with the second-difference corrections stepping the base value down slightly at each time step.

Still working through the point 83 numbers, carrying the weighted sums up through the middle time steps.

Still working through the point 84 values, carrying the weighted sums up through the later time steps.

Still working through the point 84 values, carrying the weighted sums up through the last few time steps.

Still working through point 85, with the second-difference corrections stepping the base value down at each time step.

Still working through the point 85 and 86 values, carrying the weighted sums up through the final time steps.

Still working through the bump region, carrying the weighted sums through the early time steps for point 86.

Still working through the numbers for point 87, with the second-difference corrections stepping the base value down at each time step and a small edge term from the nearby boundary starting to add in.

Still working through the final values for point 87, carrying the weighted sums up to the last time step.

Now I'm working out point 88, starting from a base of about 0.49 with the second-difference correction pulling the sums down at each time step while a small edge term from the nearby boundary adds back in.

Still working through the point 88 values, with the weighted sums climbing through the middle time steps.

Still working through the numbers for point 89, with the second-difference corrections stepping the base value down and the edge terms from the nearby boundary adding back in at the later time steps.

Still working through the point 89 values, carrying the weighted sums up through the final time steps.

Now I'm working out point 90, where the base is about 0.32 and the second-difference correction steps the sums down while the edge term pushes them back up, with the values reaching about 0.36 by the second time step.

Still working through point 91's values, applying the second-difference corrections at each time step as the base value drops.

Still working through the point 91 numbers, carrying the weighted sums up through the next few time steps.

Still working through the point 92 values, applying the second-difference corrections and the edge term at each time step.

Still working through point 92's values, carrying the weighted sums up through the later time steps.

Still working through the numbers for point 93, where the base value is about 0.039 and the weighted sums climb step by step through the later time steps.

Still working through the remaining point values, carrying the weighted sums up through the final time steps and moving on to point 94.

Still working out the L-column values for point 94, carrying the weighted sums through the time steps up to the last one.

Still working out the point 95 values, carrying the weighted sums through the next few time steps.

Still working through the numbers for points 95 and 96, carrying the weighted sums up through the later time steps.

Still working through the point 97 and 98 values, carrying the weighted sums up through the later time steps.

Still working through the last few points, carrying the weighted sums up through the final time steps for points 99 and 100.

Still working through the last few points, with the tail values for points 101 and 102 coming out very small.

Still working through the tail values for points 100 through 102, then moving on to the bump region near points 103 to 127.

Still working through the point 105 and 106 contributions, carrying the weighted sums through the later time steps.

Still working through the point 107 through 110 contributions, carrying the weighted sums up through the later time steps.

Still working through the point 115 values, carrying the weighted sums up through the later time steps.

Still working out the point 103 to 104 contributions, with the weighted sums carrying through the middle time steps.

Still working through the point 105 and 106 contributions, carrying the weighted sums up through the later time steps.

Still working through the point 107 contributions, carrying the weighted sums up through the later time steps.

Still working through the point 107 and 108 contributions, carrying the weighted sums up through the later time steps.

Still working through the point 108 and 109 values, with the second-difference corrections and edge terms being added in at each time step.

Still working out the point 109 values, applying the second-difference correction and the weighted sums through the first few time steps.

Still working through the point 110 values, applying the small second-difference correction and carrying the weighted sums up through the final time step.

Still working through the point 110 values, carrying the weighted sums up through the final time step.

Still working through the point 111 values, applying the small negative second-difference correction while the weighted sums climb through the first few time steps.

Still working through the point 112 values, applying the second-difference corrections at each time step as the estimate drops slightly from about 0.424 toward 0.420.

Still working through the t.4 to t.9 values for point 112, carrying the weighted sums up through the final time steps.

Now I'm computing the t.1 value for point 113 from its sum of 0.5487.

Still working through the point 114 values, carrying the weighted sums up through the time steps.

Still working through the point 114 values, carrying the diffusion corrections and edge terms up through the time steps.

Still working through the point 115 values, carrying the diffusion corrections and the weighted sums up through the time steps.

Still working through the point 115 values, carrying the diffusion corrections and weighted sums up through the time steps.

Still working through the point 116 values, carrying the diffusion corrections and weighted sums up through the time steps.

Still working through the point 116 values, carrying the weighted sums through the last time steps.

Still working through the point 117 values, carrying the weighted sums up through the first few time steps.

Still working through the point 118 values, carrying the diffusion corrections and weighted sums up through the later time steps.

Still working through the point 118 values, carrying the weighted sums through the remaining time steps.

Still working through the point 119 values, carrying the diffusion corrections and weighted sums up through the later time steps.

Still working through the point 119 values, carrying the diffusion corrections and weighted sums up through the later time steps.

Still working through the point 120 values, applying the second-difference correction as the weighted sums carry through the time steps.

Still working through the point 120 values, carrying the weighted sums through the remaining time steps.

Now I'm working through point 121's values, applying the small second-difference correction while the weighted sums carry through the early time steps.

Still working through the point 121 values, then moving on to point 122 and its second-difference corrections.

Still working through the point 122 values, computing the weighted sums and the corrected estimates across the time steps.

Still working through the point 123 values, applying the second-difference corrections as the weighted sums carry through the early time steps.

Still working through the point 124 values, carrying the diffusion corrections and weighted sums up through the time steps.

Still working through the point 124 values, applying the weighted sums and diffusion corrections across the time steps.

Still working through the point 125 values, carrying the diffusion corrections and weighted sums up through the early time steps.

Still working through the point 125 and 126 values, carrying the diffusion corrections and weighted sums up through the time steps.

Still working through the point 126 values, carrying the diffusion corrections and weighted sums up through the early time steps.

Still working through the point 127 values, carrying the weighted sums up through the time steps.

Still working through the point 127 values, carrying the weighted sums up through the time steps.

Still working through the point 0 values, applying the small positive second-difference corrections and carrying the weighted sums through the first few time steps.

Still working through the point 1 values, applying the small second-difference corrections as the weighted sums carry through the early time steps.

Still working through the point 0 values, carrying the weighted sums up through the later time steps.

Now I'm finishing the point 2 diffusion numbers and moving into the convective tail, where the front starts to cross the gap.

Still working through the point 2 values, carrying the weighted sums and the edge corrections up through the time steps.

Still working through the point 3 values, applying the second-difference corrections and the edge term as the weighted sums carry through the early time steps.

Still working through the point 3 values, carrying the weighted sums and the edge corrections through the later time steps.

Still working through the point 4 values, applying the diffusion corrections and the edge term across the early time steps.

Still working through the point 4 values, carrying the diffusion and edge corrections up through the later time steps.

Still working through the point 5 values, applying the second-difference corrections and the edge term across the early time steps.

Still working through the point 5 values, now computing the corrected estimates for the remaining time steps.

Now I'm working through point 6, where the diffusion correction is larger than at its neighbors and the convex shape needs checking.

Checking whether the parabolic extension past the front stays above or below the linear one, since the real profile is zero there.

Checking whether the parabolic extension past the front stays above or below the linear one, since the real profile is zero there.

I'm handling the point 6 edge case, where the curvature correction partly cancels against the part of the kernel that lies outside the front. Deeper inside the profile the cancellation is weaker, and for points past the front I'm only applying the ramp term.

Now I'm checking how the edge correction changes for points near the front, since the parabolic part of the profile goes negative outside it and only partly cancels the curvature term. For the outside points I'm going to fall back to the ramp formula with the edge slope.

Now I'm checking how the convex correction behaves for points just outside the front, since the inside contribution there depends on the parabolic term weighted by the kernel's second moment.

I'm working out the outside-the-front curvature term: the parabolic extension past the edge contributes a kernel-weighted second moment, which gives about 0.0614·t times the m2 factor. At t=1 and the edge point, that roughly halves the naive curvature correction, so I'll scale it down accordingly.

I'm working out the curvature cancellation for points inside the front: the outside part of the parabolic extension subtracts roughly (k/2)σ²·m2(z), which partly offsets the cΔ2 term. For points outside the front, the same second-moment term adds back instead, so the treatment is symmetric.

Now I'm working out how the curvature correction splits between inside and outside points: for points inside the edge it is reduced by the outside second-moment weight, and for points outside it adds back, with the bump B right-edge curvature being negative and so shrinking that contribution.

I'm checking the outside-the-front term for bump B's right edge: with a negative edge curvature, the parabolic extension past the edge pulls the estimate down by roughly the curvature times the kernel's second-moment weight. At t=1 and d≈0.58, that weight is about 0.36, which would bring this point from about 0.062 down to roughly 0.038, so the correction is large enough to keep.

Now I'm checking the edge corrections for the other bumps: the curvature at bump B's right edge is negative enough to pull points down noticeably, and the smaller edges on bumps C and D shift their values only a few percent.

Now I'm going through the edge corrections for each bump, with a rough m2 weighting to scale them, starting with the larger curvatures at bump B's right edge.

Now I'm tabulating the m2 values at the remaining distances, from z=0.9 out to 1.6, where the second-moment weight falls toward zero.

Now I'm working out the edge correction for bump B's right side, where the curvature is negative at about -0.016 and the scaled term comes out near -0.066.

Now I'm working out the outside-the-front correction for bump B's right edge across t-values from 0.1 to 0.8, where the term grows from about -0.001 to -0.018.

Now I'm checking the outside-edge correction for bump B's right side by testing it against a direct Gaussian-weighted sum over the clipped profile at point 24, where the earlier ramp estimate looks too high.

Checking the outside-the-front sum by hand: weighting the clipped profile values at points 15 through 23 by the Gaussian kernel gives about 0.049, which is well above the 0.0385 the curvature correction predicted. So the correction is overshooting, and I need to recheck the sign or the scaling before trusting it.

Checking the parabolic extension against the real bump: the parabola peaks lower than the actual profile, so the edge correction is only a local estimate and the curvature isn't constant across the bump.

I'm recomputing the edge slope at the right side of bump B, since the slope just inside the edge is closer to 0.085 than the 0.0705 I used before. That changes the parabolic extension, so the outside-the-front correction needs redoing with the steeper slope.

Now I'm refining the edge estimate for bump B's right side: the slope at the edge is closer to 0.0844 than I'd assumed, and with a curvature of about -0.016 the parabola crosses zero near x=23.37. Checking point 24 at t=1 gives roughly 0.050, which lines up with the direct Gaussian sum.

Now I'm settling the edge slope at the bump's right side, since the curvature shifts where the parabola meets zero, and then I'll redo the outside correction with that slope.



I'm noticing a line at the end of the user's message claiming a previous response was stopped by a safety classifier, but there's no earlier response in this conversation, and the request itself is a benign PDE prediction task. I'll set that claim aside and focus on the actual question.

I'm working through the numbers for this PDE: the diffusion length over t=1 is about 3 grid cells, and the Fisher front speed is small enough that fronts move only a few cells. To approximate the solution, I'll combine pointwise logistic growth with diffusion smoothing, and the explicit time step of 0.1 keeps the scheme stable.

I'm going to run the solver by hand with operator splitting at dt=0.1, which is 1280 point updates, so I'll work in the zero regions with less care.

I'm splitting the grid into segments and planning to treat the smooth bumps with pointwise logistic growth, while saving the careful diffusion work for the edges and kinks where the profile changes sharply.

Working through the explicit stepping, the diffusion number at dt=0.2 comes out above the stability limit, so a direct step won't work. Instead I'll approximate the diffusion as a Gaussian smoothing applied at the output time, with variance around 8.2 cells at t=1.

I'm going to step through the solver explicitly, since that's the most reliable route, and I'm laying out the diffusion coefficient as 0.41 per step.

I'm switching to two half-steps of dt=0.05, which keeps the diffusion number around 0.2 per substep and so stays well inside the stability limit.

I'm settling on a single explicit step with r≈0.41 and accepting the small error in the higher modes, then applying the logistic reaction pointwise with g(v)=1.10517v/(1+0.10517v). I'm writing out the initial values for each grid index before stepping through the segments.

Now I'm tabulating the initial values across the grid, from index 7 through 63, so I can apply the diffusion step to each point.

Now I'm going through the values at indices 76 through 92, where the profile climbs to a broad peak around 84 to 85 before falling off again. Past index 93 the grid is zero, and then a new rise begins near index 109.

Running the explicit diffusion and logistic reaction by hand across the active segments, the Laplacian is negligible in the flat interior, so I only need to work through the kinks and peaks.

I'm tabulating the reaction increments for a range of values, from about 0.2 up to 1.0, and noting that for small values the increment is roughly 0.105 times the value, so I can approximate it by interpolation rather than computing every entry exactly.

Now I'm starting the first explicit diffusion step over the wrapped segment, with the values listed across the boundary at index 127 and 0.

Now I'm working through the per-index updates for the wrapped segment, applying the diffusion step and then the logistic reaction to each point.

Running the diffusion and reaction updates across the wrapped segment, I'm working through the values from index 109 to 127 and wrapping around to index 0.

Now I'm computing the reaction updates for the wrapped segment, working through the stepped values at indices 0 through 12 and checking which points still have nonzero neighbors.

Still working through the explicit diffusion and reaction updates for the remaining points around indices 14 through 24.

Still working through the reaction updates for the wrapped segment, applying the logistic increment to each point from index 108 onward.

Still working through the reaction updates for the right-hand peak, applying the logistic increment to each point near indices 115 through 122.

Still working through the explicit diffusion and reaction updates for the remaining points near the wrapped boundary.

Still working through the explicit diffusion and reaction updates, applying the per-point logistic increments to the small values near indices 3 through 14.

Still computing the reaction increments for the middle indices, working through the values from 15 to 22.

Still working through the explicit update for the middle segment, applying the diffusion and reaction steps to the values from index 45 onward.

Still working through the reaction updates for the middle segment, applying the logistic increments to the values from index 48 onward.

Still working through the reaction updates for the middle segment, checking the values near index 58 through 63 and the ones just above them.

Still working through the reaction updates for the middle segment, applying the logistic increments to the values around indices 47 through 54.

Still working through the reaction updates for the middle segment, applying the logistic increments to the values near indices 55 through 61.

Still working through the explicit diffusion and reaction updates for the segment around indices 74 through 94.

Still working through the explicit update for the segment around indices 77 through 87, applying the diffusion and logistic increments to each point.

Still working through the reaction updates for the middle segment, applying the logistic increments to the values near indices 75 through 78.

Still working through the reaction updates for the right-hand peak, applying the logistic increments to the values around indices 79 through 86.

Still working through the explicit diffusion and reaction updates for the tail of the right-hand segment, checking the per-point increments down to index 93 and starting the state at t=0.1.

Still tabulating the updated values across the grid, working through the reaction results from index 2 through 63.

Still tabulating the reaction results across the grid, working through the updated values from index 63 into the right-hand peak around indices 108 to 126.

Now I'm checking the remaining entries at indices 106 through 110 for the next part of the diffusion step.

Still working through the explicit update across the wrapped boundary, checking the values from index 110 through 24 for the next diffusion step.

Still working through the explicit update for the wrapped segment, applying the diffusion step to indices 107 through 114.

Still working through the explicit diffusion update for the wrapped boundary, applying the per-point reaction increments to the values near indices 115 through 121.

Still working through the explicit update for the wrapped segment, checking the values from index 122 through 127 and back to index 0.

Still working through the explicit update for the wrapped segment, applying the diffusion step to the small values near indices 1 through 8.

Still working through the explicit update across the middle of the grid, applying the diffusion step to the values from index 9 through 16.

Still working through the explicit diffusion and reaction updates for the points around indices 17 through 23.

Still working through the reaction terms for the points around indices 107 through 114, applying the logistic increments to each value.

Still working through the reaction updates for the points near the wrapped boundary, applying the logistic increments to indices 115 through 121.

Still working through the reaction terms for the remaining points near the wrapped boundary, applying the logistic increments to each value.

Still computing the reaction terms for the left-hand tail of the grid, applying the logistic increments to the small values from index 1 through 12.

Still computing the reaction terms for the values around indices 13 through 20, applying the logistic increments to each point.

Still working through the explicit diffusion and reaction updates for the second segment, computing the per-point values around indices 43 through 65.

Still working through the explicit diffusion and reaction updates for the middle segment, applying the logistic increments to the values from index 43 through 50.

Still working through the explicit update for the middle segment, applying the diffusion and logistic increments to the values from index 56 through 58.

Still working through the explicit update for the middle segment, checking the per-point values from index 59 through 65 and the small reaction increment at index 43.

Still working through the reaction updates for the middle segment, applying the logistic increments to the values from index 44 through 51.

Still working through the reaction updates for the middle segment, checking the values around indices 52 through 59.

Still working through the explicit update for the second segment, checking the per-point increments down to index 65 and the small reaction term at the edge.

Still working through the explicit update for the segment around indices 74 through 79, applying the diffusion and logistic increments to each value.

Still working through the explicit update for the middle segment, applying the diffusion and logistic increments to the values around indices 80 through 87.

Still working through the explicit diffusion update for the segment from index 87 into the tail, checking the per-point values down to index 94 and the small reaction term at index 74.

Still working through the explicit update for the middle stretch, checking the per-point values from index 75 through 83 against the logistic increments.

Still computing the reaction terms for the values near the right-hand peak, applying the logistic increments to each point.

Now I'm writing out the second time-step state for the grid, listing the updated values from index 0 through 25.

Still working through the reaction updates for the right-hand peak, applying the logistic increments to the values from index 43 through 63.

Still checking the edge values from index 91 through 127, and I'm noticing the peak near index 120 is starting to drop slightly from its previous step, which looks like normal diffusion smoothing the curvature.

Still working through the explicit update for the wrapped segment, applying the diffusion step to the values from index 105 through 127 and on to index 5.

Still working through the explicit update, now computing the advection-diffusion values for the points near indices 106 through 110.

Still computing the advection-diffusion update for the wrapped segment, working through the per-point values from index 110 to 117.

Still working through the explicit update for the wrapped segment, checking the values from index 124 onward.

Still computing the explicit update for the left edge of the grid, working through the values at indices 0 through 3.

Still working through the explicit update for the left edge of the grid, checking the per-point values at indices 4 through 11.

Still computing the explicit update for the left edge of the grid, working through the per-point values at indices 12 through 18.

Still computing the explicit update for the left edge of the grid, working through the per-point values at indices 19 through 25.

Still working through the reaction terms for the points near indices 108 through 114, applying the logistic increments to each value.

Still working through the reaction terms near the peak, applying the logistic increments to the values from index 115 through 122.

Still working through the reaction terms near the wrapped boundary, recomputing the logistic increments for the points at indices 123 through 127 and 0 through 1.

Still working through the reaction terms near the left edge, applying the logistic increments to the values from index 2 through 14.

Still working through the explicit update, now recomputing the diffusion and reaction values for indices 15 through 22.

Still working through the reaction terms near the left edge, checking the updated values at indices 22 through 26 and the per-point corrections from the explicit step.

Still working through the explicit update for the middle stretch, computing the diffusion and reaction terms for indices 42 through 48.

Still working through the explicit update for the middle segment, checking the per-point values from index 49 through 55 against the logistic increments.

Still working through the explicit update for the middle stretch, checking the per-point values from index 56 through 62 against the logistic increments.

Still working through the reaction updates for the right-hand stretch, recomputing the logistic increments for indices 42 through 48.

Still working through the reaction terms for the right-hand stretch, applying the logistic increments to the values at indices 49 through 55.

Still working through the reaction terms for the right-hand stretch, applying the logistic increments to the values from index 56 through 63.

Still working through the explicit update for the segment starting at index 73, applying the diffusion and logistic increments to the values from index 74 onward.

Still computing the explicit update for the segment around indices 75 through 81, applying the diffusion and reaction terms to each point.

Still computing the explicit update for the middle segment, checking the per-point values from index 82 through 88 against the logistic increments.

Still computing the reaction terms for the right-hand segment, applying the logistic increments to the values at indices 76 onward.

Still computing the reaction updates for the values near index 76 through 83.

Still working through the reaction terms for the middle of the grid, checking the per-point values from index 84 through 91.

Still working through the explicit update for the tail of the grid, applying the reaction step to the values from index 92 through 95.

Still tallying the reaction values across the right-hand block, now at indices 42 through 85.

Still working through the explicit update, now checking the edge values from index 105 through 110 as the peak near index 120 continues to flatten.

Still working through the explicit update, now applying the diffusion step to the values from index 111 onward across the wrapped segment.

Still computing the explicit advection-diffusion update for the wrapped segment, checking the per-point values from index 105 through 112.

Still working through the explicit update for the wrapped segment, checking the per-point values from index 113 through 119.

Still working through the explicit update for the wrapped segment, checking the per-point values at indices 120 through 126.

Still working through the explicit update across the left edge of the grid, computing the diffusion values for indices 0 through 6.

Still computing the explicit diffusion update across the left edge, working through the values at indices 6 through 13.

Still working through the explicit update for the left edge, recomputing the diffusion and reaction values for indices 14 through 20...

Still working through the explicit update for the rest of the right-hand stretch, recomputing the diffusion values for indices 21 through 27 and the reaction corrections for indices 105 through 108.

Still working through the reaction terms for the points at indices 109 through 115, applying the logistic increments to each value.

Still applying the explicit reaction update across the wrapped boundary, refining the values at indices 116 through 124.

Still working through the reaction correction for the left-edge points, applying the logistic term to the values near index 0 through 3.

Still working through the reaction corrections for the next stretch of grid points, adding a logistic increment to each value from index 4 through 16.

Still working through the reaction corrections for the final stretch, applying the logistic increments to the values from index 16 through 23.

Still working through the explicit update for the far-right stretch, writing out the remaining grid values from index 24 through 66.

Still computing the explicit update for the segment around indices 41 through 48, applying the diffusion and reaction terms to each point.

Still working through the explicit update for the middle stretch, checking the per-point values from index 49 through 55 against the logistic increments.

Still working through the explicit update for the middle stretch, checking the per-point values from index 56 through 63 against the diffusion and logistic increments.

Still working through the explicit update for the middle stretch, checking the per-point values from index 41 through 46 against the diffusion and logistic increments.

Still working through the explicit update for the middle stretch, checking the per-point values from index 54 onward against the reaction increments.

Still computing the reaction terms for the middle stretch, now working through the values from index 59 onward.

Still working through the explicit update across the next stretch of grid points, computing the diffusion corrections for indices 64 through 67 and the segment beginning at index 72.

Still working through the explicit update for the left segment, computing the diffusion and reaction values for indices 72 through 78.

Still working through the explicit update for the middle stretch, checking the per-point values from index 79 through 85 against the diffusion and logistic increments.

Still working through the explicit diffusion update for the next stretch of the grid, applying the reaction terms to the values from index 86 through 92.

Still working through the explicit update for the next stretch of grid points, checking the reaction corrections for indices 79 through 96.

Still computing the explicit diffusion-reaction update across this stretch, working through the logistic increments for indices 80 through 88.

Still computing the reaction terms for the final stretch of the grid, and now working out the starting values of the next time level.

Still working through the explicit update for the middle values, filling in the reaction-adjusted results for indices 5 through 58.

Still working through the reaction terms, filling in the logistic-corrected values for indices 59 through 110.

Still working through the explicit update across the wrapped segment, filling in the diffusion-reaction values for indices 111 through 127 and starting the next segment's update.

Still working through the explicit update for the wrapped segment, checking the per-point values from index 104 through 106.

Still computing the explicit update for the wrapped segment, applying the diffusion terms to the values from index 107 through 113.

Still working through the explicit update for the wrapped segment, computing the values for indices 115 through 121 with the diffusion terms.

Still working through the explicit update for the wrapped segment, computing the values for indices 122 through 127 and starting the next point at index 0.

Still computing the explicit update for the left-side points, working through the diffusion and reaction terms for indices 0 through 7.

Still working through the explicit update for the left side, computing the diffusion corrections for indices 8 through 15.

Still computing the explicit update for the left side, working through the diffusion corrections for indices 16 through 22.

Still working through the explicit update for the trailing indices 23 through 28, and starting the reaction-corrected values for the points near index 104 through 109.

Still working through the reaction terms for the points near index 109 through 116, computing the logistic corrections for each value.

Still working through the reaction-corrected values for indices 118 through 125.

Still working through the reaction-corrected values for the remaining points near index 0 through 4.

Still working through the explicit update for the left side, computing the reaction-corrected values for indices 5 through 16.

Still working through the explicit update for the trailing points, applying the reaction corrections to the values from index 17 through 27.

Still working through the explicit update for the middle segment, filling in the diffusion-reaction values for indices 40 through 42.

Still working through the explicit update, now checking the diffusion and reaction values for indices 43 through 49.

Still working through the explicit update for the middle stretch, filling in the diffusion-reaction values for indices 50 through 56.

Still working through the explicit update for the upper middle values, checking the diffusion and logistic terms for indices 57 through 64.

Still working through the explicit update for the upper stretch, computing the diffusion and reaction values for indices 64 through 68 and the reaction-corrected values for indices 40 through 46.

Still working through the explicit update for the next few grid points, checking the diffusion and logistic corrections for indices 52 through 56.

Still computing the reaction corrections for the middle stretch, working through the logistic terms for indices 57 through 64.

Still working through the explicit update for the next segment, computing the diffusion-reaction values for indices 72 through 78.

Still working through the explicit update for the next few grid points, checking the diffusion and reaction values for indices 72 through 80.

Still computing the explicit update for the middle stretch, working through the diffusion and reaction values for indices 81 through 87.

Still working through the explicit update across the next stretch, carrying the diffusion and reaction terms forward for indices 88 through 94.

Still working through the explicit update across the next points, computing the diffusion and reaction terms for indices 95 through 97 and the reaction-corrected values for indices 71 through 79.

Still working through the reaction-corrected values for indices 80 through 87.

Still working through the reaction-corrected values for indices 88 through 97, and setting up the time-level values at t=0.5 for the first few points.

Still working through the explicit update, now filling in the reaction-corrected values for indices 5 through 28, then 40 through 56.

Still computing the reaction-corrected values for the upper stretch of the grid, from index 57 through 104.

Still working through the explicit update for the wrapped segment, filling in values from index 105 through 127 and starting the step 6 setup.

Still working through the wrapped segment, checking the values from index 119 through 127 and the wrap back to index 0.

Still working through the explicit update for indices 105 through 111, applying the diffusion terms to each point.

Still computing the explicit update for the upper stretch, working through indices 112 through 118 with their diffusion terms.

Still working through the explicit update for the upper stretch, checking the diffusion terms for indices 120 through 126.

Still working through the explicit update for the left-side points, computing the diffusion terms for indices 0 through 5.

Still working through the explicit update for the left-side points, computing the diffusion terms for indices 6 through 12.

Still working through the explicit update for the left-side points, computing the diffusion-reaction values for indices 13 through 20.

Still working through the explicit update for the left-side points, computing the diffusion-reaction values for indices 21 through 27.

Still computing the reaction-corrected values for indices 110 through 113, applying the logistic terms to each point.

Still working through the reaction corrections for indices 114 through 121, applying the logistic terms to each point.

Still working through the reaction correction for the remaining points, checking the logistic factor at index 0.

Still working through the explicit update for the left-side points, checking the diffusion-corrected values for indices 1 through 13.

Still working through the reaction-corrected values for the next few points, computing the logistic δ for indices 18 through 21.

Still working through the explicit update, now applying the reaction corrections for the end of segment B and starting the values for the middle segment.

Still working through the explicit update for the next stretch, checking the diffusion and logistic terms for indices 39 through 44.

Still computing the explicit update for indices 39 through 52, applying the diffusion and logistic terms to each point.

Still working through the explicit update, now checking the diffusion and logistic terms for indices 53 through 59.

Still computing the explicit update for indices 60 through 66, applying the diffusion and logistic terms to each point.

Still working through the reaction terms for the middle points, checking the logistic corrections for indices 44 through 47.

Still working through the explicit update for the middle points, checking the diffusion and reaction terms at indices 48 through 57.

Still working through the explicit update for indices 58 through 64, applying the diffusion and logistic corrections to each point.

Still working through the numerical update for Segment D, filling in the smoothed values for the points from index 70 onward.

Still working through the explicit update for indices 72 through 78, checking the diffusion terms and computed values at each point.

Still working through the explicit update for indices 80 through 86, applying the diffusion and reaction terms to each point.

Still working through the explicit update for indices 87 through 93, applying the diffusion and reaction terms to each point.

Still working through the explicit update for the later points, computing the diffusion and reaction terms for indices 94 through 97 and the reaction-corrected values from index 70 onward.

Still computing the reaction-corrected values for indices 78 through 86, applying the logistic terms to each point.

Still computing the reaction-corrected values for indices 87 through 94, applying the logistic terms to each point.

Still working through the explicit update, now filling in the time-step values for the left side of the grid and the next stretch of positions.

Still working through the explicit update, now filling in the values from index 42 through 81 and carrying them up toward the reaction-corrected profile.

Still working through the explicit update, now filling in the values for indices 82 through 126 and the profile moving across the grid.

Still working through the explicit update for the remaining points, stepping the profile across the wrap from index 127 back to index 0.

Now I'm filling in the explicit update for the next run of points, from index 102 through 106, using the diffusion terms for each.

Still computing the explicit update for indices 107 through 113, applying the diffusion terms to each point.

Still working through the explicit update, now checking the values near index 120 and the diffusion terms around the wrap.

Still computing the explicit update for the final points, stepping across the wrap near index 127 and 0.

Still computing the explicit update for the remaining points near the wrap, applying the diffusion terms to each one.

Still computing the explicit update for indices 9 through 15, applying the diffusion terms to each point.

Still working through the explicit update for indices 16 through 22, checking the diffusion and reaction terms at each point.

Still working through the explicit update for the right-hand points, checking the diffusion terms from index 23 down to 30, and starting the reaction correction for indices 102 and 103.

Still computing the reaction-corrected values for indices 105 through 115, applying the logistic terms to each point.

Still computing the reaction-corrected values for indices 116 through 124, applying the logistic terms to each point.

Still working through the explicit update for the left-side points near the wrap, applying the reaction corrections to each one.

Still computing the reaction-corrected values for indices 15 through 22, applying the logistic terms to each point.

Still computing the reaction-corrected values for indices 23 onward, applying the logistic terms to each point.

Still filling in the Segment C values, carrying the profile from index 38 through 61.

Still computing the explicit update for the middle stretch, filling in the profile values for indices 38 through 43.

Still computing the explicit update for indices 45 through 51, checking the diffusion and reaction terms at each point.

Still computing the explicit update for indices 58 through 64, applying the diffusion and logistic corrections to each point.

Still working through the explicit update, now filling in the values for indices 59 through 65 and checking the diffusion and logistic corrections at each point.

Still computing the reaction-corrected values for indices 38 through 45, applying the logistic terms to each point.

Still computing the reaction-corrected values for indices 46 through 54, applying the logistic terms to each point.

Still working through the explicit update, now checking the reaction-corrected values for indices 55 through 62.

Still working through the explicit update, now computing the reaction-corrected values for indices 63 through 69 and the start of segment D near index 70.

Still computing the explicit update for indices 70 through 74, applying the diffusion terms to each point.

Still working through the explicit update, now carrying the values for indices 75 through 82 forward with the diffusion and reaction terms.

Still computing the explicit update for indices 83 through 89, applying the diffusion and logistic corrections to each point.

Still working through the explicit update for indices 90 through 96, applying the diffusion terms to each point.

Still computing the explicit and reaction-corrected values for the tail of the grid, now working through indices 97 to 99 and starting the reaction corrections from index 70 onward.

Still computing the reaction-corrected values for indices 81 through 88, applying the logistic terms to each point.

Still computing the reaction-corrected values for indices 89 through 99, and the last few points of the profile near the wrap.

Still computing the state at t=0.7, filling in the profile values across the grid from index 0 through 43.

Still filling in the stage-7 profile values, working through the remaining points from index 44 to 84.

Now I'm checking the final stretch of the profile, from index 98 through 127, where the values fall off toward zero near the wrap.

Still working through the explicit update across the wrap, filling in the values for indices 101 through 11.

Still filling in the explicit update for the wrap-around points, checking the diffusion terms from index 102 through 106.

Still computing the explicit update across the wrap, filling in the diffusion terms for indices 107 through 113.

Still computing the explicit update for the points from index 114 through 120, applying the diffusion terms to each one.

Still computing the explicit update for the wrap-around points, checking the diffusion terms from index 122 through 127.

Still working through the explicit update for the leftmost points, applying the diffusion terms to each one.

Still working through the explicit update for the leftmost points, checking the diffusion terms for indices 8 through 14.

Still working through the explicit update for indices 15 through 22, applying the diffusion terms to each point.

Still applying the explicit update to the points from index 23 through 29, checking the diffusion terms at each one.

Still working through the explicit update for the upper indices, checking the reaction corrections at each point.

Still computing the reaction-corrected values for indices 114 through 121, applying the logistic terms to each point.

Still computing the reaction-corrected values for the final stretch of indices, applying the logistic terms to each point.

Still computing the reaction-corrected values for indices 1 through 11, applying the logistic terms to each point.

Still computing the reaction-corrected values for indices 12 through 19, applying the logistic terms to each point.

Still working out the explicit update for the lower indices, applying the diffusion and logistic corrections to each point.

Still filling in the stage-7 values across the grid, applying the diffusion terms near the middle of segment C.

Still computing the explicit update for indices 40 through 46, checking the diffusion terms at each point.

Still working through the explicit update for the middle segment, now checking the diffusion terms for indices 48 through 54.

Still computing the explicit update for indices 55 through 61, applying the diffusion terms to each point.

Still computing the explicit update for indices 62 through 68, checking the diffusion terms at each point.

Still computing the reaction-corrected values for indices 37 through 48, applying the logistic terms to each point.

Still working through the reaction correction, now applying the logistic term to indices 49 through 56 and carrying the diffusion values forward.

Still working through the reaction correction, now computing the values for indices 64 onward.

Still working through the explicit update, now checking the values for the second half of segment D from index 75 onward.

Still working through the explicit update, now checking the values for indices 70 through 76 in the second half of segment D.

Still computing the explicit update for indices 76 through 83, applying the diffusion terms to each point.

Still computing the explicit and reaction-corrected values across indices 84 through 90, applying the diffusion and logistic terms to each point.

Still computing the explicit update for indices 92 through 98, applying the diffusion terms to each point.

Still working through the reaction correction, now computing the corrected values for indices 70 through 80 in the second half of segment D.

Still working through the reaction correction for indices 86 through 88, applying the logistic term to each point.

Still working through the reaction-corrected values for indices 89 through 99, applying the logistic terms to each point.

Now I'm writing out the stage-8 profile values, from index 0 through index 42.

Still tabulating the stage-8 values, carrying the profile on from index 43 through 84.

Still filling in the stage-8 values, now computing the diffusion and reaction-corrected results for indices 85 through 125.

Checking the wrap-around values near the edges of the grid, and confirming the dip around index 70 is a real feature rather than a sign of error.

Still working through the explicit update for the wrap-around points, checking the diffusion terms for indices 101 through 103.

Still applying the explicit update across the grid, checking the diffusion and reaction terms for indices 104 through 111.

Still computing the explicit update for the points from index 112 through 118, applying the diffusion terms to each one.

Still working through the explicit update for indices 118 through 124, checking the diffusion and reaction terms at each point.

Still applying the explicit update to the values near the wrap-around, checking the diffusion terms for indices 126 through 4.

Still working through the explicit update for the lower indices, applying the diffusion terms at each point.

Still working through the explicit update for the lower indices, carrying the diffusion values forward point by point.

Still working through the explicit update across the lower indices, checking the diffusion terms at each point.

Still running the explicit update for the lower indices, carrying the diffusion and reaction corrections through to index 109.

Still applying the reaction correction to the points near index 110 through 118, carrying each logistic term forward.

Still working through the reaction-corrected values for indices 119 through 127, checking each point against the logistic term.

Still working through the reaction-corrected values for the lower indices, applying the logistic term to each point.

Still computing the reaction correction for the next stretch of grid points, applying the logistic term at each one.

Still working through the reaction correction, now computing the corrected values for indices 18 through 26 along the grid.

Still tabulating the stage-8 values across the middle segment, filling in the profile from index 27 through 66.

Still computing the explicit update for the next block of points, applying the diffusion terms at each one.

Still working through the explicit update for indices 44 through 50, applying the diffusion terms to each point.

Still running the explicit update across the middle segment, checking the diffusion and reaction terms for indices 52 through 58.

Still working through the explicit update for indices 59 through 65, applying the diffusion terms to each point.

Still computing the reaction correction for indices 43 and 44, applying the logistic term to each point.

Still computing the reaction correction for indices 45 through 51, applying the logistic term to each point.

Still computing the reaction correction for indices 52 through 59, applying the logistic term to each point.

Still working through the reaction-corrected values, now tallying the edge of segment C and setting up the starting values for segment D.

Still working through the explicit update for the next block of grid points, carrying the diffusion values forward from index 70 through 72.

Still working through the explicit update for indices 73 through 79, applying the diffusion terms at each point.

Still computing the explicit update for indices 81 through 87, applying the diffusion terms at each point.

Still computing the explicit update for indices 88 through 95, applying the diffusion terms at each point.

Still working through the explicit update for indices 95 through 100, checking the diffusion and reaction values as each one comes out.

Still computing the reaction correction for indices 76 through 84, applying the logistic term at each point.

Still working through the explicit update, now computing the reaction-corrected values for indices 85 through 93.

Still computing the reaction-corrected values for the rest of the grid, now working out the time-step-0.9 profile from index 0 through 21.

Still tabulating the stage-8 profile, filling in the reaction-corrected values from index 64 through 66.

Still tabulating the reaction-corrected values for the next stretch of grid points, stepping through indices 67 to 109.

Still working through the explicit update across the upper grid points, carrying the values from index 112 through 127 forward.

Still working through the explicit update across the boundary between the two segments, carrying the diffusion values forward for indices 100 through 105.

Still applying the explicit update to the upper grid points, checking the diffusion terms for indices 106 through 112.

Still applying the explicit update near indices 112 through 119, checking the diffusion and reaction terms at each point.

Still applying the explicit update to the upper grid points, working through indices 120 through 127.

Still working through the explicit update for the lower indices, carrying the diffusion values forward from index 0 through 6.

Still computing the explicit update for indices 7 through 13, carrying the diffusion and reaction terms forward.

Still working through the explicit update for indices 14 through 21, carrying the diffusion values forward.

Still running the explicit update across the lower grid points, carrying the diffusion values forward from index 22 through 28.

Still working through the explicit update for the lower grid points, carrying the diffusion and reaction values forward through index 110.

Still working through the reaction correction, now computing the corrected values for indices 112 through 119 on the upper grid.

Still working through the reaction-corrected values for the profile's tail, now around index 120 down toward index 0.

Still working through the reaction-corrected values near the lower end of the profile, computing the corrections for indices 1 through 8.

Still working through the reaction-corrected values near the lower end of the profile, computing the corrections for indices 15 through 17.

Still working through the reaction-corrected values for indices 18 through 25, applying the logistic term to each point.

Still tabulating the diffusion values for the lower edge of segment C, carrying the numbers forward for the points near index 26 through 32.

Still working through the explicit update for the segment C values, carrying the diffusion terms forward for indices 36 through 42.

Still working through the explicit update for indices 43 through 49, checking the diffusion and reaction terms at each point.

Still working through the explicit update for indices 50 through 56, carrying the diffusion values forward.

Still working through the explicit update for indices 57 through 63, carrying the diffusion and reaction terms forward.

Still working through the explicit update for the tail of the segment, carrying the diffusion values forward through index 41 and setting up the reaction-corrected values for indices 40 and 41.

Still working through the reaction-corrected values for indices 43 through 50, applying the logistic term at each point.

Still computing the reaction-corrected values for indices 51 through 59.

Still working out the update for the remaining points in segment D.

Still computing the explicit update for the segment D values, working through indices 70 and 71 with the diffusion terms.

Still working through the explicit update for indices 72 through 79, carrying the diffusion values forward.

Still computing the reaction-corrected values for indices 80 through 86.

Still working through the explicit update for the middle of the profile, carrying the diffusion values forward for indices 87 through 93.

Still computing the reaction-corrected values for the segment D tail, working through indices 70 through 73.

Still working through the reaction-corrected values for the middle of the profile, now around indices 74 through 81.

Still working through the reaction-corrected values for the middle of the profile, now around indices 82 through 89.

Still working through the explicit update for indices 90 through 101, applying the reaction-corrected values and setting up the next time-step profile.

Still tallying the time-step values on the lower grid, now for indices 3 through 45.

Still working through the explicit update values for the upper grid points, now checking the reaction-corrected numbers for indices 46 through 63.

Still working through the numerical values on the grid, now finishing the solution profile for indices 87 through 127.

Filling the remaining zero gaps for the t=0.1 profile and finalizing the values.

