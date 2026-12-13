Working through the numbers: with a viscosity of 0.00025 over one time unit, the diffusion length comes out to about 0.022, roughly three grid points, while the front speed is near 0.03 per unit time, about four grid points. So I'm treating the growth as mostly logistic at each point, with diffusion playing a smaller role.

I'm working out how the fronts spread into the zero regions: diffusion fills in tails beyond the edges, with a decay length around two cells. Treating it as a linear problem, the spread grows like the square root of time, reaching roughly three cells by t=1. I'll apply logistic growth per point, then add smoothing and decaying tails at the edges.

Now I'm working out how the edge values smooth out under the heat kernel, using the Gaussian spread to estimate each point near the front. Then I'll pass those through the logistic mapping. Since there are many points over several time steps, I'll set up a systematic pass rather than doing each value by hand.

I'm checking how much the smoothing matters at the peak near the middle, using the second difference and the diffusion coefficient scaled to the grid. The effect works out to a small correction on the order of a tenth per unit time, so it shifts the values but doesn't dominate them.

Checking the peak at index 53: the smoothed value drops to about 0.818, which the logistic map takes to roughly 0.924, versus 0.974 without diffusion. Since growth saturates near 1, the diffusion correction should matter less than the raw numbers suggest.

Checking the linearized estimate: the perturbation decays at roughly (1-2u) ≈ -0.9 near u≈0.95, so the diffusion dip of about -0.114 shrinks to a real effect near -0.05 rather than the heat-then-logistic overshoot.

I'm settling on a heat-then-logistic approximation: smooth the profile with a Gaussian near the edges and a second-difference correction in the interior, then apply the logistic map. The diffusion dip at the peak comes out somewhere around -0.05, which is a reasonable working estimate.

Now I'm going through the edge regions where the profile drops to zero, working out how the smoothing plays out there with the Gaussian. I'll list the values index by index, starting from the first nonzero region and moving across the zeros toward the rising front.

Now I'm going through the stretch of numbers from index 20 to 86: the zero gaps around 24 to 44 and 64 to 75, the rising flank near 45 to 52, the peak around 53, and the falling side toward 63, then the start of the next rise at 76 onward.

Now I'm working out the edge values on the periodic grid, from index 87 through the zero gap and the next rise, by smoothing each point with a Gaussian across the time steps.

Now I'm weighing a shortcut: smooth the profile with a heat kernel whose variance depends on time, using a second-difference correction in the smooth interior and an analytic Gaussian formula for ramps at the kinks.

Now I'm looking at the left edge of the profile, where values fall from around 0.11 at index 4 to zero near index 6. Extrapolating the slope puts that edge at roughly index 6.2. On the rising side after the gap, values start near index 11 and a linear fit points to an edge around 10.8.

Now I'm estimating where each zero region's edges sit, using the slopes on either side. The edge after the first gap lands near 23.4, the steep rise starting the middle region near 44.4, its falling edge near 63.3, and the next rise near 75.6 with its fall near 93.0. The last zero gap's leading edge comes out near 108.8, which wraps back around to the first region.

Now I'm working out the Gaussian-smoothed ramp at each edge, using the standard function g(z) at a few distances from the kink to fill in the values on each side.

Now I'm tabulating the Gaussian ramp values at different distances from each edge, and setting up the logistic map with exponential factors for the next few time steps.

Now I'm setting the time values and the corresponding spread in cells: for each time step I have the Gaussian width growing with the square root of time, and the diffusion term scaling linearly with it, and I'll use the exponential factors for the logistic map at each step.

Now I'm setting up the per-point calculation: interior points get a simple second-difference correction, and the points near each edge get the Gaussian ramp formula, all fed through the logistic map at each time step.

Now I'm checking the second differences at the wrap-around region, from index 109 through 118, where the values climb into the peak and then flatten. Those points are small corrections from the smooth interior, apart from 109 which sits on an edge and needs the ramp formula instead.

Now I'm computing the second differences across the wrap-around region, where the values climb past 0.99 near index 120 and then fall back toward zero by index 127. Those interior points get small corrections, and the slopes into index 0 and the next rise are mild enough to treat with the simple formula.

Now I'm checking the second differences for the left edge near index 6 and the rising side starting around index 11, then moving into the region from index 12 onward.

Now I'm going through the interior values from 16 to 22 in the second-difference table, where the curvature stays negative and grows toward the peak, and I'm estimating that a*D2 at t=1 is about -0.058 there.

I'm using the Gaussian factor for the bump instead, since it fits the decay better than the second-order estimate at t=1, though the kinks at the edges still make the interior less clean.

Working through the interior points now, I'm switching to an approximation where each value is scaled by an exponential factor tied to its local curvature. For the peak in the middle region, that gives a decay rate of about 0.27 per unit time. I'm then moving into the next stretch, starting at index 45 where the steep rise begins and the curvature is still dominated by the edge.

Now I'm checking the second differences across the middle region, from index 51 through 62, where the curvature is negative near the peak around 52 to 54 and turns slightly positive by 61 and 62 as the falling side gives way to the next edge.

Now I'm checking the second differences over the last stretch, from index 76 through 86, where the curvature stays negative and deepens toward the peak around 85 and 86.

Now I'm checking the second differences across the tail end of the last smooth stretch, around indices 87 through 92, where the curvature stays negative and eases off toward the edge near 93.

Now I'm folding the kink correction into each point: a ramp-shaped term scaled by the slope and the Gaussian width, applied symmetrically on both sides of each edge, on top of the smooth curvature from the interior.

I'm now defining the edge correction as a slope term times a Gaussian kernel of the distance from each kink, and I'm starting with the right end of the first region, near index 6.2. The slope there is uncertain: the local differences give about 0.043 and 0.058, so I'm leaning toward a value near 0.04 and checking whether a convex fit, with a small quadratic term, makes that more reliable.

Now I'm fitting a quadratic through the last three points near the first edge to estimate the slope there, which comes out to about -0.036 per cell.

Now I'm fitting the slope at the edge of the first region: a quadratic through the last points puts the zero crossing near 6.25 with a slope of about 0.033. Then I'm doing the same for the left edge of the second region, where the zero falls near 10.75 with a slope around 0.030.

Now I'm checking the edge on the right side of the middle region, where the values drop past index 22 and the slope works out to about -0.085, with the zero crossing near 23.4. Then I'm turning to the left edge of the next region, starting at index 45, where the slope is roughly 0.17 and the zero falls a little before that point.

Now I'm working out the edge slopes at the remaining kinks: the left side of the third region comes out around 0.175, the right side near index 63 gives about 0.117, the left edge of the fourth region is roughly 0.10, and I'm starting on the right side of that region at index 90.

I'm locating the edge positions from the local slopes: one kink lands near index 92.98 with a slope around 0.117, and the next near 108.82 with a slope of about 0.134. I'm also noting that the curvature just inside the edge at 45 is likely around -0.005, extrapolated from the points at 46 and 47.

Now I'm working out the kink correction for the region near index 45: the smooth curvature there is roughly -0.005, and I'm using a Gaussian-weighted term for each edge so the correction fades with distance. I'm also setting up a small lookup of the Gaussian kernel values at several normalized distances so I can interpolate them as I go.

Now I'm tabulating the Gaussian kernel values at small normalized distances, working through the lookup from 0.6 up to 1.6 so I can interpolate them for the edge corrections.

Now I'm working out the smooth Gaussian kernel values at larger normalized distances, from about 1.7 out to 3.5, so the edge corrections taper off cleanly.

I'm going to run the logistic step for each point, with a quick shortcut for the interior points where the growth term is just a linear correction.

Checking the curvature at the peak near u≈1: the logistic step gives about 0.966 there, but the diffusion forcing is roughly -0.086 per unit time at the start and fades as the profile flattens, so the true value should sit a bit higher, around 0.945 to 0.97 depending on how much the neighbors rise.

Checking the high-value points now: heat-then-logistic gives about 0.966 there, which lines up with the rest. Diffusion matters less near the top, since the logistic step flattens the profile and dampens the perturbation it carries.

I'm weighing whether to apply the edge corrections in the region B peak, since the linear update gives a slightly lower peak than an exponential form would. I'm considering whether the kink mass from the truncated bump should be folded in directly, given that the smooth extension keeps dipping below zero past the edge.

I'm splitting the edge correction into two parts: the smooth extension of the profile, which keeps dipping below zero past each edge, and the part that is cut off by truncation. Adding those back together should give the value at each point near a kink.

Now I'm checking how the outside-of-region-B values come out: the shifted curvature term drops away, leaving only the kink contribution scaled by slope and the Gaussian kernel. I'm going to set the time constants for the next pass, starting with the first time step.

Now I'm setting the per-time-step constants for the diffusion-and-growth pass, with edge positions at 6.25, 10.75, 23.38, and 44.37 and slopes of 0.033, 0.030, 0.085, and 0.175.

Now I'm setting the kink term for each remaining edge, scaling the slope by the Gaussian width, and adding a small smooth curvature term near the edges at 109 and 6.

Now I'm checking the outside points near the edge of the first region: the smooth fit implies a small correction there, and I'm treating it as negligible for now. Next I'm moving on to the third region, starting with the point at index 44, which sits just outside its edge.

Now I'm working through the remaining points around the third region, checking how far each one sits from the edge and estimating its local curvature to correct for the truncation.

Now I'm working out the kink contributions for the right-hand points of the large region, where the slopes are about 0.175 and 0.117 at their respective edges.

Now I'm tabulating the edge contributions for the large region at each time step, starting with the nearer points around the left edge.

Now I'm computing the kink contributions for the edge at 44.37 across the time steps, working through the nearby points at each step.

Now I'm tabulating the Gaussian kernel contributions for the edge at 44.37 at t=0.4, going through the nearby points from index 40 to 48.

Now I'm tabulating the kernel contributions for the edge at 44.37 at t=0.5, going through the nearby points from index 39 to 49.

Now I'm tabulating the kernel contributions for the edge at 44.37 at t=0.6, working through the nearby points from index 38 to 47.

Now I'm tabulating the kink contributions for the edge at 44.37 at t=0.7, working through the nearby points from index 38 to 46.

Now I'm working through the kernel values at t=0.8 for the edge at 44.37, covering the nearby points from index 37 onward.

Now I'm tabulating the kink contributions for the edge at 44.37 at t=0.9, working through the nearby points from index 37 onward.

Now I'm running the kernel values for the edge at 44.37 at t=1.0, covering the nearby points from index 40 to 52.

Now I'm tabulating the kernel contributions for the edge at 44.37 at t=1.0, and the values near the edge are the largest, so I'm stepping through the points from index 36 onward.

Now I'm checking the kernel values for the edge at 44.37 at t=1.0 again, pulling out the tail points from 49 through 52 to see how small their contributions get.

I'm checking the sign convention for the edge correction: taking the max of zero and the function adds the negative part's smoothing, which for points inside the region is just the scaled Gaussian term, so nothing is double-counted. Next I'm setting up the second kink at slope 0.117 and listing the distances from it for indices 59 through 65.

Now I'm working through the Gaussian kernel values for the second kink at 63.0 or so, going through the nearby points at t=0.1 and starting the t=0.2 pass.

I'm running the Gaussian kernel values for the second kink at 63.0 across the t=0.2 and t=0.3 passes, working through the nearby points at each time step.

Now I'm tabulating the kernel contributions for the second kink at 63.0 across the t=0.4 and t=0.5 passes, working through the nearby points at each step.

Now I'm tabulating the kernel values for the second kink at t=0.6, going through the points from index 57 to 65.

Now I'm tabulating the kernel values for the second kink at t=0.7, running through the points from index 57 to 68.

Now I'm tabulating the kernel values for the second kink at t=0.8, covering the points from index 56 through 69.

Now I'm tabulating the kernel values for the second kink at t=0.9, going through the points from index 56 to 70.

Now I'm tabulating the kernel values for the second kink at t=1.0, covering the points from index 55 through 69.

Now I'm setting up the time-0.1 pass for the region on the right, computing the weights for points 42 through 45 and their resulting values.

Now I'm evaluating the remaining points across the large region at t=0.1, where the weights climb steadily toward the interior and the resulting values rise to about 0.93 near index 53.

Now I'm tabulating the remaining points near the large region's edge at t=0.1, using the weights and curvature terms to get each value through index 62.

Now I'm working through the values for the edge at t=0.2, checking the points just inside and outside the boundary.

Now I'm working through the values for the edge at t=0.2, computing each point's weight and the resulting value through index 52.

Now I'm working out the values for the points just inside the boundary at t=0.2, where the weights for indices 53 through 60 come out around 0.92 down to 0.46 as the curve drops toward the edge.

Now I'm working through the numbers for the third pass, computing the weights and kernel values for the points around the edge at time 0.3.

Now I'm working through the weighted values for the points at t=0.3 around the edge near index 46 through 52, where the weights rise toward the interior.

Now I'm working through the weighted values for the points at t=0.3 near the edge, where the values climb toward the interior and settle around 0.9 by index 59.

Now I'm finishing the t=0.3 values and starting the t=0.4 pass, working through the weights for the points just inside the edge.

Now I'm working through the remaining points at t=0.4, where the values climb from about 0.14 at index 44 toward roughly 0.87 by index 51, with the weights still rising toward the interior.

Now I'm finishing the t=0.4 values by evaluating the remaining points near the edge, where the weights keep climbing toward the interior and settle near 0.9.

Now I'm tabulating the t=0.5 values for the points near the left edge, where the weights are still small and the numbers stay near zero.

Now I'm working through the remaining points at t=0.5, where the weights for indices 43 through 50 climb toward the interior, reaching about 0.75 by index 49.

Now I'm checking the t=0.5 values for the points around index 51 through 59, where the weights keep climbing toward the interior and settle near 0.9.

Now I'm checking the t=0.5 values for the points from index 60 through 69, where the weights fall off toward zero past index 63.

Now I'm computing the t=0.6 values for the points around the edge, where the weights rise from near zero toward the interior and the results climb past 0.5 by index 47.

Now I'm working out the edge values at t=0.6, where the weights keep climbing toward the interior and the numbers settle near 0.9 past index 55.

Now I'm finishing the t=0.6 values for the points near index 57 through 63, where the weights keep falling off toward the edge and the numbers drop from about 0.81 down to roughly 0.34.

Now I'm tabulating the t=0.7 values for the points from index 38 through 44, where the weights are still small and the results climb from about 0.001 to roughly 0.24.

Now I'm working through the weighted values for the points from index 45 to 52, where the results climb from about 0.35 toward roughly 0.88 as the weights rise toward the interior.

Now I'm tallying the t=0.7 values for the points from index 53 through 59, where the results fall from about 0.92 to roughly 0.68 as the weights drop away toward the edge.

Now I'm tabulating the kernel values at t=0.8, starting from the tail of the previous pass and working through the points out to the edge.

Still computing the t=0.8 kernel values, now working through the points around index 47 and 48 where the numbers keep climbing toward the interior.

Now I'm working through the t=0.8 values for the points around index 49 through 55, where the weights rise toward the interior and the results climb to about 0.92 near the center.

Now I'm finishing the t=0.8 values for the points near index 56 through 63, where the results drop from about 0.88 toward roughly 0.36 as the weights fall away toward the edge.

Now I'm working through the t=0.9 values, computing each point's weight and resulting value as I move from index 37 toward the edge near 43.

Now I'm working through the t=0.9 values from index 44 onward, where the weights keep climbing toward the interior and the results rise to about 0.77 by index 51.

Now I'm going through the t=0.9 values from index 52 onward, where the weights keep falling and the results drop from about 0.91 toward roughly 0.84 as the points near the edge are worked out.

Now I'm going through the t=0.9 weights and values for indices 60 through 68, where the results drop from about 0.63 toward roughly 0.01 as the weights fall away near the edge.

Now I'm working out the t=1.0 values, starting from index 36 and moving toward the edge near 45, where the results rise from almost nothing to about 0.36.

Now I'm working through the remaining weighted values at t=1.0, where the numbers keep climbing toward the interior and settle near 0.9 around index 52.

Now I'm checking the t=1.0 values for the points from index 54 through 60, where the results drift down from about 0.92 toward 0.58 as the weights fall away near the edge.

Now I'm checking the t=1.0 values at the tail end, where the weights fall toward the edge and the results drop to almost nothing by index 71, then noting that the peak sits around index 53.

Now I'm checking the peak value at t=1.0 against the diffusion and logistic terms, and it holds up: the peak drops at first because diffusion outweighs growth there, then the shoulders catch up and the curvature eases off. Next I'm moving on to the outer region, starting with the edge points near 75 and 93.

Now I'm tabulating the points from index 76 through 88, where the values climb toward a peak near index 85 and then start falling off.

Now I'm placing the outer points at 90 through 92 on the falling side of the curve, where the values drop toward zero, and checking the edge-adjacent values outside the region.

Now I'm computing the distances from the first region's edge to the points on the left, and the spread values for each diffusion time step.

Now I'm computing the t=0.1 Gaussian weights for the points on the first region's right side, starting with the point at distance 0.42.

Now I'm computing the t=0.1 and t=0.2 kernel values for the points on both sides of the gap, starting with the nearer outer points.

Now I'm working through the t=0.3 values for the points on the first region's right side, where the weights are still small and the results stay low.

Now I'm working out the t=0.3 kernel values for the second outer region's points, where the weights are still small but begin to grow as the points near the gap.

Now I'm computing the t=0.4 kernel values for the first region's points, working out the weights and results as they fall away toward the gap.

Now I'm working out the t=0.5 kernel values for the first region's points, starting with the nearer ones near the gap.

Now I'm working out the t=0.5 kernel values for the second region's points near the gap, where the weights are starting to grow.

Now I'm computing the t=0.6 kernel values for the first region's points near the gap, where the weights are still small but climbing as the points get closer.

Still working through the t=0.6 kernel values for the second region's points, where the weights are climbing as they near the gap.

Now I'm working through the diffusion weights at t=0.7 for the first region's points near the gap, where the values fall off as the distance grows.

Now I'm computing the t=0.7 kernel values for the second region's points, where the weights keep shrinking as the distance grows.

Now I'm working out the t=0.8 kernel values for the first region's points, where the weights are still small near the gap and grow only slowly.

Now I'm computing the t=0.8 kernel values for the second region's points near the gap, where the weights are still small but begin to pick up.

Now I'm computing the t=0.9 kernel values for the first region's points, where the weights keep shrinking as the distance grows.

Now I'm working out the t=0.9 kernel values for the second region's points, where the weights keep shrinking as the distance grows.

Now I'm working through the t=1 kernel weights for the first region's points near the gap, where the values fall off steadily as the distance grows.

Now I'm working out the t=1 kernel values for the second region's points, where the weights keep falling as the distance grows.

Now I'm working out the diffusion weights and results for the next set of distances, then setting up the region D calculation for each time step.

Now I'm finishing the t=1 tabulation and moving to the combined region values, computing the weighted totals for each point from index 74 through 82 at the t=0.1 time step, where the results climb toward about 0.57.

Now I'm finishing the region D sums for indices 83 through 91 at t=0.1, where the weighted values peak around index 84 and then fall off toward 91.

Now I'm computing the t=0.2 kernel values for the points on the first region's side, where the weights are growing as the distance shrinks.

Now I'm working through the weighted totals for the middle points, where the values climb to around 0.6 before easing back.

Now I'm finishing the remaining kernel weights for the points in the middle of the curve, where the values are beginning to soften and the next time step is about to start.

Now I'm checking the region C2 tail at index 70 for the t=0.3 step, and the values from 71 through 80 as the totals climb toward the peak.

Now I'm computing the t=0.3 weighted values for the points around index 81 through 88, where the totals rise to about 0.66 near the peak before easing off.

Now I'm tabulating the t=0.4 kernel values for the points near the gap, starting with the first region's outer points.

Now I'm working through the region C2 values at t=0.4 for the points from 76 to 80, where the totals climb toward about 0.5.

Now I'm checking the t=0.4 values for the points around index 81 through 89, where the totals rise toward about 0.67 near the peak before starting to fall.

Now I'm recalculating the region D values for indices 89 through 91, using the corrected distances, where the weights near the gap are small and the totals come out lower.

Now I'm recomputing the t=0.4 values for the points around index 89 through 98, where the weights fall toward the edge and the totals drop to about 0.4 and below. I'm also going to check the t=0.3 values once I've finished this pass.

Now I'm re-checking the t=0.3 and t=0.2 diffusion weights for the outer points, confirming the distances and the values I already assigned.

Now I'm working out the t=0.5 kernel values, starting with the outer tail of the second region.

Now I'm working through the diffusion contributions for the points around index 70 through 77 at t=0.5, where the values climb toward about 0.17 as they near the gap.

Now I'm working through the remaining weights for the middle points, where the values climb toward about 0.69 near the peak.

Now I'm finishing the remaining weighted totals for the points near the peak, working down through the last few entries where the values taper off.

Now I'm recomputing the t=0.6 values for the points from 69 onward, merging the earlier tail contributions into the running totals.

Now I'm working through the region C values at index 70 through 79 for the t=0.6 step, where the totals climb steadily toward about 0.46 near index 79.

Now I'm tallying the weighted totals for points 81 through 87 at t=0.6, where the values climb toward about 0.70 near the peak before easing back.

Now I'm redoing the kernel weights for the points around index 86 through 89 at t=0.6, where the totals settle and begin to drop toward the edge.

Now I'm recomputing the t=0.5 values for the outer points, checking the distances once more against the weights I used earlier.

Now I'm tallying the t=0.7 values for the points on the left side, adding the small tail contributions near the gap.

Now I'm finishing the weighted totals for the points near the peak, working out the values for indices 70 through 79 at this time step.

Now I'm working through the region D weights for points 81 through 88 at t=0.7, where the totals climb toward about 0.71 near the peak before starting to ease off.

Now I'm recalculating the weighted totals for the points around index 86 through 88 at t=0.7, where the values settle near 0.70 and start to drop toward the edge.

Now I'm recalculating the t=0.7 weighted values for points 89 through 99, where the totals drop from about 0.55 toward the edge and the weights fall off quickly.

Now I'm computing the t=0.8 values, starting with the diffusion weights for the points on the left side of the gap.

Now I'm checking the weighted values for the points from 68 through 76 at t=0.8, where the totals are still small near the left edge and start to climb toward the gap.

Now I'm finishing the weighted totals for the points near the middle of the curve, working through the values at indices 77 through 84 for this time step.

Now I'm recomputing the t=0.8 weights for points 84 through 91, where the totals peak near 0.73 and then fall off toward the edge.

Now I'm recomputing the t=0.9 values for the points out toward the edge, using the kernel weights for this step.

Now I'm checking the t=0.9 values for the points around index 68, working through the weights from the diffusion kernel.

Now I'm working through the weighted totals for points 69 through 79, where the values climb steadily toward about 0.53 near index 79.

Now I'm working through the weighted totals for points 80 through 87 at this step, where the values climb toward about 0.74 near the peak.

Now I'm recomputing the remaining weights for points 88 through 96 at this step, where the totals fall from about 0.65 toward roughly 0.03 as they approach the edge.

Now I'm recomputing the t=1.0 diffusion weights for the points on the left side, starting with the inner tail near the gap.

Now I'm working through the remaining diffusion contributions for points 67 through 69 at t=1.0, where the weighted totals are still small.

Now I'm working through the weighted totals for points 70 through 79 at t=1.0, where the values climb toward about 0.48 near index 78.

Now I'm recalculating the weighted totals for points 80 through 87 at t=1.0, where the values climb toward about 0.75 near the peak.

Now I'm recomputing the t=1.0 weighted totals for points 88 through 95, where the values drop from about 0.67 toward roughly 0.12 as they approach the edge.

Now I'm checking the t=1.0 values out to index 101, and the front is about three cells in from where it started.

Now I'm working through the smooth-c values for the region E and A points, from index 109 out to 120, where the corrections start small and slightly negative before tapering back toward zero.

Now I'm checking the smoothed values for the region around the wrap-around, where the corrections stay slightly negative and then turn positive as they approach the zero-valued cells near index 7.

Now I'm working out the values for the region B points from 11 through 21, where the corrections start small, dip negative around index 19 and 20, and keep easing toward the gap.

Now I'm checking how the curvature carries past the edge of the narrow bump, where the correction is still about -0.016 and the extension keeps bending downward into the region beyond.

Now I'm checking how the curvature carries past the edge, since the outside values aren't just a simple ramp; the kink and the parabolic tail combine there.

Now I'm working out the edge value from the smoothed kink: the curvature term reduces the value right at the boundary by about half of a times c, so the total there becomes the slope-driven part plus a times c over two.

I'm working out how the correction term changes as I move inside the edge: it starts at the full a·c in the interior, drops to about half at the boundary, and fades to zero far outside. I'm writing that blend as a weight h(z) that depends on the distance from the edge in units of σ, and I'm about to define the auxiliary function q(z) that captures it.

Now I'm working out how the correction term behaves at the edge: writing the total as the smoothed slope term plus a·c times a blend that is about one inside, one half at the boundary, and zero far outside.

Now I'm writing the correction term as a blend: inside the edge it's a·c times one minus a shape function q(z), outside it's a·c times q(z), and the slope part stays the same on both sides. I'm computing q at a few distances from the edge, starting from about 0.5 right at the boundary and dropping off as I move away.

Now I'm working out the correction near the edges for the points where the curvature is largest, B2 and A, along with the smaller corrections at B1, D2, C1, C2, and D1.

Now I'm checking whether the boundary correction should be applied in regions C, D, and E, where the curvature is small, and I'm deciding to skip it there while keeping it for A and B, where the curvature is larger.

Now I'm working out how the gap between the two narrow bumps behaves: the edge curvature at A is positive, so the extension there curves upward, and the corrections at both sides add to the outside values instead of subtracting.

Now I'm tabulating the q function at small distances from the edge, starting near 0.5 at the boundary and dropping as I move away from it.

Now I'm tabulating the q function at larger distances from the edge, where it falls from about 0.14 near 0.7 down to roughly 0.01 at 1.8 and below 0.006 by 2.

Now I'm working through the edge-region values for the narrow bump near index 108, tracking distances on both sides and the scaled slope terms at each step.

Now I'm evaluating the diffusion weights at t=0.3 for the points just inside the edge, where the values are still dominated by the smoothed slope term.

Now I'm tabulating the diffusion weights at t=0.4 for the points around the gap edge, where the values still mostly reflect the smoothed slope term.

Now I'm tabulating the diffusion-weighted values at t=0.5 for the points around the gap edge, where the smoothed slope term still dominates.

Now I'm tabulating the diffusion-weighted values at t=0.6 and t=0.7 for the points around the gap edge, starting with the first few distances where the smoothed slope term is still the main contributor.

Now I'm tabulating the diffusion-weighted values at t=0.8 for the points around the gap edge, where the smoothed slope term still dominates.

Now I'm tabulating the diffusion-weighted values at t=0.9 for the points around the gap edge, starting with the nearer distances where the smoothed slope term still carries most of the weight.

Now I'm tabulating the remaining diffusion weights at t=1 for the points around the gap edge, starting with the nearer distances where the smoothed slope term still carries most of the weight.

Now I'm setting up the edge distances for the narrow bump at A, with the slope and curvature values that go with it, and I'm about to work out its inside points.

Now I'm laying out the edge distances for the bumps at A, B1, and B2: the inside and outside points for each, along with their slope and curvature values.

Now I'm working out the outside and inside contributions for the narrow bump at A, using its small slope and kink correction to get each point's value.

Now I'm computing the scaled slope and correction values for the B2 bump at each time step, starting with the first few.

I'm now setting up the comparison for the A and B1 bumps, which have small slopes, so their kink corrections stay modest. For the inside points I'm using each point's own curvature scaled by one minus the shape weight, and for the outside points the edge curvature scaled by the weight, then I'll work through each time step in order.

Now I'm working the edge contributions at t=0.1 for the points near the A and B1 edges, tracking the shape weights at each distance.

Now I'm working through the interior points at t=0.1, adding the small diffusion and edge corrections to each value in turn.

Now I'm working through the edge values for the points from 113 to 120, combining each point's smoothed slope term with its small correction and dividing by the growth factor, so the values climb toward the middle of the bump.

Now I'm stepping through the values at t=0.1 for the points around index 121 to 1, dividing each smoothed term by its growth factor as I go.

Now I'm working through the edge contributions for the narrow bump at A, combining each point's small slope term and kink correction to get its value at t=0.1.

Now I'm working through the outer points near the edges, where the edge contributions are small and each correction is tiny.

Now I'm stepping through the values at t=0.1 for the points from index 13 onward, adding each point's diffusion term and small edge correction, then dividing by the growth factor.

Now I'm going through the values for the points from 18 to 23, combining each point's smoothed term with its small edge correction and dividing by the growth factor, which brings the values down toward the gap.

Now I'm moving to the next time step, t=0.2, and I'm resetting the scale and edge-weight values for that step before checking the nearby points.

Now I'm working out the distances for the A and B1 edges at t=0.2, with their growth and q weights, and the same for the B2 points.

Now I'm checking the t=0.2 values for the points near the gap, where the edge contributions are still small and each point's diffusion term is adding to its value.

Now I'm working through the t=0.2 values for the interior points from 112 to 119, where each smoothed term and small edge correction is divided by the growth factor, so the values are starting to level off.

Now I'm working through the values at t=0.2 for the points from 120 down to 127 and onward to index 0, dividing each smoothed term by its growth factor so the values keep easing toward the gap.

Now I'm working through the edge points at t=0.2 for the A and B1 bumps, dividing each smoothed term by its growth factor as the values ease toward the gap.

Still working through the edge values at t=0.2 for the A and B1 bumps, dividing each smoothed term by its growth factor as the points move toward the gap.

Now I'm working out the edge points at t=0.2 for the B1 bump, and the next few interior values, dividing each smoothed term by its growth factor.

Still working through the per-point values near the bump edges, dividing each smoothed term by its growth factor as the numbers climb toward the gap.

Now I'm finishing the edge values for the points from 22 down to 25, combining the diffusion terms with their small corrections and dividing by the growth factor.

Now I'm working through the remaining points near the edges at t=0.2, where the corrections are tiny and the values are close to zero. Next I'm setting up the distances for the t=0.3 step, using the same edge weights for the A and B1 bumps.

Now I'm checking the t=0.3 distances for the B2 bump and the edge values near 108 and 109, where the contributions are getting larger as the front moves in.

Now I'm running the per-point values for the final stretch of t=0.3, working through the points from 104 up to 113 and dividing each smoothed term by its growth factor as the numbers climb toward the gap.

Now I'm working through the values for the points from 114 to 122, dividing each smoothed term by its growth factor as the numbers climb toward the gap.

Now I'm working out the values for the points from 126 down to index 2, with the edge contributions from A and B1 folded in and each result divided by its growth factor as the numbers move toward the gap.

Now I'm working the edge values at t=0.3 for the points near index 6, combining the slope and diffusion terms and dividing by the growth factor.

Now I'm working out the edge values for the points near index 7 through 10, where the A and B1 contributions are small and each value is divided by its growth factor.

Now I'm working out the values for the points at the edge of the bump, combining each smoothed term with its small corrections and dividing by the growth factor.

Now I'm checking the edge values for the points around index 15 to 20, combining each smoothed term with its small corrections and dividing by the growth factor, where the numbers rise toward the gap.

Now I'm working out the value at index 24 for t=0.3, combining the B2 and edge terms and dividing by the growth factor.

Now I'm finishing the edge values for the outer points at t=0.3, where the corrections are tiny. Next I'm setting up the t=0.4 step, working out the distances and growth weights for the bumps on either side.

Now I'm setting up the edge weights for the B2 bump at t=0.4, working through the distances and growth factors for each point near the gap.

Now I'm working through the values for the points from 104 to 108 at t=0.4, dividing each smoothed term by its growth factor as the numbers climb toward the gap.

Now I'm working through the values for the points from 109 to 116, dividing each smoothed term by its growth factor as the numbers climb toward the gap.

Now I'm working through the t=0.4 values for the right-hand points, dividing each smoothed term by its growth factor as the numbers continue to rise toward the gap.

Still working through the edge points near the gap at t=0.4, combining each term with its small corrections and dividing by the growth factor. Now I'm moving on to the points from index 0 to 3, where the A and B1 contributions are starting to fade.

Now I'm working through the next few points near the left edge at t=0.4, combining the diffusion and growth terms and dividing by the growth factor, where the values are getting smaller as they move away from the gap.

Now I'm working out the weights for the points near index 8 through 10, where the A and B1 contributions are getting small and each value gets divided by its growth factor.

Now I'm working out the edge values for the points from 11 to 15, with the A and B1 contributions folded in and each result divided by its growth factor.

Now I'm working through the values for the points from 16 to 21, combining each smoothed term with its small corrections and dividing by the growth factor as the numbers climb toward the gap.

Now I'm working out the edge values for the points from 22 down to 25, combining the diffusion terms with their small corrections and dividing by the growth factor.

Now I'm working out the t=0.5 step, setting the spread and growth constants and the distances for the bumps on either side.

Now I'm setting the spread and weights for the B2 bump at t=0.5, working through the distances to each point near the gap.

Now I'm working out the t=0.5 values for the outer points, with the bump contributions and their growth factors.

Now I'm working through the values for the points from 103 to 113 at t=0.5, dividing each smoothed term by its growth factor as the numbers climb toward the gap.

Now I'm working out the values for the points from 108 to 121, dividing each smoothed term by its growth factor as the numbers climb toward the gap.

Now I'm checking the edge values for the points from 122 down to index 1, dividing each smoothed term by its growth factor as the numbers move toward the gap.

Still working through the edge values for the points near the left of the bump, dividing each term by its growth factor as the numbers drop toward the edge.

Now I'm checking the weights for the points just left of the bump, where the A and B1 contributions are shrinking and each value gets divided by its growth factor.

Still working through the edge values at t=0.5, dividing each weighted term by its growth factor as the numbers fall off toward the bump. Now I'm turning to the near-left points around index 9 through 12, where the remaining contributions are small and each value gets divided by its growth factor.

Now I'm finishing the weighted sums for the points around the gap, dividing each by its growth factor as I go. I'm also starting on the point at index 17, where the B2 bump's contribution comes into play.

Still working through the values for indices 18 to 21 near the gap, combining the smoothed terms with their small corrections and dividing each by its growth factor as the numbers fall off.

Now I'm working through the values for the outer points at t=0.5, combining the bump contributions with their growth factors as the numbers fall off toward the edge.

Now I'm setting the t=0.6 constants and working out the edge weights for the bumps at the outer points, where the contributions are getting small.

Now I'm working through the coefficients for the t=0.6 step, matching each point's growth factor and spread against the bump distances.

Now I'm working out the t=0.6 values for the outer points, with the bump contributions and their growth factors, and tallying the left-side edge terms.

Now I'm working the diffusion values for points 102 through 110 at t=0.6, dividing each smoothed term by its growth factor as the numbers climb toward the gap.

Now I'm working through the next set of points, from 112 to 119, combining each smoothed term with its small corrections and dividing by the growth factor as the values climb toward the gap.

Now I'm finishing the edge values from 120 through 127, dividing each smoothed term by its growth factor as the numbers fall off toward the left edge.

Now I'm working through the edge values for the leftmost points, combining the remaining diffusion and growth terms and dividing each by its growth factor as the numbers drop toward the edge.

Still working through the edge values for the points on the left side, dividing each weighted sum by its growth factor as the numbers fall toward the edge.

Now I'm finishing the weights for the points just left of the gap, where the A and B1 contributions are small and each sum gets divided by its growth factor.

Now I'm working out the edge values for points 11 through 14, adding the A and B1 terms and dividing each sum by its growth factor.

Still working through the diffusion values for the points near the gap, dividing each weighted sum by its growth factor as the numbers drop off toward the edge.

Still working through the per-point values near the gap, combining the diffusion and growth terms for each point and dividing by its growth factor as the numbers fall off toward the edge.

Now I'm working out the near-left points at t=0.6, combining the bump contributions and dividing each by its growth factor as the values move toward the left edge.

Now I'm moving on to the next time step, t=0.7, working out the coefficients and the weights for the nearby points at each distance.

Now I'm working out the B2 bump weights at t=0.7, with each point's growth factor and spread computed against its distance from the bump.

Now I'm writing out the t=0.7 values for the points on either side of the gap, the smaller tail amounts near the edges, and a final tail entry at index 100.

Now I'm working through the remaining edge values and the rate-limit normalization, dividing each sum by its growth factor as the numbers climb toward the gap around index 111.

Now I'm working through the values for points 112 through 119 at t=0.6, dividing each smoothed sum by its growth factor as the numbers climb toward the gap.

Still computing the edge values at t=0.6, dividing each sum by its growth factor as the numbers fall toward the left edge.

Now I'm working the edge values for the points on the left, dividing each weighted sum by its growth factor as the numbers fall toward index 4.

Still working through the weighted sums for points 5 through 7, dividing each by its growth factor as the values fall toward the left edge.

Still working through the weighted sums for points 7 through 10, dividing each by its growth factor as the contributions from the nearby bumps shrink toward the left edge.

Now I'm working through the edge weights for points 11 through 13, adding the B1 and A terms and dividing each sum by its growth factor.

Still working through the per-point values near the gap, now at index 17 and moving on to 18 and 19 as the numbers keep dropping off.

Still working through the per-point values near the gap, now at index 22 with the numbers dropping off toward the left edge.

Still working through the per-point values near the gap, now at index 27 where the remaining bump contributions are tiny and each sum gets divided by its growth factor.

Now I'm setting up the t=0.8 step, working out the coefficients and the weights for the nearby points at each distance.

Now I'm setting the B2 bump weights for the t=0.8 step, with each point's growth factor and spread computed from its distance to the bump.

Now I'm checking the t=0.8 values for the points spread out toward the gap, dividing each weighted sum by its growth factor as the numbers drop off.

Now I'm finishing the small values at the far left of the gap, from index 100 up through 107, dividing each smoothed sum by its growth factor as the numbers climb toward the gap.

Still working through the per-point values near the gap, now at points 108 through 115, dividing each weighted sum by its growth factor as the numbers climb toward the edge.

Still working through the per-point values near the gap, now at points 116 through 123, dividing each weighted sum by its growth factor as the numbers climb and then fall away.

Still working through the edge values for the points on the left side, dividing each weighted sum by its growth factor as the numbers fall toward index 2.

Still working through the per-point values for the left side, now at points 3 through 5, dividing each weighted sum by its growth factor as the contributions from the bumps fall away toward the edge.

Still working through the weighted sums for points 6 through 9 near the left edge, dividing each by its growth factor as the contributions from the nearby bumps shrink.

Still working through the per-point values for the left side, now at points 10 through 12, dividing each weighted sum by its growth factor as the contributions from the nearby bumps shrink.

Still working through the per-point values near the gap, now at points 13 through 15, dividing each weighted sum by its growth factor as the numbers fall toward the left edge.

Still working through the per-point values near the gap, now at points 17 through 20, dividing each weighted sum by its growth factor as the bump contributions shift.

Still working through the per-point values near the gap, now at points 21 through 24 and dividing each weighted sum by its growth factor as the bump contributions fall away.

Still working through the per-point values near the gap, now at points 25 through 29, where the bump contributions are small and each weighted sum gets divided by its growth factor.

Still working through the numbers, now on the t=0.9 step: I'm setting the weights for the points on either side of the gap and dividing each sum by its growth factor.

Now I'm working out the B2 bump weights for the t=0.9 step, with each point's growth factor and spread set by its distance from that bump.

Now I'm working out the t=0.9 edge values for the points around 109 through 116, with the estimates tapering off toward the gap's right side.

Still working through the per-point values on the left of the gap, now at points 100 through 109, dividing each weighted sum by its growth factor as the numbers climb toward the edge.

Still working through the weighted sums for points 110 to 116 near the gap, dividing each by its growth factor as the values climb toward the edge.

Still working through the per-point values from 118 to 124, dividing each weighted sum by its growth factor as the numbers come down from the peak.

Still working through the per-point values on the far side of the gap, dividing each weighted sum by its growth factor as the values move from index 125 down toward index 2.

Still working through the per-point values at the left edge, now at points 3 through 6, dividing each weighted sum by its growth factor as the bump contributions fall away.

Still working through the weighted sums near the left edge, now at points 7 through 9, dividing each by its growth factor as the contributions from the nearby bumps shrink.

Still working through the per-point values near the edge, dividing each weighted sum by its growth factor as the numbers climb toward the gap.

Still working through the per-point values near the left edge, now at points 13 through 16, dividing each weighted sum by its growth factor as the contributions from the nearby bumps taper off.

Still working through the per-point values for points 17 through 20 near the gap, dividing each weighted sum by its growth factor as the bump contributions shift.

Still working through the per-point values near the gap, now at points 21 through 24, dividing each weighted sum by its growth factor as the bump contributions fall away.

Still working through the per-point values toward the far end of the left side, dividing each weighted sum by its growth factor as the contributions keep shrinking.

Now I'm working through the time-one step, with the edge and bump weights for the points around index 4 and 31, and dividing each sum by its growth factor as the values fall away.

Now I'm evaluating the time-one weights for the B2 bump, with the distance-based growth factors and decay terms for each point near index 4 and 31.

Now I'm computing the t=1.0 exponential weights for the A and B1 bumps, and checking the E1 values for points 109 through 115.

Still working through the per-point values near the left edge, now at points 100 through 107, dividing each weighted sum by its growth factor as the numbers climb toward the gap.

Still working through the per-point values for points 109 through 115, dividing each weighted sum by its growth factor as the values climb toward the edge.

Still working through the per-point values from 116 to 123, dividing each weighted sum by its growth factor as the numbers peak and start to come back down.

Still working through the per-point values at the far edge, now at points 125 down to index 1, dividing each weighted sum by its growth factor as the contributions keep tapering off.

Still working through the per-point values from index 2 to 5, dividing each weighted sum by its growth factor as the contributions from the nearby bumps fall away.

Still working through the weighted sums for the points near the left edge, dividing each by its growth factor as the contributions from the nearby bumps keep shrinking.

Still working through the per-point values from index 9 to 11, dividing each weighted sum by its growth factor as the bump contributions from A and B1 shift.

Still working through the per-point values at points 12 through 15, dividing each weighted sum by its growth factor as the contributions from the nearby bumps taper off.

Still working through the per-point values near the gap, now at points 16 through 19, dividing each weighted sum by its growth factor as the bump contributions keep shifting.

Still working through the per-point values from 20 to 23, dividing each weighted sum by its growth factor as the bump contributions keep falling away.

Still working through the per-point values from 24 to 28, dividing each weighted sum by its growth factor as the bump contributions shift and fall away.

Still checking the tail values for the far points, where the bump contributions taper off to small numbers.

Now I'm filling in the output arrays for each time step, using the computed values and leaving zeros where nothing is nonzero.

Still filling in the output arrays, now listing the computed values for points 43 through 85 at this time step.

Still filling in the output arrays at t=0.1, now listing values for points 86 through 127.

Still filling in the output arrays at t=0.2, now listing values for points 0 through 43 and leaving zeros where nothing is nonzero.

Still filling in the output arrays at t=0.2, now listing values for points 44 through 82.

Still filling in the output arrays at t=0.2, now listing the values for points 83 through 125 as they climb to a peak and start to fall.

Still filling in the output arrays at t=0.3, now listing the values for points 0 through 41.

Still filling in the output arrays at t=0.3, now listing the values for points 42 through 78 as the bump tails rise and fall.

Still filling in the output arrays at t=0.3, now listing values for points 79 through 118 as the bump tails rise, peak, and start to fall.

Still filling in the t=0.4 output arrays, now listing values for points 0 through 25 as the bump tails keep shifting.

Still filling in the t=0.4 output arrays, now listing the tail values for points 26 through 69 as they shrink toward zero.

Still filling in the t=0.4 output arrays, now listing the values for points 70 through 109 as the bump tails rise, peak, and start to fall.

Now I'm checking the t=0.4 values near index 87, where the small D2 tail contribution is the main thing that changes the number.

Now I'm writing out the t=0.5 values from point 0 onward, with the low-index entries climbing as the bumps spread.



I'm reading the user's PDE prediction request, but the note says a previous reply was halted by a safety classifier, so I shouldn't reproduce that content. Nothing above it is actually visible, so I can't tell what was withheld, and the request itself looks benign. I'll stay cautious and avoid repeating anything that was stopped.

I'm weighing whether to try the PDE prediction again, since I can't see what got flagged and the task itself looks benign. The note says not to reproduce the withheld content, so I'll hold off on regenerating it and just explain that I can't tell what was stopped.

