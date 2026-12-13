I'm checking whether diffusion matters here: at 2e-5 over 100 time units the diffusion length is about 0.045, which is small next to the 0.25 grid spacing, so I can treat each point as a well-mixed ODE. I'm starting to write out the reaction equation for A, with its cubic-like term and feed term, when the line cuts off.

I'm working through the nontrivial fixed points of the reaction system, solving for B with the quadratic and getting two roots, and I'm keeping the upper branch near B≈0.36. I'm now checking its stability with the Jacobian, which looks like it gives a trace near -0.07 and a positive determinant, so it's a stable spiral.

I'm reasoning about whether the diffusion term could create fine-scale spatial structure, like Turing patterns, or whether the sample points will simply settle into the damped oscillation toward the stable focus. I'm also wondering if some points might instead head to the trivial state A=1, B=0.

I'm checking whether points with B around 0.28 and A around 0.35 would fall back toward the trivial state, since there AB is below the 0.155 threshold. I'll linearize around the stable focus to get the decay rate and oscillation period, which come out near 0.036 and 105. The perturbations are up to about ±0.09, so nonlinear effects could still matter for points near the saddle.

I'm checking whether a point at B≈0.28 and v≈-0.08 could escape, so I'm working out the linear trajectory. The amplitude in A comes out about five times larger than the B perturbation, which means the nonlinear terms matter here and A can't be ignored.

I'm going to run a rough nonlinear integration of the ODE from a representative starting point, since tracing all 64 points by hand would be too heavy.

Next I'm stepping the midpoint method forward by 2 time units from A≈0.35, B≈0.28, which moves the point to about A≈0.42, B≈0.25.

I'm stepping the midpoint method forward again from about A≈0.47, B≈0.23 at t=4, getting a small further drift in A and a decrease in B.

Now I'm stepping the midpoint method forward once more and seeing B keep falling, so the point drifts toward the trivial state rather than settling at the focus. Since AB has dropped below the 0.155 threshold, it looks like this trajectory may escape to B→0, which would mean the system is bistable and some sample points will decay.

I'm treating the IC as a fixed point plus noise, and since the local average sits right at the fixed point (about A≈0.43, B≈0.365), fine-scale noise should be smoothed out by diffusion over the grid spacing, so the local ODE still applies.

I'm checking whether the fixed point is Turing-unstable by comparing the diffusion-weighted Jacobian against the threshold, and the inequality fails, so diffusion shouldn't produce spatial patterns here.

I'm leaning toward the view that the system relaxes to the homogeneous fixed point near (0.43, 0.36), since the Turing condition fails and diffusion won't build fine-scale patterns. I'm weighing whether to predict a damped approach with reduced amplitude, which looks like the safer guess given the uncertainty in the initial noise.

I'm thinking about the Gray-Scott parameter sets from The Well, where f=0.098 and k=0.057 is the "bubbles" regime, and wondering whether that pattern is holes of low B inside a high-B background.

I'm considering whether the bubble-regime pattern would be holes of trivial state inside the nontrivial background, which would put most sampled points back on the homogeneous state and make a damped approach toward the fixed point the most likely outcome.

I'm weighing a simpler predictor: the per-point linear solution scaled down by a diffusion factor that shrinks it over time, so at t=10 the values stay near the fixed point with modest deviations.

I'm estimating the linear deviation at t=10 by scaling the decay and rotation factors and applying them to the starting offsets.

I'm scaling the linear deviation at t=10 down by about 0.3, giving du ≈ -0.203u - 0.608v and dv ≈ 0.255u + 0.548v, and I'm tentatively thinking of using a smaller scale at t=20.

Now I'm scaling the deviations to estimate the state at t=10 for the first grid points, starting with the corner point where A comes out near 0.433 and B near 0.359.

Now I'm working through the deviation for the next grid points, computing the scaled values for i3 through i6 in that row.

Still working through the deviation values at t=10, now for the second row of the grid.

Now I'm computing the deviations at t=10 for the next grid points in this row, getting values that sit close to the fixed point.

Now I'm tallying the linear deviations at t=10 for the next row of grid points, with the A and B values for each column filling in.

Now I'm computing the deviations at t=10 for the remaining grid points in this row, taking the scaled linear values for A and B at each one.

Now I'm computing the deviations at t=10 for the next set of grid points, using the scaled linear model for each one.

Still working through the deviations at t=10, now filling in the last few grid points of this row.

Now I'm computing the deviations at t=10 for the remaining grid points in this row of the fixed-point estimate.

Still working through the deviations at t=10, now filling in the grid points for this row.

Now I'm computing the next stretch of grid points at t=10 for row j=5, working out the deviations for the first three columns.

Still working through the deviations at t=10, now filling in the remaining grid points of row j=5.

Still working through the deviations at t=10, now filling in the grid points for row j=6.

Still working through the deviations at t=10, now computing the values for the last row of grid points.

Still working through the deviations at t=10, now filling in the grid values for row j=7.

Still working through the deviations at t=10, now filling in the grid values for row j=7. I'm computing the last few points' A and B values, and then I plan to scale the deviations down for t=20.

Now I'm working out the values at t=20, taking 0.4 of each deviation from the fixed point and adding it back, starting with the first row of grid points.

Still working through the t=20 deviations, now filling in the B values and the remaining grid points in row j=1.

Still working through the t=20 deviations, now computing the rest of row j=3 and moving on to row j=2.

Still working through the t=20 deviations, now filling in the last rows of the grid for j=5 and j=4.

Still working through the t=20 deviations, now filling in the remaining grid values for rows j=5 and j=6.

Still working through the deviations at t=20, now settling the last rows and noting that from t=30 onward I'll just take the fixed point.

