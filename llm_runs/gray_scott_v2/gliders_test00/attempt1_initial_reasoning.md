I'm working through the dynamics with the given parameters, f=0.014 and k=0.054. The diffusion coefficients are tiny, so over t=100 the diffusion length is only about 0.045, well under the 0.25 grid spacing, which suggests diffusion barely matters between sample points.

Checking the fixed points again: setting the steady-state equations to zero gives A(1-A) = (f+k)²/f ≈ 0.33, which has no real solution since A(1-A) can't exceed 0.25. So the only homogeneous fixed point is A=1, B=0, and the pure ODE would decay to it. Any persistent spots would have to come from diffusion, which I'm not sure applies at this scale.

I'm weighing whether a typical glider-pattern average, roughly A near 0.85 and B near 0.1, would be a safer prediction than a pure local decay, since the pattern looks already developed and point-level values are hard to pin down.

I'm estimating how quickly the A field relaxes back after the glider passes, guessing that its deficit decays toward a mean level on a timescale of a few to ten units, since B will have moved away.

Now I'm settling on a mean-reverting model: A relaxes toward its average over roughly 30 time units, and B over about 8, since the gliders shift too fast for local values to hold. Next I'm summing the A values in each row to get the averages.

Now I'm adding up the A values row by row to get the average across the 64 grid points, which comes out to about 0.852.

Now I'm adding up the B values row by row, starting with row zero, which comes to about 0.325.

Now I'm estimating the B mean at about 0.08 and setting up time constants of 25 for A and 6 for B. Next I'm computing the decay factors for A at successive time points, starting at t=10.

Now I'm working out how A and B decay toward their means, using a time constant of 25 for A and 6 for B. B is effectively gone by t=30, so it's set to 0.08 from there. I'm computing the A deviations from 0.86 for each row of the grid.

Now I'm computing the deviations of A from its 0.86 mean for the remaining rows of the grid, tracking each point's offset.

Now I'm working out the A deviations at t=10, scaling each offset from the 0.86 mean by the decay factor.

Now I'm working out the deviations for the remaining rows of the A grid at t=10, scaling each offset from the mean by the decay factor.

Working out the deviations for the remaining rows of the A grid at t=10, scaling each offset from the mean by the decay factor.

Now I'm working out the A deviations at t=20 for the rest of the grid, scaling each offset by the shorter decay factor.

Still working out the A deviations at t=20 row by row, scaling each offset by the decay factor.

Still working out the A deviations at t=30, row by row, scaling each offset by the decay factor.

Still working out the A deviations at t=30, row by row, scaling each offset by the decay factor.

Still working out the A deviations at t=40, row by row, scaling each offset by the decay factor.

Still working out the A deviations at t=40, row by row, scaling each offset by the decay factor.

Still working out the A deviations at t=50, row by row, scaling each offset by the decay factor.

Still working out the A deviations at t=50, row by row, scaling each offset by the decay factor.

Still working out the A deviations at t=50, row by row, scaling each offset by the decay factor.

Still working out the A deviations at t=60, row by row, scaling each offset by the decay factor.

Still working out the A and B deviations at t=60, row by row, scaling each offset by the decay factor.

Still working out the A and B deviations at t=70, row by row, scaling each offset by the decay factor.

Still working out the A and B deviations at t=70, row by row, scaling each offset by the decay factor.

Still working out the A and B deviations at t=80, scaling each offset by the decay factor.

Still working out the A and B values at t=90, row by row, scaling each offset by the decay factor.

Still tallying the A values at t=100 across the remaining rows, with the B column running much lower.

Still tallying the A and B grid values at t=100, row by row, and starting to set up the B values at t=10 with their decay toward the mean.

Now I'm working out the B values at t=10 for each grid point, applying the same 0.189 decay toward the 0.08 mean, and the results are all close to the mean.

Still working out the B values at t=10 for the remaining rows, applying the same decay toward the 0.08 mean.

Still working out the B values at t=20 across the grid, scaling each offset from the 0.0771 mean by the decay factor.

Still tallying the B values at t=20 across the remaining rows, and the deviations settle to a common 0.08 by t≥30.

Now I'm wrapping up the decay calculations for the grid values, with the B values settling to the 0.08 mean by t≥30.

