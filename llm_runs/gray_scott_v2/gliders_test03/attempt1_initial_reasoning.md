I'm checking the diffusion timescale: with a diffusivity of 1e-5 over a 0.25 grid spacing, smoothing takes about 6250 time units. The real question is whether the initial field has fine-scale noise, since that would get smoothed out fast, and I don't know that from the point samples alone.

I'm testing the ODE behavior for the B values: negative B decays back toward zero, and positive B only grows once it passes about 0.07, which is where the depletion term kicks in. Working through the steady states, the nontrivial one would need A(1-A) to equal about 0.33, which is above the 0.25 maximum, so the only homogeneous equilibrium is A=1, B=0.

I'm weighing whether the spatial patterns could persist even though the homogeneous ODE drives everything to A=1, B=0. The parameters look like the gliders regime, and at this coarse sampling I can't predict the evolution, so I'll settle for a rough ODE estimate with mild relaxation.

I'm working out the grid spacing as 1/64, which gives a diffusion time of about 12, so any fine noise should smooth out within roughly 10 to 20 time units. That would push the field toward a local mean, with B near zero and A near one. Since the gliders regime could still form patterns from local seeds, I'll predict a mild relaxation and keep the estimate rough.

I'm settling on a simple model where A relaxes toward 1 slowly at the feed rate, with the mean offset decaying that way, while the fine-scale part of A0 smooths out over about 8 time units. B is pulled toward zero by the decay term, so I'll write A as 1 plus a decaying offset.

I'm working out how B behaves at the larger values. With A near 1 and B around 0.2, the growth term outweighs the decay, so positive patches would grow while depleting A, though smoothing would spread them out.

I'm going to settle on a decay model: A drifts back toward 1 with a slow and a fast part, and B shrinks toward zero, roughly halving every ten time units, so after about t=30 I'll just call it A near 1 and B near 0.

I'm averaging the initial A values to estimate the mean, which I'm putting around 0.98, and treating the remaining offset as a slow decay toward 1. That gives a uniform A that creeps from about 0.983 at t=10 up to 0.995 at t=100, with a separate deviation term still to account for at the earliest times.

Still summing the row totals for the initial A field, which is feeding the mean estimate.

I'm finishing the row-sum check, which puts the mean of the initial A field near 0.988, so the offset from 1 is about 0.0116. I'm using that to set the uniform mean in A over time, creeping from about 0.990 at t=10 to about 0.997 at t=100. Next I'm writing A at t=10 as that mean plus a smaller share of the initial deviation, with B scaled down to about 0.15 of its starting value.

Next I'm working out the t=10 values of A, scaling the initial deviation by 0.3 and adding the mean, and I'll do the same for the first row of the grid.

Still working through the t=10 values for the remaining rows, scaling each initial A value by 0.3 and adding the mean.

Still computing the t=10 values of A across the grid, scaling each initial deviation by 0.3 and adding the mean.

I'm filling in the remaining t=10 values for the grid, applying the same scaling to each row and adding the mean to the B column as well.

Still filling in the t=20 values for the grid, applying the same scaling to each row.

Still filling in the t=20 values, applying the same scaling to each row.

Still filling in the t=20 B values across the grid, applying the same small scaling to each row.

