I'm working out the dynamics: with the diffusion coefficient at 1e-5, over t=100 the diffusion length is about 0.045, well under the 0.25 grid spacing, so each point evolves nearly as a local ODE. Still, the small spots mean finer spatial structure matters, and I'm considering Gray-Scott patterns with these parameters on the domain [-1,1].

I'm checking the local dynamics: the homogeneous state A=1, B=0 is stable, and the quadratic for a nontrivial fixed point has negative discriminant, so the ODE should just relax to (1,0) unless spatial patterns sustain spots. Fine-scale structure (length scale around 0.013) means pointwise prediction is hard, so the best guess is probably a typical value.

I'm planning to nudge each point toward the pattern mean, since the spot cores with high B and low A should stay distinct for a while. Over t=100 the pattern moves only about 0.1, so the structure is only partly decorrelated by the end.

I'm settling on the mean values: B rising to about 0.10 and A to about 0.80, since the pattern may fill the domain over time. I also want to check the local coupling, where A and B should be anticorrelated, using a sample point with high B.

I'm checking the pointwise values, where the B-near-0.5 points with A near 1 don't fit the expected anticorrelation, probably because they sit on front edges. Then I'm setting up a relaxation toward the pattern mean with a decay time of about 30, and I'll compute the decay factors at each time step from t=10 to t=100.

Now I'm computing the deviation of each A value from the mean and planning to scale those deviations by the decay factors at each time step.

Now I'm computing the deviations for the B values at each grid point against a mean of 0.08, starting with the first row.

I'm computing the B deviations row by row against the 0.08 mean, and the spot-core values near 0.4 to 0.5 stand out against the rest.

Now I'm working through the decay arithmetic for the A values at the first time step, scaling each deviation from the 0.85 mean.

Now I'm applying the decay factors to the A deviations, scaling each one by the current time step and adding back the 0.85 mean, row by row.

Now I'm finishing the decay arithmetic for the B values at the first time step, scaling each deviation from the 0.08 mean.

Still computing the B values for the middle rows, applying the decay factor to each deviation from the 0.08 mean.

Now I'm applying the decay factor at t=50 to the remaining A and B deviations for the later rows, using the same mean offsets as before.

Now I'm finishing the decay arithmetic for the A values, scaling the remaining deviations by the 0.5134 factor and adding back the 0.85 mean, row by row.

Now I'm computing the B values at the decay factor 0.5134 for the remaining grid points, scaling each deviation from the 0.08 mean.

Still computing the B values at the decay factor 0.5134, scaling each remaining deviation from the 0.08 mean across the lower rows.

Still computing the A values at the e=0.3679 factor, working through the first few rows of deviations.

Still working through the decay arithmetic for the A values at e=0.3679, scaling the deviations row by row and adding back the 0.85 mean.

Still working through the A values at e=0.3679, scaling each deviation and adding back the 0.85 mean across the remaining rows.

Still computing the B values at the e=0.3679 factor, scaling each deviation from the 0.08 mean across the first few rows.

Still working through the B values at the e=0.3679 factor, scaling each deviation from the 0.08 mean for the last few rows.

Still working through the decay arithmetic for the A values at e=0.2636, scaling the deviations row by row and adding back the 0.85 mean.

Still working through the decay arithmetic for the A values at e=0.2636, scaling the remaining deviations in the lower rows and adding back the 0.85 mean.

Still computing the B values for the last rows, scaling each deviation from the 0.0589 mean.

Still computing the B values for the last rows, applying the 0.0589 decay factor to each deviation from the mean.

Still computing the B values at the 0.1889 factor, scaling each deviation from the 0.0589 mean.

Still working through the A and B deviations at the e=0.1889 factor, scaling each one from its mean across the remaining rows.

Still working through the B values at the e=0.1889 factor, scaling each deviation from the 0.0649 mean across the last rows.

Still filling in the B deviations from the 0.0649 mean, and the next rows are mostly the same small offsets with a few spot-core values standing out.

Now I'm computing the remaining A values at the e=0.1353 factor for the first few rows, scaling each deviation from the 0.85 mean.

Still working through the A values at e=0.1353, scaling each deviation and adding back the 0.85 mean across the next rows.

Still computing the A and B values at the e=0.1353 factor, scaling each deviation across the lower rows.

Still filling in the B values for the lower rows, applying the 0.0692 decay factor to each deviation from the mean.

Now I'm working through the decay arithmetic for the A and B values at the e=0.0970 factor, row by row against their means.

Now I'm working through the A and B values for the remaining rows of the grid at the decay factor 0.0970, scaling each deviation from its mean.

Still working through the decay arithmetic for the B values at the 0.0970 factor, scaling each deviation from its mean for the first rows.

Still filling in the B values for the first few rows, subtracting each deviation from the 0.0722 mean.

Still computing the grid values for the e=0.0695 factor, working through the A and B deviations row by row.

Still computing the e=0.0695 grid values for the remaining A and B rows, working through the deviations row by row.

Still filling in the A values for the last rows, scaling each deviation from the 0.85 mean.

Still filling in the B values at the e=0.0695 factor, subtracting each deviation from the 0.0744 mean across the first rows.

Still filling in the B values for the last rows, adjusting each deviation from the 0.0745 mean across the final row.

Still computing the A values at the e=0.0498 factor, working through the deviations row by row for the first few rows.

Still filling in the A values for the last rows at the e=0.0498 factor, scaling each deviation from the 0.85 mean.

Still computing the B values at the e=0.0498 factor, working through the deviations row by row for the first rows.

Still computing the B values for the last rows at the e=0.0498 factor, working through the deviations from the 0.076 mean.

Still working through the A values at e=0.0357, scaling each deviation from the 0.85 mean for the first few rows.

Still filling in the A and B grid values for the remaining rows at the e=0.0357 factor, scaling each deviation from its mean.

Still filling in the B values for the first rows at the e=0.0357 factor, subtracting each deviation from the 0.0771 mean.

Still filling in the last few B deviations for the e=0.0357 grid, subtracting each from the 0.0771 mean.

Still filling in the last B deviations for the e=0.0357 grid, subtracting each from the 0.0771 mean.

