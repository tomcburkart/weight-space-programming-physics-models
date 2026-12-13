I'm working out whether diffusion matters here: with such tiny diffusion coefficients over t=100, the spread is only about 0.045, which is small next to the grid spacing, so it should barely smear things at that scale. The finer structure of the initial random B field still looks like it could matter, though.

I'm checking for nontrivial uniform steady states and find none, since the maximum of A(1-A) is 0.25, which falls short of the required 0.2608. That leaves the local kinetics driving B toward zero, so any lasting spot pattern would have to come from diffusion, with a length scale near 0.018.

I'm comparing the worm-pattern regime against the spot and glider presets, and the timescale looks slow: a front moving roughly 0.1 over t=100. Without diffusion, the local kinetics are what I need to track, so I'm writing out how B grows where A is near 1 and depletes A as it does.

I'm weighing whether the local kinetics alone can sustain anything, and the lack of any nontrivial steady state suggests B decays without diffusion, so spots would only persist where diffusion holds them up. I'm thinking about the worm regime of this parameter set, where inside-worm values sit around 0.3 to 0.4 for both species and the background stays close to A=1. For points across the domain, I'll aim for a blend: places that start with high B may stay in worm regions, while low-B points likely remain near the background, unless worm growth over t=100, roughly 0.1 to 0.2 units, reaches them.

I'm settling on a rough heuristic for the outcome: where the initial B is high (around 0.2 or more), I expect B to stay near 0.25 to 0.3 with A dropping to about 0.45. Moderate-B points are harder to call, so I'd guess B near 0.15 and A near 0.7. Where B is small, A should stay around 0.95 to 1 with B creeping up slightly as the pattern spreads. The spots also seem to start on top of A=1, so A should fall quickly inside them, likely to roughly 0.4 to 0.5 within about ten time units.

I'm settling on a simple mapping of the predicted values by initial B: high-B points around A 0.45 and B 0.28, mid-range points at A 0.65 and B 0.18, and so on down to the low-B points near A 0.95. Over time I expect the low categories to drift slightly toward the middle, with an earlier transient around t=10.

I'm now setting per-class values over time: high-B points sit near A 0.48 and B 0.30 at t=10, and later settle at A 0.45 and B 0.28. Mid-range points start at A 0.68 and B 0.18, then move to about A 0.62 and B 0.20. The low-mid class begins around A 0.85 and B 0.07.

I'm now pinning down per-class values over time: high-B points near A 0.45 and B 0.28 throughout, mid-range points easing from A 0.68 to about 0.62 with B rising to 0.20, and the low-mid and low classes drifting toward the middle at slightly higher B.

Now I'm sorting the initial B values into classes, from high down to near zero, and filling in the grid row by row.

Now I'm sorting the remaining grid points into classes by initial B value and writing out the final pattern for each row.

I'm filling in the last rows of the grid, then writing out the predicted A and B values for each class at the ten time points.

