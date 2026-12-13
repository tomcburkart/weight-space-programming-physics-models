I'm reasoning that diffusion is negligible here, since over this time span it only spreads things about 0.045 against a grid spacing of 0.25. That means I can treat each point as a local ODE, though I'm unsure what the fine field looks like between the sample points.

I'm checking whether there are any real nontrivial steady states: setting the reaction terms to zero gives a quadratic in B with negative discriminant, so the only equilibrium is the trivial one at A=1, B=0. Pointwise, I'd expect everything to decay back there, though I'm considering whether brief excursions could happen. Now I'm turning to the negative-B case and the sign of dB/dt there.

For negative B, the sign of the reaction term pushes B back toward zero, so those points should decay quickly. I'm working through the rate for that case, and I'm also considering how the A equation changes as B shrinks.

I'm working through the decay of a negative-B point using a Bernoulli-type solution, and plugging in t=10 and t=20 for an initial value of 0.2 to see how fast it shrinks toward zero. Positive B values below the threshold of about 0.086 also look like they decay, more slowly near that boundary, while those above it grow.

I'm now looking at what happens after a positive-B point grows: B rises, A gets consumed, and then B should decay while A slowly recovers. A recovers on a timescale of roughly 34, so the A deviations decay only gradually. Since there are many points to check, I'll use a rough general approach: for small B, the Bernoulli-type expression gives the decay of each point.

I'm working through a simulation of a growing point, starting from A=1.0 and B=0.2, and estimating the first couple of time steps: B and A both change, with A dropping as B is consumed.

I'm stepping through the growing point with a step of 1: at t=7 A is about 0.557 and B about 0.501, with B still rising and A still falling.

Now I'm stepping the growing point forward through t=9 and t=10, where A keeps falling and B climbs before it starts to level off near 0.82.

I'm continuing the step-by-step integration of the growing point: at t=12 A is about 0.056 and B about 0.81, so B starts to dip while A sits near zero. By t=13 and t=14 B is falling, A has nearly stopped changing, and it settles around 0.046.

I'm estimating the net decay rate at several B values, and it's nearly zero around B=0.2 and 0.15, so that region looks like a near-stall before B drops off.

The ghost of the saddle-node looks like it sits near B≈0.17 with A≈0.51, so B should linger there for a long stretch. A should stay roughly quasi-steady, since its relaxation rate is fast compared with how slowly B moves.

I'm checking how long the passage through the near-ghost region around B≈0.17 and A≈0.5 might take, since the gap there is tiny and B barely moves.

I'm stepping the slow passage forward in steps of 2: at t=14 A is about 0.049 and B about 0.739, and B is falling slowly. By t=16 and t=18 B has dropped to roughly 0.6, with A creeping back up.

Now I'm stepping the slow passage forward again, estimating A and B at t=22, 24, and 26 with the quasi-steady approximation.

Now I'm stepping the slow passage forward at t=28 through t=34, where A creeps up to about 0.18 while B drifts down to roughly 0.29.

I'm continuing the step-by-step integration of the slow passage: at t=36 A is about 0.19 and B about 0.27, and by t=40 A has reached roughly 0.23 while B has dipped to about 0.24. The approach is still slow, but A keeps creeping upward and B keeps drifting down.

I'm stepping the slow passage forward at t=44 through t=48, where A keeps creeping up to about 0.31 while B drifts down to roughly 0.19.

I'm stepping through the slow passage at t=50 and t=52, where B keeps falling and A keeps rising, and by t=54 A is near 0.36. The ghost doesn't seem to slow things the way I expected: B drops while A climbs, so the quasi-steady assumption no longer holds.

Now I'm checking the trajectory at t=58 through t=62, where B keeps falling slowly to about 0.12 and A climbs toward 0.44. The fast-variable term stays small, so the rate of change barely shifts across these steps.

I'm stepping the numbers forward from t=64 to t=70, where A keeps climbing toward 0.5 and B keeps falling to about 0.09.

I'm tracing the trajectory from t=72 through t=78, where A climbs to about 0.6 while B falls to roughly 0.064, with the net decay rate of B still shrinking.

Now I'm checking the slow trajectory at t=80 through t=86, where A climbs toward 0.67 and B keeps falling to about 0.04, with the net decay rate shrinking each step.

Now I'm stepping the slow passage forward at t=88 through t=98, where A keeps climbing toward 0.76 while B falls to about 0.018, with the net decay rate of B still shrinking each step.

I'm stepping the trajectory forward to t=100, where A reaches about 0.775 and B falls to roughly 0.016. I'm also noting that the peak sits near t≈11 for the reference start, and that starting points with larger B ignite sooner, while those with A·B just above 0.086 take longer to take off.

I'm now checking whether the borderline starting points fizzle, since A drops as B grows and that can pull the effective threshold up. I'll go through the reference trajectory's values at each time, from t=0 out to t=30, and evaluate the borderline points one at a time.

Now I'm tabulating the reference trajectory's A and B values from t=30 through t=92, watching A climb and B fall as the excitation fades.

Now I'm extending the reference trajectory past t=100, where A is around 0.79 and B has dropped to about 0.008 by t=108, with the decay still slowing.

I'm now going through the full grid of starting points and computing A·B for each, starting with the first row where some of the B values are negative and the rest are small.

I'm going through the remaining grid points in the rows, checking which ones have a product AB above the ignition threshold. The borderline cases near 0.086 still need a closer look, since the falling A could pull them back below it.

I'm going through the remaining grid points in this row, checking which ones have a product AB above the ignition threshold. The borderline cases near 0.086 still need a closer look, since the falling A could pull them back below it.

Now I'm going through the remaining grid points in the latest rows, checking which ones have a product AB above the ignition threshold. Several cases sit just above the 0.086 line, and I still need to check whether their falling A pulls them back under it.

Now I'm going through the last few grid points in this row, sorting out which products are above the ignition threshold of 0.086 and which fall below it.

I'm testing the borderline starting point at A=0.868, B=0.147, where the product is just above the threshold. Its growth rate is small and A is pulling the other way, so I'm checking whether it ignites or fizzles.

Now I'm tracing the borderline case at A=0.868, B=0.147 forward in steps of two, where A falls and B grows, with the product AB rising from about 0.128 to 0.167 by t=10.

Now I'm running the borderline case at A=0.868, B=0.147 by hand: A keeps falling and B keeps growing, so the product AB climbs, but A is dropping fast, so I'm checking whether its ignition holds up against the reference trajectory.

I'm guessing the peak B lands around 0.6 for this borderline point, since its total of A and B falls short of the reference. After the peak it should decay much like the reference does from that level, so I'll keep stepping the numbers forward to t=20.

I'm working through the borderline starting points by hand, tracking A and B step by step. The trajectory at t=24 has B near 0.57 and A near 0.1, which lines up with the reference run at about t=18.7 plus a small offset. So the delayed ignition cases seem to follow the same post-peak decay as the reference, and the open question is which near-threshold points fizzle.

I'm running the marginal case at A=0.8903, B=0.1339 forward in steps of two, where B keeps growing and A keeps falling, so the product AB climbs from about 0.119 to 0.135 by t=6.

I'm checking the borderline cases with Euler steps, and the point at A=0.7669, B=0.1595 still ignites, though A falls as B grows and the product creeps up slowly. By t=6 it sits at about A=0.681 and B=0.202, with AB around 0.138, so it takes off with a delay.

Now I'm checking the borderline case at A=0.8298, B=0.1167, where the product is just under the threshold but A is dropping slowly while B grows, so the product keeps creeping up and it should ignite, only slowly.

I'm stepping the borderline case at A=0.8298, B=0.1167 forward to t=20 with Euler steps, where AB creeps from about 0.097 up to 0.108 while A drops and B grows, so it still ignites, only slowly.

I'm stepping the marginal case forward in steps of four, where B keeps growing and A keeps falling, so the product AB creeps up from about 0.112 to 0.129 by t=40.

I'm stepping the borderline case forward through t=52, where A falls to about 0.21 and B peaks near 0.41, so it's a lower peak than the reference run and the post-peak decay is what I still need to work out.

Now I'm hand-simulating the borderline case forward from t=52, where A is around 0.21 and B is near its peak of 0.41. B barely moves at first, then starts falling as A drops and the product AB dips below the threshold.

I'm extending the trajectory to t=100 and checking the borderline point against the reference run, which lines up with an offset of about 34 after t=80. The sensitivity here bothers me, so I'll treat these numbers as rough, and I'm moving on to the marginal fizzle candidates next.

I'm checking the fizzle candidate at A=1.0368, B=0.0864, where the product starts just above the threshold but A drops quickly, pulling AB back down toward 0.086. Stepping it forward, B barely moves while A falls, so the product dips under the line by about t=8.

I'm tracing the fizzle candidate forward in steps of six. A keeps falling and B barely moves, so the product AB slides from about 0.084 down to 0.076 by t=20, and by t=40 it's under the threshold at about 0.054. Near t=40 A starts to recover, which means this point can fizzle rather than ignite.

I'm working out the fizzle candidate's tail by hand, stepping B down toward a small value while A climbs back toward 1. Around t=50 to t=100 the product AB drops further under the threshold, so this point settles into decay rather than ignition.

I'm simulating the fizzle candidate at A=1.1628, B=0.0741 next, where A drops quickly and B barely moves, so the product AB falls from about 0.086 toward 0.081 over the first few time units.

I'm following the fizzle candidate at A=1.1628, B=0.0741 forward with coarse steps, where A drops toward 1 while B barely changes, so the product AB decays and B drifts down to about 0.062 by t=20.

I'm stepping the fizzle candidate's B value forward from t=30 to t=90, where A recovers toward 1 and B decays toward zero, so the product falls away and the point settles into decay.

Now I'm tracing the marginal case at A=1.1848, B=0.0751, where A falls fast and B barely moves, so the product AB slides from about 0.089 down to 0.073 by t=20.

Now I'm working through the remaining sample points by hand, tracking B and A at intervals out to t=100. For the case starting at A=0.8724, B=0.0828, B decays slowly while A recovers, so the product AB falls toward 0.06 by about t=10, and I'm still stepping its later values forward.

I'm stepping the case at A=0.8455, B=0.0677 forward, where the product AB is about 0.057 and B decays slowly while A recovers toward 1.

I'm running the sample points forward with coarse steps, where for the case at A=.8455, B=.0677 the product falls off and B decays toward zero while A recovers. Next I'm checking the case at A=1.0281, B=.0542, where AB starts near .056 and the decay rate is around .03.

I'm running the remaining fizzle candidates forward with coarse steps, and the product AB keeps falling away as B decays toward zero while A drifts back toward 1. The last case, at A=1.0459, B=0.0566, follows the same pattern, so by t=20 it is decaying rather than igniting.

I'm stepping the fizzle candidate at A=0.9856, B=0.0456 forward, where B decays from about 0.029 at t=10 and A recovers toward 1, so the product falls to near zero by t=80.

I'm working through the smaller-B cases now, where the decay rate is roughly 0.08 and B falls by about a factor of 0.45 every ten time units, so it is essentially gone by t=50. For those two points A climbs back toward 1 at the slow rate of 0.029 per unit, which puts one near 0.92 and the other near 0.96 by t=40.

I'm working out the decay of the small-B points, where the decay factor is roughly 0.42 every ten time units, so the values fall away and the A values drift back toward 1. For the negative-B cases I'm switching to an explicit formula for B that depends on the starting value and the current A.

Now I'm working out the negative-B points with a closed-form decay formula, using a rough average for A, and estimating how far each one has fallen by t=10, 20, and beyond.

I'm listing the starting values for the negative-B points, each with its own u0 and A, so I can apply the decay formula to every one.

I'm listing the starting values for the remaining negative-B points, each with its own A, so I can apply the decay formula to them as well.

Now I'm working through the negative-B points one at a time, using a closed-form decay formula with A taken as a rough average, starting with the one at u0=0.116 and estimating its value at t=10 and t=20.

Now I'm working out the decay for the remaining negative-B point at u0=0.0529, estimating its value at t=10 and t=20 with the same closed-form approach.

I'm working out the decay for the negative-B point at u0=0.1457, using the same closed-form formula with A near 0.97, so B falls to about 0.032 by t=10 and keeps dropping toward 0.002 by t=40.

I'm computing the decay values for the next negative-B point, using the same closed-form formula with A around 0.85, and the values drop to about 0.034 by t=10 and keep falling toward zero.

I'm working through the decay of the negative-B point at u0=0.1862, estimating its value at t=10 through t=50 with the closed-form formula and A near 0.92, so it falls to about 0.037 by t=10 and keeps shrinking toward zero.

I'm computing the decay for the small negative-B point at u0=0.0086, where the closed-form value drops to about 0.0035 at t=10 and is essentially gone by t=50. Next I'm moving on to the point at u0=0.0284, starting its decay estimate at t=10 with the same formula.

I'm working out the decay for the negative-B points at the next values, using the same closed-form formula with A near 0.92, so the first one falls to about 0.004 by t=10 and keeps shrinking toward zero.

I'm working through the r2i6 case with u0=0.1581 and A near 1, using the closed-form decay to get B down to about 0.032 at t=10, 0.011 at t=20, and 0.004 by t=30, falling to near zero by t=70.

I'm working out the decay for the negative-B point at u0=0.0697, stepping its value forward from t=10 to t=100 so it falls to essentially nothing by the end. Then I'm moving on to the point at u0=0.2003 and starting its estimate at t=10 and t=20.

Still working through the decay values for the remaining negative-B points, estimating each one at t=10 through t=100.

Still working through the decay for the r3i6 point and the next one, r4i0, using the same closed-form formula with A near 1, so the values fall away toward zero by t=100.

Still working through the decay of the remaining negative-B point at u0=0.2036 and the next one, r4i4, estimating values from t=10 to t=100 so they fall toward zero.

I'm finishing the decay values for the point at u0=0.0458, estimating its value from t=10 down to t=100 so it nearly vanishes by the end. Then I'm moving on to the last point at u0=0.0219 and starting its estimate at t=10.

I'm working through the decay estimates for the r5i1 point at u0=0.1307, getting about 0.030 at t=10 and 0.011 at t=20, and it falls to near zero by t=80. Then I'm starting the r5i2 point at u0=0.0327, estimating its early values at t=10 and t=20.

Still working through the decay estimates for the r5i4 point, stepping its value from t=10 down to t=100 so it nearly vanishes by the end. Then I'm starting the r5i6 point.

I'm going through the decay estimates for the r5i6 point at u0=0.2136, which comes out to about 0.039 at t=10 and 0.013 at t=20, falling to near zero by t=100. Then I'm starting the r5i7 point at u0=0.2162 and beginning its estimates at t=10.

Now I'm working through the decay for the r6i3 point at u0=0.0656, estimating its value from t=10 down to t=100 so it nearly vanishes by the end, and then I'm starting on the r6i4 point.

Now I'm working through the decay for the r7i0 point at u0=0.217, stepping its estimate forward from t=10 to t=60 so it keeps falling toward zero.

Still working through the decay estimates for the remaining points, using the same closed-form formula, so the values fall toward zero by t=100.

Still working through the decay for the last few points, estimating each one's value from t=10 out to t=100 so they fall toward zero.

I'm estimating the remaining terms of the decay correction, weighing how fast the consumption integral of u squared drops off early on, and checking the size of that early value against the rest.

I'm estimating how much the early consumption term reduces A: integrating u squared over the first stretch gives roughly 0.1, so A drops by about 0.1 times its value early on before decaying.

I'm estimating how the early consumption term shrinks A: the integral of u squared for the u0=0.2 case comes out around 0.105, much smaller than a linear decay estimate would give, so I'm checking how that integral scales with u0 by working through the u0=0.1 case.

I'm estimating the early consumption correction: the integral of u squared for u0=0.1 comes out near 0.035, and for u0=0.2 it's about 0.105, so the drop in A is roughly A0 times that integral, applied early and then decaying with the same exponential rate.

I'm estimating the early consumption correction, using the integral of u squared to scale how much it lowers A, and then applying the e^{-0.029t} decay to get A at each time step. I'll use a lookup of decay factors at t=10 through t=100 and a small table of integrals for the starting u values.

I'm going through the effective deviation for each negative-B point, adjusting each starting value by the early consumption correction. For r0i0 that gives about -0.0425, for r0i2 about -0.0135, and for r0i4 about -0.115, and I'm now starting the estimate for r0i7.

I'm computing the effective deviation for each remaining negative point by subtracting a consumption correction from its starting offset from 1, and I've got values ranging from about -0.06 to -0.26 so far.

Still working through the effective deviations for the remaining points, subtracting the consumption correction from each starting offset, and the values stay negative for most of them.

Now I'm computing the consumption correction I for the remaining points, which gives values around 0.005 to 0.118, and then the effective deviations, with the next one at r7i1 starting from about 0.821.

I'm working out the effective deviation for the remaining positive small points, applying the same decay factors to each one.

I'm applying the same consumption-corrected decay to the small positive points, giving r0i1 a tiny bump above 1 that fades out, and r1i7 a drop to about 0.897 that recovers gradually toward 1 by t=100. For r6i6 I'm stepping its value forward from about 0.926 at t=10 to 0.959 at t=30.

Now I'm moving on to the points that are excited, listing their starting values and the products AB for each one.

Now I'm computing the effective deviations for the excited points, listing each starting value and the product AB, and I'm working through the next few entries in that list.

Now I'm checking how the excited points ignite: for r0i6, A starts falling at roughly -0.023 per unit time while B begins to grow, so AB climbs over the first few steps.

I'm mapping the ignition points onto the reference trajectory: for each one I need an offset so that its local state lines up with the reference at a later time. The starting A value sets how high the peak gets, so the lower-A points peak lower, and the post-peak behavior then differs from the reference case.

I'm fitting each excited point to the reference trajectory by picking an ignition offset, since points with lower starting A peak lower and then settle differently. I'll estimate the peak heights from the rough conservation of A+B, which drops from about 1.2 to 0.91 for the reference case but less for the others, and I'll accept that this won't be precise.

I'm going to treat each excited point by when its B first reaches about 0.3, with A at that moment, and use the reference trajectory shifted by that difference. Lower starting A means a lower peak, so the shape after ignition won't match the reference exactly; I'll accept that error and adjust the early part of the curve where needed.

I'm working out how to line up each igniting point with the reference trajectory. The idea is to take the time when B first reaches about 0.3, subtract the reference's own crossing time, and then correct for how low A is at that moment, since lower A means a lower peak and an earlier join to the reference curve.

I'm now going through the excited points that are already igniting, starting with the ones that have high B and A, and planning to simulate each one forward until B reaches about 0.3.

I'm checking the ignition timing for the high-B, high-A points, starting with r4i3: its B reaches about 0.3 around t≈1.2 with A near 1.05. Since higher starting A means a higher peak, I'm adjusting the reference offset for that, which pushes the correction in the opposite direction from what I first assumed, so I need to recheck the sign.

Now I'm working out the offset for r4i3 and the similar case r7i3, which ignite to about B=0.3 around t≈1.1–1.2 with A still near 1.05, so higher starting A means a higher peak and I'm shifting them later along the reference curve. Next I'm starting the first-step estimate for r6i0, where A drops at about -0.0685 per unit time while B grows.

Working through the next few excited points by integrating forward until each one's B crosses about 0.3, so I can read off its ignition time and A at that moment. For r6i0 that lands around t≈1.5 with A near 1.1, for r5i0 around t≈1.7 with A near 1.03, and I'm now starting on r2i7.

I'm running the numbers for r2i2 now, starting from its offset and its rate of change for A and B.

Now I'm estimating the offset for r4i6 by stepping its state forward, starting from A≈1.14 and B≈0.20, and I'm checking where it lands by t=2.

I'm settling on offsets for the high-B points, which come out near zero for r7i2 since it already sits close to the reference curve. Next I'm turning to the mid-range points, starting with r1i5.

I'm estimating the ignition timing for the mid-range points now, starting with r1i5: its B reaches about 0.3 around t≈5.7 with A near 0.89, so I'm working out the offset from that crossing time.

I'm working out the ignition offset for r2i0: its B reaches about 0.3 near t≈3.2 with A around 0.67, so the offset comes out to roughly -2.5 after the same correction I've been applying to the lower-A points.

Now I'm stepping the low-starting-A point r1i4 forward in time: its B is about 0.19 and A about 0.79, and by t=6 A has dropped to roughly 0.63 while B reaches about 0.29.

Now I'm checking the third point, r3i3, which starts at A≈0.94 and B≈0.17, and stepping it forward to see where its B crosses about 0.3.

I'm estimating the next step for r0i5: from A≈0.86 and B≈0.17, I'm stepping forward and tracking where B crosses about 0.3, which should land near t≈6.5 with A around 0.70.

I'm stepping r4i5 forward from A≈0.80 and B≈0.18, tracking how B climbs while A falls, and I'll check where it reaches about 0.3.

I'm stepping r7i4 forward from A≈1.19 and B≈0.15, tracking how its B climbs and A falls through t=2 and t=4, and I'm continuing that integration to t=5.

I'm stepping r0i6 forward from A≈1.22 and B≈0.12, tracking how its B climbs and A falls through t=4 and t=6.

I'm working through the offsets for r0i6 and r0i3 by stepping each forward in time, and I'm checking where B crosses about 0.3 to get their ignition times.

I'm working through the remaining points' ignition offsets, using the same stepping method, and r0i3 lands at about t≈12.65 with A near 0.75, which gives an offset of roughly 8.0.

I'm running the same forward stepping for r3i2, starting from A≈0.89 and B≈0.14, and tracking its B as it climbs past 0.3 to get its ignition point.

I'm stepping r5i5 forward from A≈0.89 and B≈0.15, tracking where its B crosses about 0.3 as A falls.

I'm running the forward integration for r5i5 and checking where its B reaches about 0.3 as A keeps falling, which puts its offset at roughly 9.

I caught an error: the trajectory I had been stepping was for r6i5 (A=0.8903, B=0.1339), not r5i5, so its offset is about 9. The actual r5i5 starts higher in B (0.149) at nearly the same A, which puts its ignition slightly ahead of r3i2, at roughly 1.

I'm checking r5i3 next, stepping it forward from A≈0.77 and B≈0.16 to see how its B climbs while A falls.

Now I'm finishing the offset for r5i3, which crosses B≈0.3 around t≈13.1 with A near 0.52, and I'm moving on to the last point, r6i7.

I'm now going through the excited points one by one, using the reference curve to estimate their behaviour at later times, and I'll start with the first point, r4i3, which is where the offset calculation begins.

I'm applying the same lookup to the next batch of points: for r4i3 and r7i3 (offset about 0.5), I'm reading the reference curve at t+0.5 to get A and B at t = 10, 20, ..., 100, with the early peak at t=10 likely a bit higher because of the larger starting A.

I'm working through the remaining offsets and using the reference curve to tabulate values at t=10 through 100 for each point, starting with r6i0 and r5i0.

Now I'm tabulating the values for r2i7 at t=10 through 100 by reading the reference curve at a small offset, and I'm moving on to r2i2, where the starting A is lower than the reference suggests.

I'm realizing that r2i2's ignition A is higher than the reference value, so applying the correction would push its timing the wrong way. Near the peak, it makes more sense to use its own ignition offset without the correction, which puts t=10 at roughly the reference's t=12 point.

I'm now working out the late-time values for r2i2 by shifting the reference curve by its offset, reading off A and B at t=20 through 100, and the correction stays in place since these points sit past the peak.

I'm working out where r4i3 sits relative to the reference: it ignites earlier, so at t=10 it should match the reference around t≈12.4, just past the peak, with A near 0.05 and B near 0.80.

I'm correcting a sign error in how I map the reference curve: the time shift should be s = t + 3.6 − T, not the offset I'd been using, and I'm re-deriving the late-phase mapping for r6i1 from that.

I'm correcting a sign error in the mapping: the reference lookup should be s = t − offset, not t + offset, and I'm rechecking the offsets for the remaining points with that in mind.

I'm redoing the near-peak values for the fast igniters, using s = t + 3.6 − T, so r4i3 lands just past the peak at t=10 with A around 0.05 and B near 0.83. I'm then shifting it to the late-phase mapping with s = t − 0.46 to get its values at t=20 and t=30.

I'm working out the reference lookups for the remaining fast igniters, shifting the curve so each one sits near its ignition phase, and I'm tabulating their values at t=10 and the later sample times.

I'm tabulating the remaining fast-igniter values, r5i0 at t=10 through t=80 with its offset applied, and it's around t=90 that the B values start to flatten out.

Tabulating the late-time values for r2i7 at t=20 through 100 with its small offset applied, then moving on to r2i2, where I'm shifting the reference curve the other way since it ignites later.

I'm checking the late-time values for r4i6, starting with t=20 and t=30 by shifting the reference curve by its offset.

Now I'm tabulating the remaining fast igniters, r7i2 and r1i5, reading the reference curve at the shifted times.

I'm working out the late-time values for r1i5 by shifting the reference curve back by its offset, reading off A and B from t=20 through 100, and I'm about to start on r2i0, which ignites with a lower A.

I'm simulating r2i0 directly from its own ignition point, starting at A≈0.667 and B≈0.30, since its lower A means its peak will come out lower than the reference. Stepping it forward a few time units, B climbs from about 0.33 to 0.47 while A falls from about 0.62 to 0.42.

Still tabulating the fast igniters' trajectories, now working through r2i0 by stepping its own ODE from its lower ignition point, since its peak will come out lower than the reference's.

I'm working through the offset for r2i0, stepping its own ODE forward from the lower ignition point until it lines up with the reference curve. Once it joins, I'm shifting the reference lookup by about three time units and reading off A and B at the sample times from t=20 onward.

I'm estimating r1i4's trajectory by analogy with r2i0, since it starts from a lower A and should peak a bit lower and later, so at t=10 I expect A to sit around 0.41 with B near 0.43.

I'm working out the values for r3i3: it ignites at A≈0.72, so at t=10 it sits about 3.45 units past ignition, and I estimate A near 0.50 and B near 0.48.

I'm applying the late-phase offset of 1.55 to r0i5 and reading the reference curve at each sample time from t=20 through 100. For its early peak, I'm estimating A near 0.51 and B near 0.39 at t=10.

I'm working through the late-phase values for each point using the reference curve, with the offsets applied, and I'm about to set up r4i5, which ignites at an A around 0.595.

I'm working out the late-phase values for r1i4 and the fast igniters, then moving on to the next point, r7i4, which ignites with its own offset.

Next I'm tabulating r7i4's values, with late offset 3.9 applied, from t=20 through 100. Then I'm starting r0i6 at t=10, where it's still pre-ignition with A around 0.91 and B near 0.26, and I'll set its late-phase offset of 7.8.

Now I'm checking the late-time values for r0i3, reading the reference curve at each sample time from t=20 through 100 with its offset applied.

I'm working out the r3i2 late-phase values, with a lower A than the reference, so its peak should come out a bit lower, and I'm setting up the time shift of 6.7 to read the curve at each sample time.

Now I'm working out the late-phase values for r6i5, shifting the reference curve so it lines up with the ignition timing, and tabulating A and B from t=30 through 100.

I'm working through the late-phase values for r5i5, which ignites with a lower A, so I'm estimating its early point at t=10 and setting up the late offset.

I'm finishing the late-phase lookups for r3i3 and r0i5, then moving to r4i5 and r6i1, and I'm reading off A and B at t=30 through 100 with each point's offset applied.

I'm working out the trajectory for r5i3, which ignites at A≈0.517, so its peak will come out lower than the reference. Stepping its own ODE forward from t=13.1, A is falling to about 0.38 while B climbs toward 0.39 by t=17.

I'm estimating the r5i3 trajectory by stepping its own ODE forward, and the A and B values are drifting as expected. I'm now checking the local values at t=23 against the reference curve to see how far I need to shift the late-phase offset.

I'm working the late-phase offset out from the trajectory: stepping r5i3's own ODE forward, B peaks near 0.49 around t=23 and then decays, which lines up with the reference curve at a shift of about 5.5 time units.

I'm working through the late-phase values for r4i5 and r6i7, reading the reference curve at each sample time with the offset applied. For r6i7 I'm stepping its own ODE directly from t=10 and tracking A and B as they move through t=50.

Now I'm compiling the late-phase values for each point into one grid, going through the per-point lists for each time step from t=10 to t=100.

Now I'm filling in the per-point values for the grid, tabulating each point's A and B across the sample times from t=10 to t=100.

I'm tabulating each point's A and B across the sample times, filling in the grid row by row. For the first row I'm working through the per-time values for one point, then the next, carrying the same rounding as before. The last stretch is r0i5's early values, where I'm estimating A near 0.51 and B near 0.39 at t=10.

Now I'm filling in the grid for the next few points, entering each one's A and B values at t=20 through 100, with r0i5's sample values and the r0i6 trajectory, and starting the per-point entries for i7.

Now I'm filling in the grid for the remaining points in this row, still working through the per-time values for each one.

Now I'm filling in the remaining grid values for the points in row 1, tabulating the A and B values from t=10 through 50 for each one.

Filling in the grid row 2, I'm reading off r2i0's A and B values at t=10 through t=30.

Still tabulating the grid values, now moving into the per-time entries for the next point.

I'm filling in the grid for the remaining points in this row, reading off the A and B values at each sample time from t=10 through 100.

Now I'm filling in the grid for the last few points, entering the A and B values for each sample time, and starting the row 3 entries.

Now I'm filling in the grid for row 3, entering the A and B values for the first few points at each sample time.

Still filling in the grid, now tabulating the per-time values for the next few points.

Still tabulating the grid values, now moving into row 4 and the per-time entries for its first point.

Still filling in the grid, now tabulating the late-phase A and B values for the next few points in row 4.

Still tabulating the grid values, now filling in the remaining late-phase readings for this point.

Still tabulating the grid values, now filling in the late-phase readings for row 4 and moving into row 5's first point.

Still tabulating the grid values, now filling in the per-time readings for the r5 row.

Still tabulating the grid values, now filling in the late-phase readings for r5i3 and r5i5.

Now I'm filling in the remaining late-phase values for row 5, then moving into row 6 and starting on its first point.

Still tabulating the grid values, now filling in the row 6 entries for the remaining points.

Still tabulating the grid values, now filling in the row 6 entries for the remaining points.

Still tabulating the grid values, now filling in the per-time readings for the next point in row 7.

Still tabulating the grid values, now filling in the per-point readings for row 7.

Still tabulating the grid values, now filling in the late-phase readings for the r7 row.

Now I'm writing out the final values for the grid, with each point's late-phase A and B rounded to four decimals.

