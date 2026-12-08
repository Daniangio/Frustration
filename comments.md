align: let user decide 1) align all atoms 2) align all heavy-atoms 3) custom selection (using MDAnalysis selection, and give few examples in documentation and interactive script as well)

clustering: instead of K-means, we should use Dadapy density peak, you can look at https://github.com/limresgrp/PHASE for the correct dadapy branch to use for dadapy installation and usage. Clustering should happen in a space defined by user (all atoms, heavy atoms, invariants, selection, default is all heavy-atoms); this way we do not provide any number of clusters, and use the z hyperparam to 3 by default (user can change it in interactive console)

Basins for kinetic bottlenecks: use the clusters from density peak which work in high dimension as the basins, do not use ramachandran. We can have a side ramachandran plotting for the Alanine for visualization only

51. The deeper mathematical issue
I think this is the central thing you should take away from the repo.

Your current score is basically a function of trajectory geometry:
\[
F =
f(z_t,z_{t+\tau},
z_{t+1},\ldots,z_{t+\tau}).
\]
But a kinetic bottleneck is fundamentally about a conditional future distribution:
\[
P(\text{future basin}\mid x_t).
\]
Or more fundamentally the committor:
\[
q(x)
=
P(\text{reach B before A}\mid x).
\]
These are not equivalent.

High path inefficiency does not necessarily mean:
\[
q(x)\approx0.5.
\]
It could simply mean:
\[
x
\]
is a highly confined equilibrium point.
52. This suggests a better conceptual formulation
Instead of:
frustration = inefficient motion

I would consider:
frustration = mismatch between local motion and successful commitment

That suggests measuring things like:
\[
\text{attempt magnitude}
\times
\text{return probability}
\]
or
\[
\text{progress toward a remote region}
-
\text{probability of completing the transition}.
\]
That is much closer to kinetic frustration.
53. A simple mathematical example
Imagine a coordinate \(x\) with two basins:
\[
A \quad | \quad B
\]
and barrier at \(x=0\).

Inside \(A\), near \(x=-2\):
\[
x=-2\rightarrow -1.9\rightarrow -2.1\rightarrow -1.8
\]
This has high path inefficiency.

But it is not close to a transition.

Near the barrier:
\[
x=-0.3\rightarrow -0.1\rightarrow -0.25\rightarrow -0.05\rightarrow-0.2.
\]
This also has high inefficiency.

But now the reversals may represent actual attempts to cross the barrier.

The geometric metric cannot distinguish these.

A useful frustration statistic needs information about where the excursion is going, not only how much it wiggles.
54. Why this is actually good news for the project
The project isn't dead.

Quite the opposite.

The current benchmark has done something valuable:

It has shown that the naive observable is insufficient and identified why.

The logical next question becomes:
Can we construct a target-free statistic specifically for failed escape attempts, rather than generic inefficient local motion?

That is a much sharper hypothesis.
55. My strongest criticism of the current analysis
The repository is technically careful, but the conceptual target remains slightly underspecified.

The phrase “kinetic frustration” can mean several different things:
1. low escape probability;
2. high local return probability;
3. high barrier recrossing;
4. slow relaxation;
5. high memory;
6. poor directional persistence;
7. mismatch between local force and successful transition direction.
The current metric mainly measures #6/#2-ish behavior without explicitly defining which kinetic quantity it should approximate.

That's why the correlation with the slow reference can fail even if the intuition is partly correct.
56. The experiment I would do next
I would not jump to an MLP or OPES yet.

I'd use the existing trajectories and construct one very simple statistic:
Excursion-conditioned return frustration
For each state \(x_t\):
1. Define a local region around the current basin.
2. Detect excursions exceeding some radius \(r\).
3. Ask whether the system subsequently returns within time \(T\).
4. Weight the event by excursion depth or directional persistence.
For example:
\[
F_{\rm return}(x_t)
=
A(x_t)\,
P(\text{return within }T\mid x_t,A).
\]
where \(A\) is excursion amplitude.

Or even simpler:
\[
F_{\rm fail}
=
\frac{\text{large excursions that return}}
{\text{large excursions}}.
\]
The important part is that the motion has to be a meaningful escape attempt.
57. Then test against the committor, not just occupancy
The strongest diagnostic would be:
\[
F(x)
\quad\text{vs}\quad
q(x).
\]
A genuine transition-state-associated frustration measure should ideally peak near
\[
q(x)\approx0.5.
\]
That gives a much cleaner criterion than a coarse persistence proxy.

For instance:
q(x)

1 |                         B
  |
  |                    /
  |                 /
0.5|---------●------      ← transition region
  |       /
  |    /
0 | A
  +---------------------- x

You want the frustration signal to be related to the dynamics around the transition region.
58. One subtle point about the current kinetic reference
The new core model is much better than the old grid model, but it is still not “ground truth”.

The report itself warns about this.

Reasons:
- only ~10 ns total analyzed production
- few slow passages
- finite sampling
- density/occupancy not globally converged
- core boundaries are model choices
- MSM Markovianity degrades at long lags
So we should say:
“The independent kinetic reference provides a substantially stronger benchmark.”

Not:
“We now know the true transition-state probability.”

That's an important distinction.