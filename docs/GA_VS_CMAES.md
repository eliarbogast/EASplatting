# GA and CMA-ES: how they work and where they stand (2026-12-01)

**In short:** both beat every single-score sweep. Our CMA-ES gets further than the GA on the same budget; with four times the budget the GA still trails by about 2.4 points.
Result tables of record: [`figures/README.md`](../figures/README.md). Plan: [`EA_PLAN.md`](EA_PLAN.md).

## What both are searching (`runs/weighted.py`)

- **Genome:** 11 numbers between 0 and 1: ten weights for the per-Gaussian features (0.5 means zero weight) and one cutoff.
- **Pruning:** each Gaussian's score is the weighted sum of its feature ranks. The lowest-scoring fraction, set by the cutoff, is removed.
- **So kept = 1 - cutoff** (a cutoff under 0.05 removes nothing). The cutoff is the size reduction itself; the weights decide how high it can go before quality breaks.
- **Fitness:** if both quality floors hold (mean and worst view), the fraction removed. If not, a large penalty, worse the further short it falls.
- **One evaluation** renders 32 views of the pruned scene (about 65 to 170 ms).

Both are evolutionary algorithms: make variations, evaluate them, keep what works.

## How they work

**The GA** (`search/ea.py`) keeps a population of actual genomes:
1. Start with 32 random genomes.
2. Make 64 children. Each copies a randomly chosen parent and shifts **every gene** by a random amount up to ±0.1. Crossover is off.
3. From all 96, keep the best one, then fill the other 31 places by drawing 4 at random and taking the best 2. A genome can be picked more than once.
4. Repeat for 20 generations (1,312 evaluations).

**CMA-ES** (`search/cmaes.py`) keeps a probability cloud instead of a population:
1. Start the cloud at the middle of the search space, round, with width 0.3.
2. Sample 32 genomes from it and evaluate them.
3. Move the center toward a weighted average of the best 16.
4. Stretch the cloud along directions that keep succeeding, so it learns which genes should change together.
5. Widen it if recent moves agree, shrink it if they cancel. Repeat for 41 generations.

The main differences: CMA-ES adapts its step size and direction, while the GA's step is fixed. At equal evaluations, CMA-ES also updates twice as often.

## What we found

**% of Gaussians kept at 40 dB mean / 35 dB worst on fitness views** (lower is better; random has 5 seeds, the other searchers 10):

| Scene | CMA-ES | GA | Random | `max` sweep |
|---|---|---|---|---|
| bonsai | 39.6 | 43.1 | 51.0 | 52.0 |
| counter | 37.1 | 40.6 | 47.6 | 44.0 |
| garden | 50.9 | 52.9 | 56.3 | 57.1 |
| bicycle | 51.3 | 53.2 | 56.7 | 55.6 |

On bonsai the best single score is `sum` (48.6), not `max`.

**Progress during a run** (best feasible % kept so far, average of the four scenes; from the local `results/weighted/<scene>/log.jsonl`):

| Evaluations | 96 | 352 | 672 | 992 | 1,312 |
|---|---|---|---|---|---|
| CMA-ES | 61.3 | 49.6 | 46.6 | 45.4 | 44.7 |
| GA | 72.2 | 59.2 | 51.2 | 49.0 | 47.5 |

- **Speed:** CMA-ES passes the GA's final result with about half the evaluations or less. On bonsai and counter much of its early lead comes from where it starts (from a random start, after
  96 evaluations it keeps 69 / 63 % instead of 58 / 55 %).
- **Not converged at 1,312:** both are still improving, the GA faster.
- **Late search:** in the last 64 evaluations the GA's cutoffs still vary about four times as much as CMA-ES's (standard deviation 0.075 vs 0.02).
  Most of its children land far from the best-known edge.
- **Step size alone doesn't explain it:** on bonsai (3 seeds), a shrinking step did no better than the original GA, and a small fixed step did clearly worse.
  Crossover and self-adaptation didn't help either.

**Elsewhere**
- **4-gene genome:** the GA also trailed CMA-ES, which only tied the 1-D sweep.
- **Test views:** both miss the worst-view floor on bonsai and garden. The GA passes more often overall, partly because it keeps more.
- **Matched test quality** (41 / 36 margin, 10 seeds): both beat the best single score on counter and bicycle, and in about half the garden seeds.
  CMA-ES keeps 2.4-3.3 points fewer than the GA.
- **Four times the budget:** 2.3-2.4 points remain, little less than the 10-seed gap at the normal budget (2.4-3.3). The GA then matches what CMA-ES had at the
  normal budget. The extra search does not reliably help test views (CMA-ES got worse on counter and bonsai).
- **Starting point:** CMA-ES from a random start ends within 1 point of its usual middle start, so its middle start is not why it wins.
- **GA with 32 children** (twice the generations): inconclusive at 3 seeds.
- **Transfer to an unseen scene** (cutoff re-fit, 3 seeds): CMA-ES did better on three scenes, the GA on counter.

## What we can claim now

- **This GA beats the best single-score sweep**, also at matched test quality on counter and bicycle.
- **This CMA-ES beats this GA configuration**, at 1,312 and at 5,216 evaluations. That is not "GAs are worse": we barely varied the GA's population, children or
  selection, tried variants on bonsai only, and ran CMA-ES on standard, untuned settings.
- **Limit:** the 41 / 36 margin was chosen after seeing test views. New scenes with frozen settings would confirm it.

Numbers: [`figures/README.md`](../figures/README.md), tables F-H.
