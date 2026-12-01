# GA and CMA-ES: how they work and where they stand (2026-12-01)

**In short:** both beat every single-score sweep. Our CMA-ES gets further than the GA on the same budget; with four times the budget the GA still trails by about 2.4 points.
Plan: [`EA_PLAN.md`](EA_PLAN.md).

## What both are searching (`runs/weighted.py`)

- **Genome:** 11 numbers between 0 and 1: ten weights for the per-Gaussian features (0.5 means zero weight) and one cutoff.
- **Pruning:** each Gaussian's score is the weighted sum of its feature ranks. The lowest-scoring fraction, set by the cutoff, is removed.
- **So kept = 1 - cutoff** (a cutoff under 0.05 removes nothing). The cutoff is the size reduction itself; the weights decide how high it can go before quality breaks.
- **Fitness:** if both quality floors hold (main setting: mean 41 dB and worst view 36 dB on the 32 views), the fraction removed. If not, a large penalty, worse the further short it falls.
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

At the main floors (41 / 36), the same data as tables A-C of [`figures/README.md`](../figures/README.md), which has the per-scene numbers and statistics.

**% kept** (lower is better) and, in brackets, runs that hold 40 / 35 on test views:

| Scene | CMA-ES | GA | Best single score |
|---|---|---|---|
| bonsai | 41.1 (0/10) | 44.0 (0/10) | `sum` 49.7 (fails) |
| counter | 39.2 (10/10) | 42.4 (10/10) | `max` 45.7 (passes) |
| garden | 52.1 (6/10) | 54.6 (5/10) | `max` 58.9 (passes) |
| bicycle | 52.6 (9/10) | 55.3 (10/10) | `max` 56.9 (passes) |

**Progress during a run** (best feasible % kept so far, average of the four scenes; from the local `results/` logs):

| Evaluations | 96 | 352 | 672 | 992 | 1,312 |
|---|---|---|---|---|---|
| CMA-ES | 62.1 | 51.0 | 48.3 | 47.0 | 46.3 |
| GA | 73.4 | 60.1 | 52.6 | 50.1 | 49.1 |
| Random (5 seeds) | 67.8 | 61.5 | 58.1 | 55.3 | 53.8 |

- **Both beat the best single score**, and at matched test quality on counter and bicycle (about half the garden seeds). They pass equally often: 25 of 40 runs each.
- **Speed:** CMA-ES passes the GA's final result with about half the evaluations or less.
- **Four times the budget:** ~2.4 points still separate them. The GA then matches what CMA-ES had at the normal budget.
- **Starting point:** CMA-ES from a random start ends within 1 point of its usual middle start. The middle start does explain much of its early lead on bonsai and counter.
- **Late search:** in the last 64 evaluations the GA's cutoffs still vary about three times as much as CMA-ES's (standard deviation 0.073 vs 0.022).
  Most of its children land far from the best-known edge.
- **Step size alone doesn't explain the gap** (bonsai, 3 seeds, 40 / 35): a shrinking step did no better than the original GA, a small fixed step did clearly worse,
  and crossover and self-adaptation didn't help.
- **GA with 32 children** (twice the generations): inconclusive at 3 seeds.
- **4-gene genome** (40 / 35): the GA also trailed CMA-ES, which only tied the 1-D sweep.

## What we can claim now

- **This GA beats the best single-score sweep**, also at matched test quality on counter and bicycle.
- **This CMA-ES beats this GA configuration**, at 1,312 and at 5,216 evaluations. That is not "GAs are worse": we barely varied the GA's population, children or
  selection, tried variants on bonsai only, and ran CMA-ES on standard, untuned settings.
- **Limit:** the 41 / 36 margin was chosen after seeing test views. New scenes with frozen settings would confirm it.
