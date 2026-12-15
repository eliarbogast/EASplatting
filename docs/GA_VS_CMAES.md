# EA and CMA-ES: how they work and where they stand (2026-12-01)

**In short:** both beat every single-score sweep on the search views. Our CMA-ES keeps fewer Gaussians than the EA on the same budget (still 2.4 points fewer at four times the budget),
but the EA's results pass more often on views the search never saw (not compared at equal size, which matters: table P in
[`figures/FOLLOWUPS.md`](../figures/FOLLOWUPS.md)). Plan: [`archive/analysis_plans.md`](archive/analysis_plans.md).

## What both are searching (`runs/weighted.py`)

- **Genome:** 11 numbers between 0 and 1: ten weights for the per-Gaussian features (0.5 means zero weight) and one cutoff.
- **Pruning:** each Gaussian's score is the weighted sum of its feature ranks. The lowest-scoring fraction, set by the cutoff, is removed.
- **So kept = 1 - cutoff** (a cutoff under 0.05 removes nothing). The cutoff is the size reduction itself; the weights decide how high it can go before quality breaks.
- **Fitness:** if both quality floors hold (main setting: mean 41 dB and worst view 36 dB on the 32 views), the fraction removed. If not, a large penalty, worse the further short it falls.
- **One evaluation** renders 32 views of the pruned scene (about 65 to 170 ms).

Both are evolutionary algorithms: make variations, evaluate them, keep what works. In these docs **"EA" means our own
mutation-and-selection algorithm** (`search/ea.py`; method names `ga`, `ga_*` in the code), and CMA-ES is named separately.

## How they work

**The EA** (`search/ea.py`) keeps a population of actual genomes:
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

The main differences: CMA-ES adapts its step size and direction, while the EA's step is fixed. At equal evaluations, CMA-ES also updates twice as often.

## What we found

At the main floors (41 / 36); per-scene numbers and statistics are in tables A-C and I of [`figures/README.md`](../figures/README.md).

**Progress during a run** (best feasible % kept so far, average of the four scenes; from the local `results/` logs):

| Evaluations | 96 | 352 | 672 | 992 | 1,312 |
|---|---|---|---|---|---|
| CMA-ES | 62.1 | 51.0 | 48.3 | 47.0 | 46.3 |
| EA | 73.4 | 60.1 | 52.6 | 50.1 | 49.1 |
| Random (5 seeds) | 67.8 | 61.5 | 58.1 | 55.3 | 53.8 |

- **Both beat the best single score** (% kept: CMA-ES 41 / 39 / 52 / 53, EA 44 / 42 / 55 / 55 on bonsai / counter / garden / bicycle, best single score 50 / 46 / 59 / 57).
  On test views they pass equally often, 25 of 40 runs each; **on all unseen views CMA-ES passes 9 of 40 and the EA 18** (table I).
- **Speed:** CMA-ES passes the EA's final result with about half the evaluations or less.
- **Four times the budget:** ~2.4 points still separate them. The EA then matches what CMA-ES had at the normal budget.
- **Starting point:** CMA-ES from a random start ends within 1 point of its usual middle start. The middle start does explain much of its early lead on bonsai and counter.
- **Late search:** in the last 64 evaluations the EA's cutoffs still vary about three times as much as CMA-ES's (standard deviation 0.073 vs 0.022).
  Most of its children land far from the best-known edge.
- **Step size alone doesn't explain the gap** (bonsai, 3 seeds, 40 / 35): a shrinking step did no better than the original EA, a small fixed step did clearly worse,
  and crossover and self-adaptation didn't help.
- **EA with 32 children** (twice the generations): inconclusive at 3 seeds.
- **4-gene genome** (40 / 35): the EA also trailed CMA-ES, which only tied the 1-D sweep.

## What we can claim now

- **This EA beats the best single-score sweep** at matched quality on counter (all seeds) and garden (about half), not robustly on bicycle or bonsai.
- **This CMA-ES keeps fewer Gaussians than this EA configuration**, at 1,312 and at 5,216 evaluations, but is less robust on unseen views (counter 3 of 10 pass, bicycle 0 of 10, against 10 and 3 for the EA). That is not "EAs are worse": we barely varied the EA's population, children or
  selection, tried variants on bonsai only, and ran CMA-ES on standard, untuned settings.
- **Limit:** the 41 / 36 margin was chosen after seeing test views; on new scenes (table L) evolved genomes keep fewer Gaussians but pass the unseen-view floors in only 3 (CMA-ES) and 4 (EA) of 30 runs; with coverage-picked fitness views kitchen passes 10 of 10.
